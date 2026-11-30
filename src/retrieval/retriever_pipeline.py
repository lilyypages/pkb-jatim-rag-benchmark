"""Pipeline retrieval terpadu untuk Eksperimen A2:
1. dense         — FAISS exact cosine similarity (MultilingualEmbedder)
2. bm25          — BM25Okapi keyword search
3. hybrid        — Weighted Reciprocal Rank Fusion (Dense + BM25)
4. hybrid_rerank — Hybrid RRF + Cross-Encoder Multilingual Reranking

Mendukung filter metadata (doc_type, year, validity_status, jurisdiction, exclude_statuses),
ekspansi parent untuk hierarchical chunking, dan CLI builder untuk seluruh 3 varian A1.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.retrieval.bm25_store import BM25Store
from src.retrieval.embedder import MultilingualEmbedder
from src.retrieval.reranker import MultilingualReranker
from src.retrieval.vector_store import FAISSVectorStore, matches_filters


LOGGER = logging.getLogger("pkb_jatim.retriever_pipeline")


class RetrieverPipeline:
    """Unified interface untuk menjalankan 4 metode retrieval A2 pada index varian A1 yang sama."""

    def __init__(
        self,
        variant: str = "heading_aware",
        config_path: Path | str = "configs/retrieval_a2.yaml",
        embedder: MultilingualEmbedder | None = None,
        reranker: MultilingualReranker | None = None,
        load_reranker: bool = True,
    ) -> None:
        self.cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.variant = variant
        if variant not in self.cfg["variants"]:
            raise ValueError(f"Varian chunking tidak dikenal: {variant}")

        v_cfg = self.cfg["variants"][variant]
        self.index_dir = Path(v_cfg["index_dir"])

        LOGGER.info("Memuat index FAISS & BM25 untuk varian '%s' dari %s ...", variant, self.index_dir)
        self.vector_store = FAISSVectorStore.load(self.index_dir)
        self.bm25_store = BM25Store.load(self.index_dir / "bm25.pkl")

        e_cfg = self.cfg["embedding"]
        self.embedder = embedder or MultilingualEmbedder(
            model_name=e_cfg["model_name"],
            query_prefix=e_cfg.get("query_prefix", "query: "),
            passage_prefix=e_cfg.get("passage_prefix", "passage: "),
            normalize_embeddings=e_cfg.get("normalize_embeddings", True),
            max_seq_length=e_cfg.get("max_seq_length", 512),
            batch_size=e_cfg.get("batch_size", 64),
            device=e_cfg.get("device", "auto"),
        )

        self.reranker = reranker
        if self.reranker is None and load_reranker:
            r_cfg = self.cfg["reranker"]
            self.reranker = MultilingualReranker(
                model_name=r_cfg["model_name"],
                max_length=r_cfg.get("max_length", 512),
                batch_size=r_cfg.get("batch_size", 16),
                device=r_cfg.get("device", "auto"),
            )

        ret_cfg = self.cfg["retrieval"]
        self.default_top_k = int(ret_cfg.get("top_k", 10))
        self.candidate_pool_k = int(ret_cfg.get("candidate_pool_k", 30))
        self.rerank_top_n = int(ret_cfg.get("rerank_top_n", 25))
        self.rrf_k = int(ret_cfg.get("rrf_k", 60))
        self.dense_weight = float(ret_cfg.get("dense_weight", 0.55))
        self.bm25_weight = float(ret_cfg.get("bm25_weight", 0.45))

    def _search_bm25_filtered(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
        expand_parent: bool = False,
    ) -> list[dict[str, Any]]:
        # Gunakan matches_filters agar semantik filter BM25 identik dengan FAISS
        raw_hits = self.bm25_store.search(
            query,
            top_k=max(top_k * 8, 80) if (filters or expand_parent) else top_k,
            expand_parent=False,
            filters=None,
        )
        out: list[dict[str, Any]] = []
        seen_parents: set[str] = set()
        for item in raw_hits:
            if len(out) >= top_k:
                break
            if not matches_filters(item, filters):
                continue
            if expand_parent and item.get("parent_id") and item["parent_id"] in self.bm25_store.parents:
                pid = item["parent_id"]
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)
                p = self.bm25_store.parents[pid]
                item = dict(item)
                item["expanded_parent_id"] = pid
                item["expanded_text"] = p["text"]
                item["expanded_token_count"] = p["token_count"]
            out.append(item)
        return out

    def _rrf_fuse(
        self,
        dense_hits: list[dict[str, Any]],
        bm25_hits: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        fused_scores: dict[str, float] = {}
        payloads: dict[str, dict[str, Any]] = {}

        for rank, item in enumerate(dense_hits, start=1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + self.dense_weight / (self.rrf_k + rank)
            if cid not in payloads:
                payloads[cid] = dict(item)
            payloads[cid]["dense_rank"] = rank
            payloads[cid]["dense_score"] = item.get("score", 0.0)

        for rank, item in enumerate(bm25_hits, start=1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + self.bm25_weight / (self.rrf_k + rank)
            if cid not in payloads:
                payloads[cid] = dict(item)
            payloads[cid]["bm25_rank"] = rank
            payloads[cid]["bm25_score"] = item.get("score", 0.0)

        ranked_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)
        results: list[dict[str, Any]] = []
        for cid in ranked_ids[:top_k]:
            item = payloads[cid]
            item["score"] = float(fused_scores[cid])
            results.append(item)
        return results

    def retrieve(
        self,
        query: str,
        method: str = "hybrid_rerank",
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        expand_parent: bool = False,
    ) -> list[dict[str, Any]]:
        """Jalankan salah satu dari 4 metode retrieval: dense | bm25 | hybrid | hybrid_rerank."""
        k = top_k or self.default_top_k
        m = method.lower().strip()

        if m == "bm25":
            return self._search_bm25_filtered(query, top_k=k, filters=filters, expand_parent=expand_parent)

        if m == "dense":
            qvec = self.embedder.encode_query(query)
            return self.vector_store.search_vector(qvec, top_k=k, filters=filters, expand_parent=expand_parent)

        if m in ("hybrid", "hybrid_rerank"):
            pool = max(self.candidate_pool_k, k)
            qvec = self.embedder.encode_query(query)
            dense_hits = self.vector_store.search_vector(qvec, top_k=pool, filters=filters, expand_parent=False)
            bm25_hits = self._search_bm25_filtered(query, top_k=pool, filters=filters, expand_parent=False)

            fused_pool = max(self.rerank_top_n, k) if m == "hybrid_rerank" else k
            candidates = self._rrf_fuse(dense_hits, bm25_hits, top_k=fused_pool)

            if m == "hybrid_rerank":
                if self.reranker is None:
                    r_cfg = self.cfg["reranker"]
                    self.reranker = MultilingualReranker(
                        model_name=r_cfg["model_name"],
                        max_length=r_cfg.get("max_length", 512),
                        batch_size=r_cfg.get("batch_size", 16),
                        device=r_cfg.get("device", "auto"),
                    )
                candidates = self.reranker.rerank(query, candidates, top_k=k * 2 if expand_parent else k)

            if expand_parent and self.vector_store.parents:
                expanded: list[dict[str, Any]] = []
                seen_parents: set[str] = set()
                for item in candidates:
                    if len(expanded) >= k:
                        break
                    pid = item.get("parent_id")
                    if pid and pid in self.vector_store.parents:
                        if pid in seen_parents:
                            continue
                        seen_parents.add(pid)
                        parent_rec = self.vector_store.parents[pid]
                        item = dict(item)
                        item["expanded_parent_id"] = pid
                        item["expanded_text"] = parent_rec["text"]
                        item["expanded_token_count"] = parent_rec["token_count"]
                    expanded.append(item)
                return expanded

            return candidates[:k]

        raise ValueError(f"Metode retrieval tidak dikenal: {method}. Pilih: dense, bm25, hybrid, hybrid_rerank.")


def build_all_indexes(
    config_path: Path | str = "configs/retrieval_a2.yaml",
    variants: list[str] | None = None,
    rebuild_bm25: bool = False,
) -> dict[str, Any]:
    """Bangun FAISS Vector Index (dan BM25 jika belum ada) untuk seluruh varian A1 + tulis index_manifest.json."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    e_cfg = cfg["embedding"]
    embedder = MultilingualEmbedder(
        model_name=e_cfg["model_name"],
        query_prefix=e_cfg.get("query_prefix", "query: "),
        passage_prefix=e_cfg.get("passage_prefix", "passage: "),
        normalize_embeddings=e_cfg.get("normalize_embeddings", True),
        max_seq_length=e_cfg.get("max_seq_length", 512),
        batch_size=e_cfg.get("batch_size", 64),
        device=e_cfg.get("device", "auto"),
    )

    manifest_path = Path("data/indexes/index_manifest.json")
    if manifest_path.is_file():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_manifest = {}
    else:
        existing_manifest = {}

    indexes_info: dict[str, Any] = existing_manifest.get("indexes") or {}
    target_variants = variants or list(cfg["variants"].keys())

    for variant_name in target_variants:
        v_cfg = cfg["variants"][variant_name]
        chunks_path = Path(v_cfg["chunks_path"])
        parents_path = Path(v_cfg["parents_path"]) if v_cfg.get("parents_path") else None
        index_dir = Path(v_cfg["index_dir"])
        index_dir.mkdir(parents=True, exist_ok=True)

        # 1. FAISS Vector Index
        t0 = time.perf_counter()
        vstore = FAISSVectorStore.build_from_jsonl(
            chunks_jsonl=chunks_path,
            embedder=embedder,
            parents_jsonl=parents_path,
            show_progress=False,
        )
        v_sizes = vstore.save(index_dir)
        v_sec = round(time.perf_counter() - t0, 2)

        # 2. BM25 Keyword Index
        bm25_file = index_dir / "bm25.pkl"
        if rebuild_bm25 or not bm25_file.is_file():
            b0 = time.perf_counter()
            bstore = BM25Store.build_from_jsonl(chunks_path, parents_jsonl=parents_path)
            b_bytes = bstore.save(bm25_file)
            b_sec = round(time.perf_counter() - b0, 2)
        else:
            b_bytes = bm25_file.stat().st_size
            b_sec = 0.0

        bm25_mb = round(b_bytes / (1024 * 1024), 3)
        total_mb = round(
            v_sizes["faiss_index_mb"] + v_sizes["metadata_jsonl_mb"] + v_sizes["parents_jsonl_mb"] + bm25_mb,
            3,
        )

        indexes_info[variant_name] = {
            "index_dir": index_dir.as_posix(),
            "num_vectors": int(vstore.index.ntotal),
            "num_parents": len(vstore.parents),
            "faiss_index_mb": v_sizes["faiss_index_mb"],
            "metadata_jsonl_mb": v_sizes["metadata_jsonl_mb"],
            "parents_jsonl_mb": v_sizes["parents_jsonl_mb"],
            "bm25_index_mb": bm25_mb,
            "total_index_size_mb": total_mb,
            "vector_build_seconds": v_sec,
            "bm25_build_seconds": b_sec,
        }
        LOGGER.info(
            "Varian '%s' selesai: %d vektor | FAISS=%.2f MB | BM25=%.2f MB | Total=%.2f MB (%.1fs)",
            variant_name,
            vstore.index.ntotal,
            v_sizes["faiss_index_mb"],
            bm25_mb,
            total_mb,
            v_sec,
        )

        # Simpan manifest setelah setiap varian agar progres aman
        manifest_payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedding_model": embedder.model_name,
            "dimension": embedder.dimension,
            "vector_backend": "faiss (IndexFlatIP cosine)",
            "keyword_backend": "BM25Okapi (rank_bm25)",
            "reranker_model": cfg["reranker"]["model_name"],
            "indexes": indexes_info,
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return manifest_payload


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tahap 3 — Builder Vector DB (FAISS) & Retrieval Pipeline A2")
    parser.add_argument("--config", default="configs/retrieval_a2.yaml")
    parser.add_argument(
        "--variants",
        default="fixed,heading_aware,hierarchical",
        help="Comma-separated chunking variants to index",
    )
    parser.add_argument("--rebuild-bm25", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    selected = [v.strip() for v in args.variants.split(",") if v.strip()]
    manifest = build_all_indexes(args.config, variants=selected, rebuild_bm25=args.rebuild_bm25)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
