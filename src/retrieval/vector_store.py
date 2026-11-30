"""Vector store lokal berbasis FAISS (IndexFlatIP untuk exact cosine similarity) + metadata filtering."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.retrieval.embedder import MultilingualEmbedder


LOGGER = logging.getLogger("pkb_jatim.vector_store")


def matches_filters(rec: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Evaluasi filter metadata (doc_type, year, validity_status, jurisdiction, exclude_statuses)."""
    if not filters:
        return True
    for key, expected in filters.items():
        if expected is None:
            continue
        if key == "exclude_statuses":
            if rec.get("validity_status") in expected:
                return False
            continue
        if key == "min_year":
            yr = str(rec.get("year", ""))
            if yr.isdigit() and int(yr) < int(expected):
                return False
            continue
        if key == "max_year":
            yr = str(rec.get("year", ""))
            if yr.isdigit() and int(yr) > int(expected):
                return False
            continue
        val = rec.get(key)
        if isinstance(expected, (list, tuple, set)):
            if val not in expected:
                return False
        elif val != expected:
            return False
    return True


class FAISSVectorStore:
    """FAISS IndexFlatIP + metadata JSONL + dukungan parent lookup untuk hierarchical chunking."""

    def __init__(
        self,
        index: faiss.Index,
        metadata: list[dict[str, Any]],
        parents: dict[str, dict[str, Any]] | None = None,
        store_meta: dict[str, Any] | None = None,
    ) -> None:
        self.index = index
        self.metadata = metadata
        self.parents = parents or {}
        self.store_meta = store_meta or {}

    @classmethod
    def build_from_jsonl(
        cls,
        chunks_jsonl: Path | str,
        embedder: MultilingualEmbedder,
        parents_jsonl: Path | str | None = None,
        show_progress: bool = False,
    ) -> "FAISSVectorStore":
        chunks_path = Path(chunks_jsonl)
        metadata: list[dict[str, Any]] = []
        texts: list[str] = []

        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                metadata.append(rec)
                # Sertakan judul & heading jika belum disisipkan di teks (bermanfaat untuk A1-1 fixed)
                text_body = rec.get("text", "")
                if not text_body.startswith("["):
                    title = rec.get("title", "")
                    hp = rec.get("heading_path", "")
                    searchable = f"{title} | {hp}\n{text_body}" if hp and hp != title else f"{title}\n{text_body}"
                else:
                    searchable = text_body
                texts.append(searchable)

        parents_map: dict[str, dict[str, Any]] = {}
        if parents_jsonl and Path(parents_jsonl).is_file():
            with Path(parents_jsonl).open("r", encoding="utf-8") as pf:
                for line in pf:
                    if not line.strip():
                        continue
                    prec = json.loads(line)
                    parents_map[prec["chunk_id"]] = prec

        LOGGER.info("Meng-encode %d chunk dari %s ...", len(texts), chunks_path)
        vectors = embedder.encode_passages(texts, show_progress_bar=show_progress)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        if len(vectors) > 0:
            index.add(vectors)

        store_meta = {
            "backend": "faiss",
            "index_type": "IndexFlatIP",
            "metric": "cosine_ip",
            "embedding_model": embedder.model_name,
            "dimension": dim,
            "num_vectors": int(index.ntotal),
            "num_parents": len(parents_map),
            "source_chunks_jsonl": str(chunks_path.as_posix()),
        }
        return cls(index=index, metadata=metadata, parents=parents_map, store_meta=store_meta)

    def save(self, index_dir: Path | str) -> dict[str, float]:
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        idx_file = out_dir / "faiss.index"
        meta_file = out_dir / "metadata.jsonl"
        info_file = out_dir / "vector_store_info.json"

        faiss.write_index(self.index, str(idx_file))
        with meta_file.open("w", encoding="utf-8") as mf:
            for rec in self.metadata:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        parents_bytes = 0
        if self.parents:
            p_file = out_dir / "parents.jsonl"
            with p_file.open("w", encoding="utf-8") as pf:
                for prec in self.parents.values():
                    pf.write(json.dumps(prec, ensure_ascii=False) + "\n")
            parents_bytes = p_file.stat().st_size

        sizes = {
            "faiss_index_mb": round(idx_file.stat().st_size / (1024 * 1024), 3),
            "metadata_jsonl_mb": round(meta_file.stat().st_size / (1024 * 1024), 3),
            "parents_jsonl_mb": round(parents_bytes / (1024 * 1024), 3),
        }
        self.store_meta["sizes_mb"] = sizes
        info_file.write_text(json.dumps(self.store_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return sizes

    @classmethod
    def load(cls, index_dir: Path | str) -> "FAISSVectorStore":
        in_dir = Path(index_dir)
        index = faiss.read_index(str(in_dir / "faiss.index"))
        metadata: list[dict[str, Any]] = []
        with (in_dir / "metadata.jsonl").open("r", encoding="utf-8") as mf:
            for line in mf:
                if line.strip():
                    metadata.append(json.loads(line))

        parents: dict[str, dict[str, Any]] = {}
        p_file = in_dir / "parents.jsonl"
        if p_file.is_file():
            with p_file.open("r", encoding="utf-8") as pf:
                for line in pf:
                    if line.strip():
                        prec = json.loads(line)
                        parents[prec["chunk_id"]] = prec

        info_file = in_dir / "vector_store_info.json"
        store_meta = json.loads(info_file.read_text(encoding="utf-8")) if info_file.is_file() else {}
        return cls(index=index, metadata=metadata, parents=parents, store_meta=store_meta)

    def search_vector(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        expand_parent: bool = False,
    ) -> list[dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        # Jika ada filter metadata atau parent dedup, tarik kandidat lebih luas dari FAISS
        oversample = min(self.index.ntotal, max(top_k * 8, 80) if (filters or expand_parent) else top_k)
        scores, indices = self.index.search(np.asarray(query_vec, dtype=np.float32), oversample)

        results: list[dict[str, Any]] = []
        seen_parents: set[str] = set()

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or len(results) >= top_k:
                continue
            rec = self.metadata[int(idx)]
            if not matches_filters(rec, filters):
                continue

            item = dict(rec)
            item["score"] = float(score)
            if expand_parent and rec.get("parent_id") and rec["parent_id"] in self.parents:
                pid = rec["parent_id"]
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)
                parent_rec = self.parents[pid]
                item["expanded_parent_id"] = pid
                item["expanded_text"] = parent_rec["text"]
                item["expanded_token_count"] = parent_rec["token_count"]
            results.append(item)

        return results
