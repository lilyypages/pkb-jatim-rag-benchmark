"""Runner eksperimen ablasi A1-A7 berdasarkan configs/ablations/.

Mendukung mode awal Tahap 2 (`--ablation a1_stage2_prelim`) untuk membangun index BM25
pada ketiga versi chunking A1 (`fixed`, `heading_aware`, `hierarchical`) dan mengukur
hasil awal Passage Recall, Index Size, dan Context Length menggunakan probe query yang sama.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.evaluation.retrieval_metrics import mrr_at_k, ndcg_at_k, passage_recall_at_k
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embedder import MultilingualEmbedder
from src.retrieval.reranker import MultilingualReranker
from src.retrieval.retriever_pipeline import RetrieverPipeline


LOGGER = logging.getLogger("pkb_jatim.ablations")

# 15 probe query representatif PKB Jawa Timur untuk perbandingan awal A1 di Tahap 2
# (Evaluasi final menggunakan benchmark resmi dev.jsonl & test_locked.jsonl di Tahap 5-6)
STAGE2_A1_PROBE_QUERIES: list[dict[str, Any]] = [
    {
        "qid": "a1p_01",
        "query": "Apa definisi Opsen Pajak Kendaraan Bermotor menurut UU HKPD Nomor 1 Tahun 2022?",
        "expected_doc_keywords": ["uu_1_tahun_2022", "undang_undang_hkpd", "uu_no_1_tahun_2022", "1_tahun_2022"],
        "expected_terms": ["opsen", "pajak kendaraan bermotor"],
    },
    {
        "qid": "a1p_02",
        "query": "Bagaimana ketentuan umum Pajak Kendaraan Bermotor dan Opsen PKB dalam PP Nomor 35 Tahun 2023?",
        "expected_doc_keywords": ["35_tahun_2023"],
        "expected_terms": ["pkb", "opsen"],
    },
    {
        "qid": "a1p_03",
        "query": "Berapa tarif Pajak Kendaraan Bermotor kepemilikan pertama dan progresif di Perda Provinsi Jawa Timur Nomor 8 Tahun 2023?",
        "expected_doc_keywords": ["jawa_timur_nomor_8_tahun_2023"],
        "expected_terms": ["pajak kendaraan bermotor", "tarif"],
    },
    {
        "qid": "a1p_04",
        "query": "Apa objek dan subjek Pajak Kendaraan Bermotor dalam Perda Jawa Timur Nomor 8 Tahun 2023?",
        "expected_doc_keywords": ["jawa_timur_nomor_8_tahun_2023"],
        "expected_terms": ["objek", "kendaraan bermotor"],
    },
    {
        "qid": "a1p_05",
        "query": "Apa yang diatur dalam Perubahan atas Perda Nomor 8 Tahun 2023 pada Perda Provinsi Jawa Timur Nomor 3 Tahun 2026?",
        "expected_doc_keywords": ["jawa_timur_nomor_3_tahun_2026"],
        "expected_terms": ["nomor 3 tahun 2026", "nomor 8 tahun 2023"],
    },
    {
        "qid": "a1p_06",
        "query": "Bagaimana dasar pengenaan Pajak Kendaraan Bermotor dan BBNKB tahun 2025 menurut Permendagri Nomor 7 Tahun 2025?",
        "expected_doc_keywords": ["dalam_negeri_nomor_7_tahun_2025"],
        "expected_terms": ["dasar pengenaan", "pajak kendaraan bermotor"],
    },
    {
        "qid": "a1p_07",
        "query": "Bagaimana penghitungan dasar pengenaan Pajak Kendaraan Bermotor tahun 2026 dalam Permendagri Nomor 11 Tahun 2026?",
        "expected_doc_keywords": ["dalam_negeri_nomor_11_tahun_2026"],
        "expected_terms": ["dasar pengenaan", "pajak kendaraan bermotor"],
    },
    {
        "qid": "a1p_08",
        "query": "Bagaimana aturan pelaksanaan PKB dan BBNKB dalam Pergub Jatim Nomor 13 Tahun 2021?",
        "expected_doc_keywords": ["pergub_no_13_tahun_2021"],
        "expected_terms": ["kendaraan bermotor", "bbnkb"],
    },
    {
        "qid": "a1p_09",
        "query": "Apa saja syarat dan alur proses bayar pajak kendaraan bermotor 1 tahunan di Samsat Jawa Timur?",
        "expected_doc_keywords": ["bayar_pajak_1_tahun"],
        "expected_terms": ["stnk", "ktp"],
    },
    {
        "qid": "a1p_10",
        "query": "Apa saja persyaratan dan alur bayar pajak kendaraan 5 tahunan ganti plat di Samsat Jawa Timur?",
        "expected_doc_keywords": ["bayar_pajak_5_tahun"],
        "expected_terms": ["bpkb", "cek fisik"],
    },
    {
        "qid": "a1p_11",
        "query": "Bagaimana syarat dan alur proses Bea Balik Nama kendaraan bermotor BBN di Jawa Timur?",
        "expected_doc_keywords": ["bea_balik_nama_bbn"],
        "expected_terms": ["bpkb", "kwitansi"],
    },
    {
        "qid": "a1p_12",
        "query": "Bagaimana cara mengurus STNK duplikat atau STNK hilang di Samsat Jawa Timur?",
        "expected_doc_keywords": ["stnk_duplikat"],
        "expected_terms": ["stnk", "hilang"],
    },
    {
        "qid": "a1p_13",
        "query": "Bagaimana tata cara pembayaran pajak kendaraan bermotor secara online melalui E-Samsat Jawa Timur?",
        "expected_doc_keywords": ["e_samsat"],
        "expected_terms": ["e-samsat", "pembayaran"],
    },
    {
        "qid": "a1p_14",
        "query": "Bagaimana pengaturan Opsen PKB dan pajak daerah dalam Perda Kabupaten Bangkalan Nomor 1 Tahun 2024?",
        "expected_doc_keywords": ["kabupaten_bangkalan_nomor_1_tahun_2024"],
        "expected_terms": ["opsen", "pkb"],
    },
    {
        "qid": "a1p_15",
        "query": "Bagaimana program pembebasan atau pemutihan pajak daerah yang diberlakukan Pemerintah Provinsi Jawa Timur?",
        "expected_doc_keywords": ["pembebasan_pajak", "pemutihan"],
        "expected_terms": ["pembebasan", "pajak"],
    },
]


def _is_relevant_hit(hit: dict[str, Any], probe: dict[str, Any], use_expanded: bool = False) -> bool:
    doc_id = (hit.get("doc_id") or "").lower()
    title = (hit.get("title") or "").lower()
    text = (hit.get("expanded_text") if use_expanded and hit.get("expanded_text") else hit.get("text") or "").lower()

    doc_match = any(kw in doc_id or kw.replace("_", " ") in title for kw in probe["expected_doc_keywords"])
    if not doc_match:
        return False
    term_hits = sum(1 for term in probe["expected_terms"] if term.lower() in text or term.lower() in title)
    return term_hits >= 1


def run_a1_stage2_prelim(ablation_cfg_path: Path | str = "configs/ablations/a1_chunking.yaml") -> dict[str, Any]:
    """Bangun BM25 index untuk 3 varian A1 dan hitung metrik awal Passage Recall, Index Size, Context Length."""
    cfg = yaml.safe_load(Path(ablation_cfg_path).read_text(encoding="utf-8"))
    results: dict[str, Any] = {
        "experiment": "A1_stage2_preliminary_bm25",
        "note": "Evaluasi awal Tahap 2 menggunakan BM25 pada 15 probe query PKB Jatim. Keputusan final menunggu pipeline RAG & benchmark resmi (Tahap 4-6).",
        "num_probe_queries": len(STAGE2_A1_PROBE_QUERIES),
        "variants": {},
    }

    for variant in cfg["variants"]:
        v_name = variant["name"]
        strategy = variant["strategy"]
        chunks_path = Path(variant["chunks_path"])
        parents_path = Path(variant["parents_path"]) if variant.get("parents_path") else None
        index_dir = Path(variant["index_dir"])
        bm25_path = index_dir / "bm25.pkl"

        LOGGER.info("Membangun index BM25 untuk %s dari %s ...", v_name, chunks_path)
        t0 = time.perf_counter()
        store = BM25Store.build_from_jsonl(chunks_path, parents_jsonl=parents_path)
        bm25_bytes = store.save(bm25_path)
        build_sec = round(time.perf_counter() - t0, 2)

        stats_path = chunks_path.parent / "stats.json"
        chunk_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}

        # Evaluasi di mode standar (dan parent-expanded khusus hierarchical)
        eval_modes = [(False, "direct")]
        if strategy == "hierarchical":
            eval_modes.append((True, "parent_expanded"))

        mode_metrics: dict[str, Any] = {}
        for expand_parent, mode_label in eval_modes:
            hit_at_5 = 0
            hit_at_10 = 0
            rr_sum = 0.0
            ctx_tokens_top5: list[int] = []
            latencies_ms: list[float] = []

            for probe in STAGE2_A1_PROBE_QUERIES:
                q0 = time.perf_counter()
                hits = store.search(probe["query"], top_k=10, expand_parent=expand_parent)
                latencies_ms.append((time.perf_counter() - q0) * 1000.0)

                top5 = hits[:5]
                if expand_parent:
                    ctx_tok = sum(int(h.get("expanded_token_count", h.get("token_count", 0))) for h in top5)
                else:
                    ctx_tok = sum(int(h.get("token_count", 0)) for h in top5)
                ctx_tokens_top5.append(ctx_tok)

                first_rel_rank = None
                for rank, h in enumerate(hits, start=1):
                    if _is_relevant_hit(h, probe, use_expanded=expand_parent):
                        first_rel_rank = rank
                        break
                if first_rel_rank is not None:
                    if first_rel_rank <= 5:
                        hit_at_5 += 1
                    if first_rel_rank <= 10:
                        hit_at_10 += 1
                    rr_sum += 1.0 / first_rel_rank

            n_q = len(STAGE2_A1_PROBE_QUERIES)
            mode_metrics[mode_label] = {
                "passage_recall_at_5": round(hit_at_5 / n_q, 4),
                "passage_recall_at_10": round(hit_at_10 / n_q, 4),
                "mrr_at_10": round(rr_sum / n_q, 4),
                "avg_context_length_top5_tokens": round(sum(ctx_tokens_top5) / n_q, 1),
                "avg_query_latency_ms": round(sum(latencies_ms) / n_q, 2),
            }

        results["variants"][v_name] = {
            "strategy": strategy,
            "total_indexed_chunks": len(store.chunk_ids),
            "parent_chunks": len(store.parents),
            "jsonl_size_mb": chunk_stats.get("jsonl_size_mb", 0.0),
            "bm25_index_size_mb": round(bm25_bytes / (1024 * 1024), 3),
            "bm25_build_seconds": build_sec,
            "avg_chunk_tokens": chunk_stats.get("avg_tokens", 0.0),
            "pct_chunks_with_bab_or_pasal": round(
                100.0 * chunk_stats.get("chunks_with_bab_or_pasal", 0) / max(chunk_stats.get("total_chunks", 1), 1),
                2,
            ),
            "retrieval_eval": mode_metrics,
        }

    out_path = Path("experiments/runs/dev/a1_stage2_preliminary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Hasil awal eksperimen A1 disimpan ke %s", out_path)
    return results


def run_a2_stage3_prelim(
    variant: str = "heading_aware",
    retrieval_cfg_path: Path | str = "configs/retrieval_a2.yaml",
) -> dict[str, Any]:
    """Verifikasi & perbandingan awal 4 metode A2 (dense, bm25, hybrid, hybrid_rerank) pada varian yang sama."""
    pipeline = RetrieverPipeline(variant=variant, config_path=retrieval_cfg_path, load_reranker=True)
    methods = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    expand_parent = variant == "hierarchical"

    results: dict[str, Any] = {
        "experiment": "A2_stage3_preliminary_verification",
        "variant": variant,
        "embedding_model": pipeline.embedder.model_name,
        "reranker_model": pipeline.reranker.model_name if pipeline.reranker else None,
        "num_probe_queries": len(STAGE2_A1_PROBE_QUERIES),
        "note": "Verifikasi infrastruktur A2 pada 15 probe query PKB Jatim. Evaluasi resmi menggunakan dev.jsonl & test_locked.jsonl di Tahap 5-6.",
        "methods": {},
    }

    for method in methods:
        hit_at_5 = 0
        hit_at_10 = 0
        rr_sum = 0.0
        ndcg_sum = 0.0
        latencies_ms: list[float] = []

        for probe in STAGE2_A1_PROBE_QUERIES:
            t0 = time.perf_counter()
            hits = pipeline.retrieve(probe["query"], method=method, top_k=10, expand_parent=expand_parent)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            rel_grades: dict[str, float] = {}
            first_rel_rank = None
            for rank, h in enumerate(hits, start=1):
                if _is_relevant_hit(h, probe, use_expanded=expand_parent):
                    rel_grades[h["chunk_id"]] = 1.0
                    if first_rel_rank is None:
                        first_rel_rank = rank
            if first_rel_rank is not None:
                if first_rel_rank <= 5:
                    hit_at_5 += 1
                if first_rel_rank <= 10:
                    hit_at_10 += 1
                rr_sum += 1.0 / first_rel_rank
                ndcg_sum += ndcg_at_k([h["chunk_id"] for h in hits], rel_grades, k=10)

        n_q = len(STAGE2_A1_PROBE_QUERIES)
        results["methods"][method] = {
            "passage_recall_at_5": round(hit_at_5 / n_q, 4),
            "passage_recall_at_10": round(hit_at_10 / n_q, 4),
            "ndcg_at_10": round(ndcg_sum / n_q, 4),
            "mrr_at_10": round(rr_sum / n_q, 4),
            "avg_query_latency_ms": round(sum(latencies_ms) / n_q, 2),
        }
        LOGGER.info(
            "A2 [%s | %s]: R@5=%.4f | R@10=%.4f | nDCG@10=%.4f | MRR@10=%.4f | latency=%.1f ms",
            variant,
            method,
            results["methods"][method]["passage_recall_at_5"],
            results["methods"][method]["passage_recall_at_10"],
            results["methods"][method]["ndcg_at_10"],
            results["methods"][method]["mrr_at_10"],
            results["methods"][method]["avg_query_latency_ms"],
        )

    out_path = Path(f"experiments/runs/dev/a2_stage3_preliminary_{variant}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Hasil verifikasi awal A2 disimpan ke %s", out_path)
    return results


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _eval_retrieval_on_split(
    pipeline: RetrieverPipeline,
    queries: list[dict[str, Any]],
    qrels_by_qid: dict[str, list[dict[str, Any]]],
    method: str,
    expand_parent: bool = False,
) -> dict[str, Any]:
    """Evaluasi resmi retrieval terhadap qrels.jsonl (doc-level & passage/pasal-level)."""
    answerable = [q for q in queries if not q.get("unanswerable")]
    doc_r5, doc_r10, doc_mrr10, doc_ndcg10 = [], [], [], []
    pas_r5, pas_r10 = [], []
    ctx_top5_tokens: list[int] = []
    latencies_ms: list[float] = []

    for q in answerable:
        qid = q["qid"]
        qrels = [r for r in qrels_by_qid.get(qid, []) if not r.get("unanswerable") and r.get("doc_id")]
        if not qrels:
            continue

        rel_doc_grades: dict[str, float] = {}
        rel_targets: list[tuple[str, str, str]] = []
        for qr in qrels:
            did = qr["doc_id"]
            rel_doc_grades[did] = max(rel_doc_grades.get(did, 0.0), float(qr.get("rel_level", 1)))
            rel_targets.append((did, qr.get("passage_id") or "", (qr.get("pasal_or_heading") or "").lower()))

        t0 = time.perf_counter()
        hits = pipeline.retrieve(q["query"], method=method, top_k=10, expand_parent=expand_parent)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        top5 = hits[:5]
        ctx_top5_tokens.append(
            sum(int(h.get("expanded_token_count", h.get("token_count", 0))) if expand_parent else int(h.get("token_count", 0)) for h in top5)
        )

        # Deduplicated document ranking untuk Doc Recall / MRR / nDCG
        seen_docs: list[str] = []
        for h in hits:
            did = h.get("doc_id", "")
            if did and did not in seen_docs:
                seen_docs.append(did)

        doc_r5.append(passage_recall_at_k(seen_docs, rel_doc_grades.keys(), k=5))
        doc_r10.append(passage_recall_at_k(seen_docs, rel_doc_grades.keys(), k=10))
        doc_mrr10.append(mrr_at_k(seen_docs, rel_doc_grades.keys(), k=10))
        doc_ndcg10.append(ndcg_at_k(seen_docs, rel_doc_grades, k=10))

        # Passage/Pasal-level recall lintas strategi chunking
        def _matched_targets(hit_slice: list[dict[str, Any]]) -> float:
            matched = 0
            for t_did, t_pid, t_pasal in rel_targets:
                ok = False
                for h in hit_slice:
                    if h.get("doc_id") != t_did:
                        continue
                    if h.get("chunk_id") == t_pid:
                        ok = True
                        break
                    h_txt = (h.get("expanded_text") if expand_parent and h.get("expanded_text") else h.get("text") or "").lower()
                    h_pasal = (h.get("pasal") or "").lower()
                    h_hp = (h.get("heading_path") or "").lower()
                    if not t_pasal or t_pasal == h_pasal or t_pasal in h_hp or t_pasal in h_txt:
                        ok = True
                        break
                if ok:
                    matched += 1
            return matched / len(rel_targets)

        pas_r5.append(_matched_targets(hits[:5]))
        pas_r10.append(_matched_targets(hits[:10]))

    n = max(len(doc_r5), 1)
    return {
        "num_answerable_queries": len(doc_r5),
        "doc_recall_at_5": round(sum(doc_r5) / n, 4),
        "doc_recall_at_10": round(sum(doc_r10) / n, 4),
        "passage_recall_at_5": round(sum(pas_r5) / n, 4),
        "passage_recall_at_10": round(sum(pas_r10) / n, 4),
        "ndcg_at_10": round(sum(doc_ndcg10) / n, 4),
        "mrr_at_10": round(sum(doc_mrr10) / n, 4),
        "avg_context_length_top5_tokens": round(sum(ctx_top5_tokens) / n, 1),
        "avg_query_latency_ms": round(sum(latencies_ms) / n, 2),
    }


def run_a1_a2_official_dev(
    split_path: Path | str = "data/benchmark/splits/dev.jsonl",
    qrels_path: Path | str = "data/benchmark/qrels.jsonl",
    retrieval_cfg_path: Path | str = "configs/retrieval_a2.yaml",
) -> dict[str, Any]:
    """Jalankan ablasi resmi A1 (Chunking) & A2 (Retrieval) pada split dev.jsonl (tanpa menyentuh test_locked)."""
    queries = _load_jsonl(Path(split_path))
    qrels_rows = _load_jsonl(Path(qrels_path))
    qrels_by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in qrels_rows:
        qrels_by_qid[row["qid"]].append(row)

    cfg = yaml.safe_load(Path(retrieval_cfg_path).read_text(encoding="utf-8"))
    e_cfg = cfg["embedding"]
    r_cfg = cfg["reranker"]

    shared_embedder = MultilingualEmbedder(
        model_name=e_cfg["model_name"],
        query_prefix=e_cfg.get("query_prefix", "query: "),
        passage_prefix=e_cfg.get("passage_prefix", "passage: "),
        normalize_embeddings=e_cfg.get("normalize_embeddings", True),
        max_seq_length=e_cfg.get("max_seq_length", 512),
        batch_size=e_cfg.get("batch_size", 64),
        device=e_cfg.get("device", "auto"),
    )
    shared_reranker = MultilingualReranker(
        model_name=r_cfg["model_name"],
        max_length=r_cfg.get("max_length", 512),
        batch_size=r_cfg.get("batch_size", 16),
        device=r_cfg.get("device", "auto"),
    )

    out: dict[str, Any] = {
        "split": str(Path(split_path).as_posix()),
        "total_split_queries": len(queries),
        "answerable_queries": sum(1 for q in queries if not q.get("unanswerable")),
        "unanswerable_queries": sum(1 for q in queries if q.get("unanswerable")),
        "a1_chunking_under_hybrid": {},
        "a2_retrieval_under_heading_aware": {},
    }

    # 1. Ablasi A1 (variabel berubah: chunking strategy; retrieval tetap = hybrid)
    pipelines: dict[str, RetrieverPipeline] = {}
    for variant in ("fixed", "heading_aware", "hierarchical"):
        pipe = RetrieverPipeline(
            variant=variant,
            config_path=retrieval_cfg_path,
            embedder=shared_embedder,
            reranker=shared_reranker,
            load_reranker=False,
        )
        pipelines[variant] = pipe
        if variant == "hierarchical":
            out["a1_chunking_under_hybrid"]["hierarchical_child"] = _eval_retrieval_on_split(
                pipe, queries, qrels_by_qid, method="hybrid", expand_parent=False
            )
            out["a1_chunking_under_hybrid"]["hierarchical_parent_expanded"] = _eval_retrieval_on_split(
                pipe, queries, qrels_by_qid, method="hybrid", expand_parent=True
            )
        else:
            out["a1_chunking_under_hybrid"][variant] = _eval_retrieval_on_split(
                pipe, queries, qrels_by_qid, method="hybrid", expand_parent=False
            )
        LOGGER.info("A1 dev [%s]: %s", variant, out["a1_chunking_under_hybrid"].get(variant) or out["a1_chunking_under_hybrid"]["hierarchical_parent_expanded"])

    # 2. Ablasi A2 (variabel berubah: retrieval method; chunking tetap = heading_aware)
    ha_pipe = pipelines["heading_aware"]
    for method in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        out["a2_retrieval_under_heading_aware"][method] = _eval_retrieval_on_split(
            ha_pipe, queries, qrels_by_qid, method=method, expand_parent=False
        )
        LOGGER.info("A2 dev [%s]: %s", method, out["a2_retrieval_under_heading_aware"][method])

    # 3. Breakdown formal vs casual_non_detail pada hybrid & hybrid_rerank
    out["style_breakdown_dev"] = {}
    for style in ("formal", "casual_non_detail"):
        sub_q = [q for q in queries if q.get("query_style") == style]
        if sub_q:
            out["style_breakdown_dev"][style] = {
                "dense": _eval_retrieval_on_split(ha_pipe, sub_q, qrels_by_qid, method="dense", expand_parent=False),
                "bm25": _eval_retrieval_on_split(ha_pipe, sub_q, qrels_by_qid, method="bm25", expand_parent=False),
                "hybrid": _eval_retrieval_on_split(ha_pipe, sub_q, qrels_by_qid, method="hybrid", expand_parent=False),
                "hybrid_rerank": _eval_retrieval_on_split(ha_pipe, sub_q, qrels_by_qid, method="hybrid_rerank", expand_parent=False),
            }

    out_path = Path("experiments/runs/dev/a1_a2_official_dev.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Hasil resmi A1 & A2 pada dev.jsonl disimpan ke %s", out_path)
    return out


RAG_ABLATION_CONFIGS = {
    "a3": "configs/ablations/a3_verifier.yaml",
    "a4": "configs/ablations/a4_lora.yaml",
    "a5": "configs/ablations/a5_tools.yaml",
    "a6": "configs/ablations/a6_adaptive_policy.yaml",
    "a7": "configs/ablations/a7_context_budget.yaml",
}


# Pemetaan varian ablasi yang konfigurasinya 100% identik dengan sistem B3-B6
# (memungkinkan reuse deterministik tanpa menghitung ulang 50 query yang sama)
IDENTICAL_SYSTEM_SUMMARY_MAP: dict[tuple[str, str], str] = {
    ("a3_verifier", "A3-1_no_verifier"): "b3_hybrid_rag",
    ("a6_adaptive_policy", "A6-1_fixed_retrieval"): "b3_hybrid_rag",
    ("a4_lora", "A4-1_no_adapter"): "b4_adaptive_rag",
    ("a4_lora", "A4-2_lora_adapter"): "b5_rag_lora",
    ("a5_tools", "A5-2_with_guarded_tools"): "b6_agentic_guarded",
}


def run_rag_ablation(
    ablation_key: str,
    split: str = "dev",
    backend: str = "ollama",
    limit: int | None = None,
    shared_retrievers: dict[str, RetrieverPipeline] | None = None,
    shared_base_llm: Any = None,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Jalankan eksperimen ablasi terkontrol A3, A4, A5, A6, atau A7 (1 variabel berubah per run)."""
    import shutil
    from src.evaluation.harness import evaluate_pipeline
    from src.rag.llm_client import LLMClient
    from src.rag.pipelines import build_pipeline_from_yaml

    cfg_path = Path(RAG_ABLATION_CONFIGS[ablation_key])
    ab_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base_sys_yaml = ab_cfg["base_system"]
    split_path = "data/benchmark/splits/test_locked.jsonl" if split == "test_locked" else "data/benchmark/splits/dev.jsonl"
    out_dir = Path("experiments/runs") / ("test" if split == "test_locked" else "dev")
    out_dir.mkdir(parents=True, exist_ok=True)

    if shared_retrievers is None:
        embedder = MultilingualEmbedder()
        reranker = MultilingualReranker()
        shared_retrievers = {
            "heading_aware": RetrieverPipeline(
                variant="heading_aware", embedder=embedder, reranker=reranker, load_reranker=False
            )
        }

    base_llm = shared_base_llm or LLMClient(config_path="configs/base_model.yaml", backend_override=backend)

    report: dict[str, Any] = {
        "ablation_id": ab_cfg["ablation_id"],
        "variable_changed": ab_cfg["variable_changed"],
        "base_system": base_sys_yaml,
        "split": split,
        "backend": backend,
        "limit": limit,
        "variants": {},
    }

    for var in ab_cfg["variants"]:
        v_name = var["name"]
        overrides = var.get("overrides") or {}
        run_label = f"{ab_cfg['ablation_id']}__{v_name}_{backend}"

        # Reuse deterministik jika varian identik 100% dengan hasil B3-B6 pada split & backend yang sama
        reused_sys = IDENTICAL_SYSTEM_SUMMARY_MAP.get((ab_cfg["ablation_id"], v_name)) if (reuse_existing and limit is None) else None
        reused_sum_path = out_dir / f"{reused_sys}_{backend}_summary.json" if reused_sys else None
        if reused_sum_path and reused_sum_path.is_file():
            summary = json.loads(reused_sum_path.read_text(encoding="utf-8"))
            shutil.copy2(reused_sum_path, out_dir / f"{run_label}_summary.json")
            reused_pred_path = out_dir / f"{reused_sys}_{backend}_predictions.jsonl"
            if reused_pred_path.is_file():
                shutil.copy2(reused_pred_path, out_dir / f"{run_label}_predictions.jsonl")
            LOGGER.info("[%s] Reuse deterministik hasil identik dari %s", run_label, reused_sum_path.name)
        else:
            use_llm = None if overrides.get("use_lora_adapter") else base_llm
            pipe = build_pipeline_from_yaml(
                system_yaml_path=base_sys_yaml,
                overrides=overrides,
                backend_override=backend,
                shared_retrievers=shared_retrievers,
                shared_llm=use_llm,
            )
            summary = evaluate_pipeline(
                pipeline=pipe,
                split_path=split_path,
                output_dir=out_dir,
                run_label=run_label,
                limit=limit,
            )

        report["variants"][v_name] = {
            "overrides": overrides,
            "retrieval_metrics": summary["retrieval_metrics"],
            "generation_metrics": summary["generation_metrics"],
            "agent_metrics": summary["agent_metrics"],
            "resource_metrics": summary["resource_metrics"],
        }

    out_file = out_dir / f"{ab_cfg['ablation_id']}_{backend}_comparison.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Laporan ablasi %s disimpan ke %s", ablation_key, out_file)
    return report


def run_all_stage4_ablations(
    split: str = "dev",
    backend: str = "huggingface",
    limit: int | None = None,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    """Jalankan seluruh ablasi Tahap 4 (A3, A6, A4, A5, A7) dalam 1 proses (model dimuat sekali saja)."""
    from src.rag.llm_client import LLMClient

    embedder = MultilingualEmbedder()
    reranker = MultilingualReranker()
    shared_retrievers = {
        "heading_aware": RetrieverPipeline(
            variant="heading_aware", embedder=embedder, reranker=reranker, load_reranker=False
        )
    }
    shared_base_llm = LLMClient(config_path="configs/base_model.yaml", backend_override=backend)

    all_out: dict[str, Any] = {}
    for key in ("a3", "a6", "a4", "a5", "a7"):
        all_out[key] = run_rag_ablation(
            key,
            split=split,
            backend=backend,
            limit=limit,
            shared_retrievers=shared_retrievers,
            shared_base_llm=shared_base_llm,
            reuse_existing=reuse_existing,
        )
    return all_out


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Runner Eksperimen Ablasi A1-A7")
    parser.add_argument(
        "--ablation",
        default="a1_a2_dev",
        choices=["a1_stage2_prelim", "a2_stage3_prelim", "a1_a2_dev", "a3", "a4", "a5", "a6", "a7", "all_rag", "all_stage4"],
        help="Pilih eksperimen ablasi yang dijalankan",
    )
    parser.add_argument(
        "--variant",
        default="heading_aware",
        choices=["fixed", "heading_aware", "hierarchical"],
        help="Varian chunking untuk a2_stage3_prelim",
    )
    parser.add_argument("--split", default="dev", choices=["dev", "test_locked"])
    parser.add_argument("--backend", default="ollama", choices=["ollama", "huggingface", "openai_compatible", "mock"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse hasil B3-B6 yang konfigurasinya 100%% identik")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.ablation == "a1_stage2_prelim":
        res = run_a1_stage2_prelim()
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.ablation == "a2_stage3_prelim":
        res = run_a2_stage3_prelim(variant=args.variant)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.ablation == "a1_a2_dev":
        res = run_a1_a2_official_dev()
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.ablation == "all_stage4":
        res = run_all_stage4_ablations(
            split=args.split,
            backend=args.backend,
            limit=args.limit,
            reuse_existing=True,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.ablation == "all_rag":
        all_out = {}
        for key in ("a3", "a6", "a5", "a7"):
            all_out[key] = run_rag_ablation(
                key, split=args.split, backend=args.backend, limit=args.limit, reuse_existing=args.reuse_existing
            )
        print(json.dumps(all_out, indent=2, ensure_ascii=False))
    else:
        res = run_rag_ablation(
            args.ablation, split=args.split, backend=args.backend, limit=args.limit, reuse_existing=args.reuse_existing
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
