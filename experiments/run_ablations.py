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
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.evaluation.retrieval_metrics import ndcg_at_k
from src.retrieval.bm25_store import BM25Store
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


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Runner Eksperimen Ablasi A1-A7")
    parser.add_argument(
        "--ablation",
        default="a1_stage2_prelim",
        choices=["a1_stage2_prelim", "a2_stage3_prelim"],
        help="Pilih eksperimen ablasi yang dijalankan",
    )
    parser.add_argument(
        "--variant",
        default="heading_aware",
        choices=["fixed", "heading_aware", "hierarchical"],
        help="Varian chunking untuk a2_stage3_prelim",
    )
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


if __name__ == "__main__":
    main()
