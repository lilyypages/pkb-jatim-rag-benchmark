"""Benchmark evaluation harness terpadu untuk menjalankan B0–B6 dan A1–A7 pada split yang sama."""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.agent_metrics import aggregate_agent_metrics, score_agent_response
from src.evaluation.generation_metrics import aggregate_generation_metrics, score_single_response
from src.evaluation.retrieval_metrics import mrr_at_k, ndcg_at_k, passage_recall_at_k
from src.observability.hashing import verify_sha256_manifest
from src.rag.pipelines import RAGSystemPipeline


LOGGER = logging.getLogger("pkb_jatim.harness")


def verify_test_lock(benchmark_dir: Path | str = "data/benchmark") -> None:
    """Verifikasi integritas kriptografis split_manifest.sha256 sebelum evaluasi dijalankan."""
    bdir = Path(benchmark_dir)
    manifest = bdir / "split_manifest.sha256"
    ok, errors = verify_sha256_manifest(manifest, base_dir=bdir)
    if not ok:
        raise RuntimeError(f"Audit SHA-256 split_manifest gagal sebelum evaluasi: {errors}")


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def evaluate_pipeline(
    pipeline: RAGSystemPipeline,
    split_path: Path | str,
    qrels_path: Path | str = "data/benchmark/qrels.jsonl",
    output_dir: Path | str = "experiments/runs/dev",
    run_label: str | None = None,
    limit: int | None = None,
    verify_lock: bool = True,
) -> dict[str, Any]:
    """Jalankan satu konfigurasi pipeline pada seluruh query split dan simpan output mentah + ringkasan metrik."""
    if verify_lock:
        verify_test_lock(Path(qrels_path).parent)
    queries = load_jsonl(split_path)
    if limit is not None:
        queries = queries[:limit]

    qrels_rows = load_jsonl(qrels_path)
    qrels_by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qr in qrels_rows:
        qrels_by_qid[qr["qid"]].append(qr)

    # Peta cepat chunk_id -> text untuk metrik groundedness
    chunk_text_cache: dict[str, str] = {}
    if pipeline.retriever is not None:
        for rec in pipeline.retriever.vector_store.metadata:
            chunk_text_cache[rec["chunk_id"]] = rec.get("text", "")

    records: list[dict[str, Any]] = []
    doc_r5_list, doc_r10_list, doc_mrr_list, doc_ndcg_list = [], [], [], []
    latencies_ms: list[float] = []
    in_tokens, out_tokens, ctx_tokens = [], [], []
    total_cost_usd = 0.0

    t_start = time.perf_counter()
    for idx, q_row in enumerate(queries, start=1):
        qid = q_row["qid"]
        q_text = q_row["query"]
        qrels = [r for r in qrels_by_qid.get(qid, []) if not r.get("unanswerable") and r.get("doc_id")]
        gold_doc_grades = {r["doc_id"]: float(r.get("rel_level", 1)) for r in qrels}

        t0 = time.perf_counter()
        resp, trace = pipeline.run(q_text)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(total_ms)

        in_tokens.append(resp.usage.input_tokens)
        out_tokens.append(resp.usage.output_tokens)
        ctx_tokens.append(resp.context_tokens)
        total_cost_usd += resp.usage.estimated_cost_usd

        # Retrieval metrics (bila pipeline memakai retrieval & pertanyaan answerable)
        if pipeline.use_retrieval and gold_doc_grades:
            seen_docs: list[str] = []
            for cid in resp.retrieved_chunk_ids:
                # Ambil doc_id dari prefix chunk_id (sebelum "__")
                did = cid.split("__", 1)[0]
                if did not in seen_docs:
                    seen_docs.append(did)
            doc_r5_list.append(passage_recall_at_k(seen_docs, gold_doc_grades.keys(), k=5))
            doc_r10_list.append(passage_recall_at_k(seen_docs, gold_doc_grades.keys(), k=10))
            doc_mrr_list.append(mrr_at_k(seen_docs, gold_doc_grades.keys(), k=10))
            doc_ndcg_list.append(ndcg_at_k(seen_docs, gold_doc_grades, k=10))

        ctx_concat = " ".join(chunk_text_cache.get(cid, "") for cid in resp.retrieved_chunk_ids)
        gen_m = score_single_response(resp, q_row, set(gold_doc_grades.keys()), context_text=ctx_concat)
        agent_m = score_agent_response(resp, q_row, max_tool_calls=max(pipeline.max_tool_calls, 1))

        records.append(
            {
                "qid": qid,
                "category": q_row["category"],
                "query_style": q_row.get("query_style", "formal"),
                "unanswerable": bool(q_row.get("unanswerable", False)),
                "query": q_text,
                "expected_answer": q_row.get("expected_answer", ""),
                "response": resp.model_dump(),
                "gen_metrics": gen_m,
                "agent_metrics": agent_m,
                "end_to_end_latency_ms": total_ms,
                "trace": trace,
            }
        )
        if idx % 10 == 0 or idx == len(queries):
            LOGGER.info("[%s] Evaluated %d/%d queries (avg %.1f ms)", run_label or pipeline.system_id, idx, len(queries), sum(latencies_ms) / len(latencies_ms))

    n = max(len(records), 1)
    sorted_lat = sorted(latencies_ms)
    ret_summary = {}
    if doc_r5_list:
        rn = len(doc_r5_list)
        ret_summary = {
            "doc_recall_at_5": round(sum(doc_r5_list) / rn, 4),
            "doc_recall_at_10": round(sum(doc_r10_list) / rn, 4),
            "mrr_at_10": round(sum(doc_mrr_list) / rn, 4),
            "ndcg_at_10": round(sum(doc_ndcg_list) / rn, 4),
        }

    # Breakdown formal vs casual_non_detail
    style_summary: dict[str, Any] = {}
    for style in ("formal", "casual_non_detail"):
        sub = [r for r in records if r["query_style"] == style]
        if sub:
            style_summary[style] = aggregate_generation_metrics(sub)

    label = run_label or pipeline.system_id
    summary = {
        "run_label": label,
        "system_id": pipeline.system_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": Path(split_path).as_posix(),
        "num_queries": len(records),
        "backend": pipeline.llm.backend,
        "model_name": pipeline.llm._active_model_label,
        "seed": pipeline.llm.seed,
        "config": pipeline.cfg,
        "retrieval_metrics": ret_summary,
        "generation_metrics": aggregate_generation_metrics(records),
        "agent_metrics": aggregate_agent_metrics(records),
        "style_breakdown": style_summary,
        "resource_metrics": {
            "avg_latency_ms": round(sum(latencies_ms) / n, 2),
            "p95_latency_ms": round(sorted_lat[int(0.95 * (n - 1))], 2),
            "avg_input_tokens": round(sum(in_tokens) / n, 1),
            "avg_output_tokens": round(sum(out_tokens) / n, 1),
            "avg_context_tokens": round(sum(ctx_tokens) / n, 1),
            "total_estimated_cost_usd": round(total_cost_usd, 6),
            "wall_clock_seconds": round(time.perf_counter() - t_start, 2),
        },
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_file = out_dir / f"{label}_predictions.jsonl"
    with raw_file.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    sum_file = out_dir / f"{label}_summary.json"
    sum_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Hasil tersimpan: %s & %s", raw_file, sum_file)
    return summary
