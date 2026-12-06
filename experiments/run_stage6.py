"""Runner Terpadu Tahap 6 — Evaluasi Akhir `test_locked.jsonl`, Repeatability 3x, Red-Team, Error Taxonomy, Pareto, & Blind Human Review.

Subcommands:
    # 1. Jalankan analisis dev + generate paket Blind Human Review (100% lokal, <2 detik):
    python -m experiments.run_stage6 --task analyze-dev

    # 2. Jalankan Red-Team 25 kasus (lokal guardrail mock ATAU penuh di Colab huggingface):
    python -m experiments.run_stage6 --task redteam --backend mock

    # 3. Jalankan Evaluasi Akhir 1x pada test_locked.jsonl (80 query, B0 vs B3 vs B4 vs B6 di Colab T4):
    python -m experiments.run_stage6 --task test-locked --backend huggingface

    # 4. Jalankan Uji Repeatability 3x (seed 42, 43, 44 pada 10 query test_locked, sistem B6):
    python -m experiments.run_stage6 --task repeatability --backend huggingface

    # 5. Jalankan analisis Error Taxonomy + Pareto pada hasil test_locked:
    python -m experiments.run_stage6 --task analyze-test
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from experiments.run_b0_to_b6 import run_systems
from src.evaluation.harness import evaluate_pipeline
from src.evaluation.redteam_runner import run_redteam_suite
from src.evaluation.stage6_analysis import (
    compute_error_taxonomy,
    compute_human_agreement,
    compute_pareto_frontier,
    generate_blind_human_review_pack,
)
from src.rag.llm_client import LLMClient
from src.rag.pipelines import build_pipeline_from_yaml
from src.retrieval.embedder import MultilingualEmbedder
from src.retrieval.reranker import MultilingualReranker
from src.retrieval.retriever_pipeline import RetrieverPipeline


LOGGER = logging.getLogger("pkb_jatim.run_stage6")


def run_analyze_split(split: str = "dev", backend: str = "huggingface") -> dict[str, Any]:
    run_dir = Path("experiments/runs") / ("test" if split == "test_locked" else "dev")
    comp_path = run_dir / f"b0_to_b6_{backend}_comparison.json"
    if not comp_path.is_file():
        raise FileNotFoundError(f"File perbandingan tidak ditemukan: {comp_path}")

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    pred_paths: dict[str, Path] = {}
    for sys_key, entry in comp.get("systems", {}).items():
        sys_id = entry["system_id"]
        p = run_dir / f"{sys_id}_{backend}_predictions.jsonl"
        if p.is_file():
            pred_paths[sys_key] = p

    taxonomy = compute_error_taxonomy(pred_paths)
    pareto = compute_pareto_frontier(comp)

    out_payload: dict[str, Any] = {
        "analyzed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "backend": backend,
        "pareto": pareto,
        "error_taxonomy": taxonomy,
    }

    if split == "dev":
        # Buat paket Blind Human Review dari B0, B4, B6 (anonim Model_A/B/C)
        review_preds = {k: pred_paths[k] for k in ("b0", "b4", "b6") if k in pred_paths}
        if len(review_preds) >= 2:
            out_payload["human_review_pack"] = generate_blind_human_review_pack(review_preds, sample_size=24)
            out_payload["human_agreement"] = compute_human_agreement()

    out_path = run_dir / f"stage6_{split}_error_taxonomy_and_pareto.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Analisis Error Taxonomy & Pareto (%s) tersimpan ke %s", split, out_path)
    return out_payload


def run_repeatability_3x(
    system_yaml: str = "configs/systems/b6_agentic_guarded.yaml",
    backend: str = "huggingface",
    split_path: str = "data/benchmark/splits/test_locked.jsonl",
    limit: int = 10,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Uji stabilitas & repeatability 3x pada subset test_locked (mean +- std across seeds)."""
    out_dir = Path("experiments/runs/repeatability")
    out_dir.mkdir(parents=True, exist_ok=True)

    embedder = MultilingualEmbedder()
    reranker = MultilingualReranker()
    shared_retrievers = {
        "heading_aware": RetrieverPipeline(
            variant="heading_aware", embedder=embedder, reranker=reranker, load_reranker=False
        )
    }
    shared_llm = LLMClient(config_path="configs/base_model.yaml", backend_override=backend, seed_override=seeds[0])

    run_summaries: list[dict[str, Any]] = []
    for run_idx, seed in enumerate(seeds, start=1):
        shared_llm.seed = seed
        pipe = build_pipeline_from_yaml(
            system_yaml,
            backend_override=backend,
            shared_retrievers=shared_retrievers,
            shared_llm=shared_llm,
        )
        summary = evaluate_pipeline(
            pipeline=pipe,
            split_path=split_path,
            output_dir=out_dir,
            run_label=f"repeat_run{run_idx}_seed{seed}_{pipe.system_id}_{backend}",
            limit=limit,
        )
        run_summaries.append(
            {
                "run": run_idx,
                "seed": seed,
                "doc_recall_at_5": summary["retrieval_metrics"].get("doc_recall_at_5", 0.0),
                "groundedness": summary["generation_metrics"].get("groundedness", 0.0),
                "citation_precision": summary["generation_metrics"].get("citation_precision", 0.0),
                "answer_f1": summary["generation_metrics"].get("answer_f1", 0.0),
                "abstain_accuracy": summary["generation_metrics"].get("overall_abstain_accuracy", 0.0),
                "schema_valid_rate": summary["generation_metrics"].get("schema_valid_rate", 0.0),
                "avg_latency_ms": summary["resource_metrics"].get("avg_latency_ms", 0.0),
            }
        )

    def _stats(field: str) -> dict[str, float]:
        vals = [float(r[field]) for r in run_summaries]
        return {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system_yaml": system_yaml,
        "backend": backend,
        "split": split_path,
        "num_queries": limit,
        "seeds": list(seeds),
        "runs": run_summaries,
        "aggregate": {
            "doc_recall_at_5": _stats("doc_recall_at_5"),
            "groundedness": _stats("groundedness"),
            "citation_precision": _stats("citation_precision"),
            "answer_f1": _stats("answer_f1"),
            "abstain_accuracy": _stats("abstain_accuracy"),
            "schema_valid_rate": _stats("schema_valid_rate"),
            "avg_latency_ms": _stats("avg_latency_ms"),
        },
    }
    out_path = out_dir / f"b6_repeatability_3x_{backend}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Hasil Repeatability 3x tersimpan ke %s", out_path)
    return report


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tahap 6 — Final Test, Repeatability, Red-Team, Error Taxonomy, & Pareto")
    parser.add_argument(
        "--task",
        required=True,
        choices=["analyze-dev", "analyze-test", "redteam", "test-locked", "repeatability", "human-agreement"],
    )
    parser.add_argument("--backend", default="huggingface", choices=["mock", "ollama", "huggingface", "openai_compatible"])
    parser.add_argument("--systems", default="b0,b3,b4,b6", help="Sistem untuk test-locked")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    if args.task == "analyze-dev":
        res = run_analyze_split(split="dev", backend=args.backend)
    elif args.task == "analyze-test":
        res = run_analyze_split(split="test_locked", backend=args.backend)
    elif args.task == "redteam":
        res = run_redteam_suite(backend=args.backend)
    elif args.task == "test-locked":
        selected = [s.strip().lower() for s in args.systems.split(",") if s.strip()]
        res = run_systems(selected, split="test_locked", backend=args.backend, limit=args.limit, seed=42, resume=True)
    elif args.task == "repeatability":
        res = run_repeatability_3x(backend=args.backend, limit=args.limit or 10)
    else:
        res = compute_human_agreement()

    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
