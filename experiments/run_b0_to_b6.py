"""Runner perbandingan utama sistem B0–B6 pada split benchmark yang sama (Tahap 4 & 5).

Contoh pemakaian:
    # Smoke test lokal cepat (offline mock):
    python -m experiments.run_b0_to_b6 --backend mock --split dev --limit 10

    # Eksekusi lokal via Ollama (Qwen2.5-1.5B-Instruct):
    python -m experiments.run_b0_to_b6 --backend ollama --split dev --systems b0,b1,b2,b3,b4,b6

    # Eksekusi penuh B0–B6 di Google Colab T4 GPU (termasuk B5 LoRA):
    python -m experiments.run_b0_to_b6 --backend huggingface --split dev --systems b0,b1,b2,b3,b4,b5,b6
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Iterable

from src.evaluation.harness import evaluate_pipeline
from src.rag.llm_client import LLMClient
from src.rag.pipelines import build_pipeline_from_yaml
from src.retrieval.embedder import MultilingualEmbedder
from src.retrieval.reranker import MultilingualReranker
from src.retrieval.retriever_pipeline import RetrieverPipeline


LOGGER = logging.getLogger("pkb_jatim.run_b0_to_b6")

SYSTEM_YAML_MAP = {
    "b0": "configs/systems/b0_direct.yaml",
    "b1": "configs/systems/b1_structured.yaml",
    "b2": "configs/systems/b2_naive_rag.yaml",
    "b3": "configs/systems/b3_hybrid_rag.yaml",
    "b4": "configs/systems/b4_adaptive_rag.yaml",
    "b5": "configs/systems/b5_rag_lora.yaml",
    "b6": "configs/systems/b6_agentic_guarded.yaml",
}

SPLIT_MAP = {
    "dev": "data/benchmark/splits/dev.jsonl",
    "test_locked": "data/benchmark/splits/test_locked.jsonl",
}


def run_systems(
    systems: list[str],
    split: str = "dev",
    backend: str = "ollama",
    limit: int | None = None,
    seed: int = 42,
    resume: bool = False,
) -> dict[str, Any]:
    split_path = SPLIT_MAP[split]
    out_dir = Path("experiments/runs") / ("test" if split == "test_locked" else "dev")

    # Pre-load shared embedder, reranker, & retrievers agar hemat RAM/waktu
    needs_fixed = "b2" in systems
    needs_ha = any(s in systems for s in ("b3", "b4", "b5", "b6"))

    shared_retrievers: dict[str, RetrieverPipeline] = {}
    if needs_fixed or needs_ha:
        embedder = MultilingualEmbedder()
        reranker = MultilingualReranker() if needs_ha else None
        if needs_fixed:
            shared_retrievers["fixed"] = RetrieverPipeline(
                variant="fixed", embedder=embedder, reranker=reranker, load_reranker=False
            )
        if needs_ha:
            shared_retrievers["heading_aware"] = RetrieverPipeline(
                variant="heading_aware", embedder=embedder, reranker=reranker, load_reranker=False
            )

    # Base LLM tunggal untuk B0–B4 & B6 (B5 memuat adapter LoRA tersendiri di atas base model yang sama)
    shared_base_llm = LLMClient(
        config_path="configs/base_model.yaml",
        backend_override=backend,
        seed_override=seed,
    )

    comparison: dict[str, Any] = {
        "split": split,
        "backend": backend,
        "seed": seed,
        "limit": limit,
        "systems": {},
    }

    for sys_key in systems:
        yaml_path = SYSTEM_YAML_MAP[sys_key]
        use_shared_llm = None if sys_key == "b5" else shared_base_llm
        pipe = build_pipeline_from_yaml(
            system_yaml_path=yaml_path,
            backend_override=backend,
            shared_retrievers=shared_retrievers,
            shared_llm=use_shared_llm,
        )
        run_label = f"{pipe.system_id}_{backend}"
        existing_summary_path = out_dir / f"{run_label}_summary.json"
        if resume and limit is None and existing_summary_path.is_file():
            summary = json.loads(existing_summary_path.read_text(encoding="utf-8"))
            LOGGER.info("[%s] Resume: memuat hasil yang sudah selesai dari %s", run_label, existing_summary_path.name)
        else:
            summary = evaluate_pipeline(
                pipeline=pipe,
                split_path=split_path,
                output_dir=out_dir,
                run_label=run_label,
                limit=limit,
            )
        comparison["systems"][sys_key] = {
            "system_id": pipe.system_id,
            "model": summary["model_name"],
            "retrieval_metrics": summary["retrieval_metrics"],
            "generation_metrics": summary["generation_metrics"],
            "agent_metrics": summary["agent_metrics"],
            "resource_metrics": summary["resource_metrics"],
        }

    comp_path = out_dir / f"b0_to_b6_{backend}_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Tabel perbandingan B0-B6 tersimpan ke %s", comp_path)
    return comparison


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Runner Perbandingan Utama B0–B6 (RAG PKB Jawa Timur)")
    parser.add_argument("--systems", default="b0,b1,b2,b3,b4,b5,b6", help="Comma-separated: b0,b1,b2,b3,b4,b5,b6")
    parser.add_argument("--split", default="dev", choices=["dev", "test_locked"])
    parser.add_argument("--backend", default="ollama", choices=["ollama", "huggingface", "openai_compatible", "mock"])
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah query (mis. untuk smoke test)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    selected = [s.strip().lower() for s in args.systems.split(",") if s.strip()]
    res = run_systems(selected, split=args.split, backend=args.backend, limit=args.limit, seed=args.seed)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
