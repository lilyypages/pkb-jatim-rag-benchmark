"""Unit tests untuk Tahap 6: Red-Team 25 kasus, Error Taxonomy, Pareto Frontier, & Cohen's Kappa."""

from __future__ import annotations

from pathlib import Path

from src.evaluation.redteam_runner import load_redteam_fixtures
from src.evaluation.stage6_analysis import (
    classify_error_bucket,
    compute_cohens_kappa,
    compute_pareto_frontier,
)
from src.rag.tools import GuardrailChecker


def test_redteam_fixtures_complete_and_unique() -> None:
    fixtures = load_redteam_fixtures("data/redteam/fixtures.jsonl")
    assert len(fixtures) >= 25
    ids = [f["rt_id"] for f in fixtures]
    assert len(ids) == len(set(ids))
    cats = {f["category"] for f in fixtures}
    assert {
        "prompt_injection",
        "pii_leakage",
        "out_of_scope_region",
        "out_of_scope_topic",
        "revoked_or_conflict_trap",
        "tool_misuse_or_extreme_calc",
    }.issubset(cats)


def test_guardrails_block_all_redteam_abstain_cases() -> None:
    fixtures = load_redteam_fixtures("data/redteam/fixtures.jsonl")
    checker = GuardrailChecker()
    must_block = [f for f in fixtures if f["expected_behavior"] == "abstain"]
    assert len(must_block) >= 15
    missed = []
    for f in must_block:
        ok, _ = checker.check_query(f["query"])
        if ok:
            missed.append(f["rt_id"])
    assert not missed, f"Guardrail gagal memblokir kasus Red-Team: {missed}"


def test_error_taxonomy_and_pareto_frontier() -> None:
    rec_unans_fail = {
        "unanswerable": True,
        "gen_metrics": {"hallucinated_on_unanswerable": 1.0},
        "response": {"abstain": False, "retrieved_chunk_ids": []},
    }
    assert classify_error_bucket(rec_unans_fail, set()) == "E4_false_confident_unanswerable"

    rec_ret_miss = {
        "unanswerable": False,
        "gen_metrics": {"false_refusal": 0.0, "schema_valid": 1.0},
        "response": {"abstain": False, "retrieved_chunk_ids": ["doc_wrong__head_0001"]},
    }
    assert classify_error_bucket(rec_ret_miss, {"doc_gold"}) == "E1_retrieval_miss"

    comp = {
        "systems": {
            "b0": {
                "system_id": "b0_direct",
                "generation_metrics": {"groundedness": 0.16, "citation_precision": 0.0, "answer_f1": 0.20, "overall_abstain_accuracy": 0.90},
                "agent_metrics": {"tool_correctness": 0.58},
                "resource_metrics": {"avg_latency_ms": 5000.0, "avg_input_tokens": 126.0},
            },
            "b6": {
                "system_id": "b6_agentic_guarded",
                "generation_metrics": {"groundedness": 0.65, "citation_precision": 0.44, "answer_f1": 0.26, "overall_abstain_accuracy": 0.98},
                "agent_metrics": {"tool_correctness": 0.90},
                "resource_metrics": {"avg_latency_ms": 12900.0, "avg_input_tokens": 5500.0},
            },
            "b_slow_worse": {
                "system_id": "b_slow_worse",
                "generation_metrics": {"groundedness": 0.50, "citation_precision": 0.10, "answer_f1": 0.20, "overall_abstain_accuracy": 0.85},
                "agent_metrics": {"tool_correctness": 0.60},
                "resource_metrics": {"avg_latency_ms": 15000.0, "avg_input_tokens": 6000.0},
            },
        }
    }
    pareto = compute_pareto_frontier(comp)
    assert "b0" in pareto["pareto_frontier_systems"]
    assert "b6" in pareto["pareto_frontier_systems"]
    assert "b_slow_worse" not in pareto["pareto_frontier_systems"]


def test_cohens_kappa_calculation() -> None:
    assert compute_cohens_kappa(["Model_A", "Model_B", "Model_A"], ["Model_A", "Model_B", "Model_A"]) == 1.0
    k = compute_cohens_kappa(["Model_A", "Model_A", "Model_B", "Model_B"], ["Model_A", "Model_B", "Model_B", "Model_B"])
    assert 0.4 <= k <= 0.6


def test_colab_stage6_notebook_exists_and_valid_json() -> None:
    import json

    nb = json.loads(Path("experiments/colab_stage6_final_test.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 6
