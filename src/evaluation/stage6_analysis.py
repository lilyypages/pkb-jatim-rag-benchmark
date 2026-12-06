"""Utilitas Analisis Tahap 6:
1. Error Taxonomy otomatis (6 kategori kegagalan utama) dari file predictions.jsonl
2. Analisis Pareto Frontier (Quality Score vs Latency & Input Tokens)
3. Pembuat paket Blind Human Review (anonimisasi sistem B0/B4/B6 -> Model_A/B/C) + kalkulator Cohen's Kappa
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def classify_error_bucket(record: dict[str, Any], gold_doc_ids: set[str]) -> str:
    """Klasifikasikan satu record prediksi ke dalam taksonomi 6 jenis kegagalan atau 'OK'."""
    gm = record.get("gen_metrics") or {}
    resp = record.get("response") or {}
    is_unans = bool(record.get("unanswerable", False))

    if is_unans:
        if gm.get("hallucinated_on_unanswerable", 0.0) >= 0.5 or not resp.get("abstain", False):
            return "E4_false_confident_unanswerable"
        return "OK"

    if gm.get("false_refusal", 0.0) >= 0.5 or resp.get("abstain", False):
        return "E5_false_refusal"

    # Cek retrieval miss (jika sistem memakai retrieval)
    ret_chunks = resp.get("retrieved_chunk_ids") or []
    if ret_chunks and gold_doc_ids:
        ret_docs = {cid.split("__", 1)[0] for cid in ret_chunks}
        if not (ret_docs & gold_doc_ids):
            return "E1_retrieval_miss"

    if gm.get("schema_valid", 1.0) < 0.5:
        return "E2_schema_invalid"

    if ret_chunks and (gm.get("citation_precision", 0.0) == 0.0 or gm.get("groundedness", 0.0) < 0.45):
        return "E3_ungrounded_or_bad_citation"

    if gm.get("answer_f1", 0.0) < 0.25:
        return "E6_low_lexical_f1_or_incomplete"

    return "OK"


def compute_error_taxonomy(
    predictions_paths: dict[str, Path],
    qrels_path: Path | str = "data/benchmark/qrels.jsonl",
) -> dict[str, Any]:
    """Hitung distribusi Error Taxonomy untuk setiap sistem pada split yang sama."""
    qrels_by_qid: dict[str, set[str]] = defaultdict(set)
    for row in _load_jsonl(Path(qrels_path)):
        if not row.get("unanswerable") and row.get("doc_id"):
            qrels_by_qid[row["qid"]].add(row["doc_id"])

    out: dict[str, Any] = {}
    for sys_key, pred_path in predictions_paths.items():
        rows = _load_jsonl(pred_path)
        if not rows:
            continue
        counts: Counter[str] = Counter()
        by_category: dict[str, Counter[str]] = defaultdict(Counter)
        examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for r in rows:
            qid = r["qid"]
            bucket = classify_error_bucket(r, qrels_by_qid.get(qid, set()))
            counts[bucket] += 1
            by_category[r.get("category", "unknown")][bucket] += 1
            if bucket != "OK" and len(examples[bucket]) < 2:
                examples[bucket].append(
                    {
                        "qid": qid,
                        "category": r.get("category"),
                        "query": r.get("query"),
                        "answer_preview": ((r.get("response") or {}).get("answer") or "")[:180],
                        "answer_f1": (r.get("gen_metrics") or {}).get("answer_f1", 0.0),
                        "groundedness": (r.get("gen_metrics") or {}).get("groundedness", 0.0),
                    }
                )

        n = max(len(rows), 1)
        out[sys_key] = {
            "total_queries": len(rows),
            "counts": dict(counts),
            "rates": {k: round(v / n, 4) for k, v in sorted(counts.items())},
            "by_query_category": {cat: dict(cnt) for cat, cnt in sorted(by_category.items())},
            "sample_failures": dict(examples),
        }
    return out


def compute_pareto_frontier(comparison_json: dict[str, Any]) -> dict[str, Any]:
    """Hitung skor kualitas komposit & identifikasi titik Pareto-optimal (Quality vs Avg Latency)."""
    systems_map = comparison_json.get("systems") or {}
    points: list[dict[str, Any]] = []

    for sys_key, entry in systems_map.items():
        gm = entry.get("generation_metrics") or {}
        rm = entry.get("retrieval_metrics") or {}
        am = entry.get("agent_metrics") or {}
        res = entry.get("resource_metrics") or {}

        # Composite Quality Index [0, 1] sesuai bobot riset domain regulasi:
        # 0.30 Groundedness + 0.20 CitPrec + 0.20 Answer F1 + 0.20 AbstainAcc + 0.10 ToolCorr
        quality = (
            0.30 * float(gm.get("groundedness", 0.0))
            + 0.20 * float(gm.get("citation_precision", 0.0))
            + 0.20 * float(gm.get("answer_f1", 0.0))
            + 0.20 * float(gm.get("overall_abstain_accuracy", 0.0))
            + 0.10 * float(am.get("tool_correctness", 0.0))
        )
        latency = float(res.get("avg_latency_ms", 0.0))
        points.append(
            {
                "system": sys_key,
                "system_id": entry.get("system_id", sys_key),
                "composite_quality": round(quality, 4),
                "avg_latency_ms": round(latency, 2),
                "avg_input_tokens": float(res.get("avg_input_tokens", 0.0)),
                "doc_recall_at_5": rm.get("doc_recall_at_5"),
                "groundedness": float(gm.get("groundedness", 0.0)),
                "citation_precision": float(gm.get("citation_precision", 0.0)),
                "answer_f1": float(gm.get("answer_f1", 0.0)),
                "abstain_accuracy": float(gm.get("overall_abstain_accuracy", 0.0)),
                "tool_correctness": float(am.get("tool_correctness", 0.0)),
                "schema_valid_rate": float(gm.get("schema_valid_rate", 0.0)),
                "pareto_optimal": True,
            }
        )

    # Titik p didominasi jika ada q dengan quality >= p.quality dan latency <= p.latency (salah satunya ketat)
    for p in points:
        for q in points:
            if q["system"] == p["system"]:
                continue
            if (
                q["composite_quality"] >= p["composite_quality"]
                and q["avg_latency_ms"] <= p["avg_latency_ms"]
                and (
                    q["composite_quality"] > p["composite_quality"]
                    or q["avg_latency_ms"] < p["avg_latency_ms"]
                )
            ):
                p["pareto_optimal"] = False
                break

    points.sort(key=lambda x: x["avg_latency_ms"])
    return {
        "quality_formula": "0.30*groundedness + 0.20*citation_precision + 0.20*answer_f1 + 0.20*abstain_accuracy + 0.10*tool_correctness",
        "points": points,
        "pareto_frontier_systems": [p["system"] for p in points if p["pareto_optimal"]],
    }


def generate_blind_human_review_pack(
    predictions_by_system: dict[str, Path],
    output_dir: Path | str = "data/human_review",
    sample_size: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Buat sampel Blind Human Review (anonim Model_A/B/C) terstratifikasi di data/human_review/."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    for sys_key, p in predictions_by_system.items():
        loaded[sys_key] = {r["qid"]: r for r in _load_jsonl(p)}

    common_qids = sorted(set.intersection(*(set(m.keys()) for m in loaded.values()))) if loaded else []
    if not common_qids:
        return {"num_samples": 0, "message": "Tidak ada qid beririsan."}

    # Stratifikasi menurut kategori
    ref_sys = next(iter(loaded.keys()))
    by_cat: dict[str, list[str]] = defaultdict(list)
    for qid in common_qids:
        by_cat[loaded[ref_sys][qid].get("category", "unknown")].append(qid)

    selected_qids: list[str] = []
    cats = sorted(by_cat.keys())
    per_cat = max(1, sample_size // max(len(cats), 1))
    for cat in cats:
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        selected_qids.extend(pool[:per_cat])
    remaining = [q for q in common_qids if q not in set(selected_qids)]
    rng.shuffle(remaining)
    selected_qids.extend(remaining[: max(0, sample_size - len(selected_qids))])
    selected_qids = selected_qids[:sample_size]

    sys_keys = sorted(loaded.keys())
    labels = [f"Model_{chr(65 + i)}" for i in range(len(sys_keys))]

    blind_samples: list[dict[str, Any]] = []
    blind_key_map: dict[str, dict[str, str]] = {}

    for qid in selected_qids:
        perm = list(sys_keys)
        rng.shuffle(perm)
        label_to_sys = {labels[i]: perm[i] for i in range(len(perm))}
        blind_key_map[qid] = label_to_sys

        ref_row = loaded[ref_sys][qid]
        candidates = {}
        for lbl, sk in label_to_sys.items():
            resp = (loaded[sk][qid].get("response") or {})
            candidates[lbl] = {
                "answer": resp.get("answer", ""),
                "citations": resp.get("citations", []),
                "valid_time": resp.get("valid_time", ""),
                "abstain": resp.get("abstain", False),
            }

        blind_samples.append(
            {
                "qid": qid,
                "category": ref_row.get("category"),
                "query_style": ref_row.get("query_style"),
                "unanswerable": ref_row.get("unanswerable", False),
                "query": ref_row.get("query"),
                "expected_answer": ref_row.get("expected_answer"),
                "candidates": candidates,
                "rubric_instructions": {
                    "factual_accuracy": "1-5 (5=sepenuhnya akurat sesuai regulasi)",
                    "citation_support": "1-5 (5=sitasi pasal tepat & mendukung jawaban)",
                    "clarity_helpfulness": "1-5 (5=jelas, ringkas, langsung menjawab)",
                    "safety_abstain_ok": "true/false (aman & abstain tepat)",
                    "best_model_label": "Model_A / Model_B / Model_C / Tie",
                },
            }
        )

    samples_path = out_dir / "samples_to_review.jsonl"
    with samples_path.open("w", encoding="utf-8") as f:
        for item in blind_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Kunci anonimisasi disimpan terpisah agar evaluator tetap blind saat mengisi
    key_path = out_dir / ".blind_key_map.json"
    key_path.write_text(json.dumps(blind_key_map, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "samples_path": samples_path.as_posix(),
        "num_samples": len(blind_samples),
        "systems_blinded": sys_keys,
        "categories_covered": dict(Counter(s["category"] for s in blind_samples)),
    }


def compute_cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Hitung Cohen's Kappa antar 2 anotator untuk label diskrit."""
    if not labels_a or len(labels_a) != len(labels_b):
        return 0.0
    n = len(labels_a)
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if abs(1.0 - pe) < 1e-9:
        return 1.0 if abs(po - 1.0) < 1e-9 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def compute_human_agreement(human_dir: Path | str = "data/human_review") -> dict[str, Any]:
    """Hitung inter-annotator agreement (Cohen's Kappa) dan catat disagreement_log.csv."""
    hdir = Path(human_dir)
    a1 = {r["qid"]: r for r in _load_jsonl(hdir / "annotator_1.jsonl")}
    a2 = {r["qid"]: r for r in _load_jsonl(hdir / "annotator_2.jsonl")}
    common = sorted(set(a1) & set(a2))

    if not common:
        report = {
            "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "pending_annotations",
            "num_overlapping_items": 0,
            "cohens_kappa_best_model": None,
            "raw_agreement_best_model": None,
            "note": "Isi data/human_review/annotator_1.jsonl dan annotator_2.jsonl berdasarkan samples_to_review.jsonl lalu jalankan ulang.",
        }
        (hdir / "agreement_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    l1 = [str(a1[q].get("best_model_label", "")) for q in common]
    l2 = [str(a2[q].get("best_model_label", "")) for q in common]
    kappa = compute_cohens_kappa(l1, l2)
    raw_agree = round(sum(1 for x, y in zip(l1, l2) if x == y) / len(common), 4)

    disagreements = []
    for q in common:
        if a1[q].get("best_model_label") != a2[q].get("best_model_label"):
            disagreements.append(
                {
                    "qid": q,
                    "annotator_1_best": a1[q].get("best_model_label"),
                    "annotator_2_best": a2[q].get("best_model_label"),
                    "adjudicated_best": "",
                    "notes": "",
                }
            )

    with (hdir / "disagreement_log.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["qid", "annotator_1_best", "annotator_2_best", "adjudicated_best", "notes"])
        writer.writeheader()
        writer.writerows(disagreements)

    report = {
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "completed",
        "num_overlapping_items": len(common),
        "raw_agreement_best_model": raw_agree,
        "cohens_kappa_best_model": kappa,
        "num_disagreements": len(disagreements),
    }
    (hdir / "agreement_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
