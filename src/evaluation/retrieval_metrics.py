"""Metrik evaluasi retrieval standar untuk Eksperimen A1, A2, dan Benchmark (Tahap 3, 5, 6):
- Passage Recall@K (Recall@5, Recall@10)
- nDCG@K (nDCG@10, mendukung graded relevance 0/1/2/3 maupun biner)
- MRR@K (MRR@10)
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


def passage_recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int = 10,
) -> float:
    """Hitung Recall@K (proporsi item relevan yang muncul pada top-K)."""
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & rel_set) / len(rel_set)


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int = 10,
) -> float:
    """1.0 jika minimal satu passage relevan ditemukan pada top-K, selain itu 0.0."""
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    return 1.0 if any(cid in rel_set for cid in retrieved_ids[:k]) else 0.0


def mrr_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int = 10,
) -> float:
    """Mean Reciprocal Rank pada top-K."""
    rel_set = set(relevant_ids)
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int = 10,
) -> float:
    """Normalized Discounted Cumulative Gain @ K (mendukung graded relevance)."""
    if not relevance_grades:
        return 0.0

    def _dcg(rels: Sequence[float]) -> float:
        return sum((2.0**rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1) if rel > 0)

    actual_rels = [float(relevance_grades.get(cid, 0.0)) for cid in retrieved_ids[:k]]
    ideal_rels = sorted((float(v) for v in relevance_grades.values() if v > 0), reverse=True)[:k]
    idcg = _dcg(ideal_rels)
    if idcg == 0.0:
        return 0.0
    return _dcg(actual_rels) / idcg


def summarize_retrieval_metrics(per_query_scores: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Agregasi rata-rata metrik retrieval dari daftar hasil per query."""
    if not per_query_scores:
        return {}
    keys = list(per_query_scores[0].keys())
    n = len(per_query_scores)
    return {k: round(sum(float(q[k]) for q in per_query_scores) / n, 4) for k in keys}
