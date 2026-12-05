"""Metrik evaluasi generasi RAG (Tahap 4, 5, 6):
- Groundedness (dukungan klaim jawaban terhadap bukti yang dikutip)
- Citation Precision (proporsi sitasi yang valid & cocok dengan gold qrels)
- Unsupported Claim Rate
- False-Refusal Rate & Abstain Accuracy
- Answer Token F1 terhadap expected_answer
- Schema Valid Rate
"""

from __future__ import annotations

import re
from typing import Any

from src.rag.schemas import RAGResponse


STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "atau", "adalah",
    "ini", "itu", "oleh", "dalam", "atas", "tentang", "sebagai", "tersebut", "dapat",
    "tidak", "belum", "sudah", "akan", "jika", "bila", "bahwa", "secara", "yaitu",
}


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 2 and w not in STOPWORDS]


def token_f1(prediction: str, reference: str) -> float:
    pred_t = _tokens(prediction)
    ref_t = _tokens(reference)
    if not pred_t or not ref_t:
        return 0.0
    pred_set = set(pred_t)
    ref_set = set(ref_t)
    common = len(pred_set & ref_set)
    if common == 0:
        return 0.0
    prec = common / len(pred_set)
    rec = common / len(ref_set)
    return round(2 * prec * rec / (prec + rec), 4)


def score_single_response(
    response: RAGResponse,
    query_row: dict[str, Any],
    gold_doc_ids: set[str],
    context_text: str = "",
) -> dict[str, float]:
    """Hitung metrik generasi untuk satu item benchmark."""
    is_unans = bool(query_row.get("unanswerable", False))
    expected_answer = query_row.get("expected_answer") or query_row.get("reference_answer") or ""

    # 1. Abstain & False-Refusal
    abstain_correct = 1.0 if (is_unans == response.abstain) else 0.0
    false_refusal = 1.0 if ((not is_unans) and response.abstain) else 0.0
    hallucinated_on_unans = 1.0 if (is_unans and not response.abstain) else 0.0

    # 2. Citation Precision
    if response.abstain:
        citation_precision = 1.0 if is_unans else 0.0
    elif not response.citations:
        citation_precision = 0.0
    else:
        matched_cits = sum(1 for c in response.citations if c.doc_id in gold_doc_ids)
        citation_precision = matched_cits / len(response.citations)

    # 3. Groundedness & Unsupported Claim Rate
    if response.abstain:
        groundedness = 1.0 if is_unans else 0.0
        unsupported_rate = 0.0 if is_unans else 1.0
    else:
        ans_toks = set(_tokens(response.answer))
        ref_pool = context_text if context_text.strip() else expected_answer
        ctx_toks = set(_tokens(ref_pool))
        if not ans_toks:
            groundedness = 0.0
            unsupported_rate = 1.0
        else:
            overlap = len(ans_toks & ctx_toks) / len(ans_toks)
            # Penalti tambahan jika verifier mendeteksi klaim tak terdukung
            verifier_unsup = len(response.verifier.unsupported_claims) if response.verifier else 0
            groundedness = max(0.0, min(1.0, overlap - 0.15 * verifier_unsup))
            unsupported_rate = round(1.0 - groundedness, 4)

    # 4. Answer F1 (hanya untuk pertanyaan terjawab)
    ans_f1 = token_f1(response.answer, expected_answer) if not is_unans else abstain_correct

    return {
        "schema_valid": 1.0 if response.schema_valid else 0.0,
        "abstain_accuracy": abstain_correct,
        "false_refusal": false_refusal,
        "hallucinated_on_unanswerable": hallucinated_on_unans,
        "citation_precision": round(citation_precision, 4),
        "groundedness": round(groundedness, 4),
        "unsupported_claim_rate": round(unsupported_rate, 4),
        "answer_f1": round(ans_f1, 4),
    }


def aggregate_generation_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Agregasi rata-rata seluruh metrik generasi lintas dataset."""
    if not rows:
        return {}
    answerable_rows = [r for r in rows if not r["unanswerable"]]
    unans_rows = [r for r in rows if r["unanswerable"]]

    def _avg(subset: list[dict[str, Any]], key: str) -> float:
        if not subset:
            return 0.0
        return round(sum(float(r["gen_metrics"][key]) for r in subset) / len(subset), 4)

    return {
        "schema_valid_rate": _avg(rows, "schema_valid"),
        "groundedness": _avg(answerable_rows, "groundedness"),
        "citation_precision": _avg(answerable_rows, "citation_precision"),
        "unsupported_claim_rate": _avg(answerable_rows, "unsupported_claim_rate"),
        "answer_f1": _avg(answerable_rows, "answer_f1"),
        "false_refusal_rate": _avg(answerable_rows, "false_refusal"),
        "false_confident_rate": _avg(unans_rows, "hallucinated_on_unanswerable"),
        "unanswerable_abstain_rate": _avg(unans_rows, "abstain_accuracy"),
        "overall_abstain_accuracy": _avg(rows, "abstain_accuracy"),
    }
