"""Validasi kontrak output JSON (sitasi, abstain, valid_time, & parsing JSON dari keluaran LLM)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.rag.llm_client import extract_json_object
from src.rag.schemas import Citation, RAGResponse, VerifierResult


def test_rag_response_valid_with_citations() -> None:
    resp = RAGResponse(
        system_id="b3_hybrid_rag",
        query="Berapa tarif PKB pertama di Jawa Timur?",
        answer="Tarif PKB kepemilikan pertama di Jawa Timur sebesar 1,2%.",
        citations=[
            Citation(
                chunk_id="perda8__head_0014",
                doc_id="dprd_jatim_2023_peraturan_daerah_provinsi_jawa_timur_nomor_8_tahun_202",
                title="Perda Provinsi Jawa Timur Nomor 8 Tahun 2023",
                pasal_or_section="Pasal 7",
                validity_status="diubah",
            )
        ],
        valid_time="Berlaku mulai 5 Januari 2025",
        abstain=False,
    )
    assert resp.abstain is False
    assert len(resp.citations) == 1
    assert resp.citations[0].pasal_or_section == "Pasal 7"


def test_rag_response_abstain_autofills_reason() -> None:
    resp = RAGResponse(
        system_id="b4_adaptive_rag",
        query="Berapa tarif PKB DKI Jakarta?",
        answer="Maaf, informasi tersebut berada di luar cakupan PKB Jawa Timur.",
        abstain=True,
    )
    assert resp.abstain is True
    assert resp.abstain_reason is not None and len(resp.abstain_reason) > 5


def test_rag_response_rejects_empty_answer() -> None:
    with pytest.raises(ValidationError):
        RAGResponse(system_id="b1_structured", query="Apa itu PKB?", answer="")


def test_extract_json_object_handles_markdown_fences() -> None:
    raw = 'Berikut jawabannya:\n```json\n{"answer": "Tarif 1,2%", "abstain": false}\n```'
    parsed = extract_json_object(raw)
    assert parsed is not None
    assert parsed["answer"] == "Tarif 1,2%"
    assert parsed["abstain"] is False


def test_verifier_result_bounds() -> None:
    vr = VerifierResult(enabled=True, evidence_sufficiency_score=0.82, is_supported=True)
    assert 0.0 <= vr.evidence_sufficiency_score <= 1.0
    with pytest.raises(ValidationError):
        VerifierResult(enabled=True, evidence_sufficiency_score=1.5)
