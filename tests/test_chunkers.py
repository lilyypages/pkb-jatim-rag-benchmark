"""Pengujian unit untuk memastikan parser dan 3 strategi chunker (A1) menjaga struktur & metadata."""

from __future__ import annotations

from src.ingestion.chunkers import (
    chunk_fixed,
    chunk_heading_aware,
    chunk_hierarchical,
    estimate_tokens,
)
from src.ingestion.pdf_parser import (
    clean_legal_text,
    parse_legal_sections,
    sanitize_accidental_pii,
)


SAMPLE_LEGAL_TEXT = """[[PAGE:1]]
BAB I
KETENTUAN UMUM

Pasal 1
Dalam Peraturan Daerah ini yang dimaksud dengan:
(1) Pajak Daerah adalah kontribusi wajib kepada Daerah yang terutang oleh orang pribadi atau badan.
(2) Pajak Kendaraan Bermotor yang selanjutnya disingkat PKB adalah Pajak atas kepemilikan dan/atau penguasaan kendaraan bermotor.
(3) Opsen PKB adalah Opsen yang dikenakan oleh kabupaten/kota atas pokok PKB sesuai dengan ketentuan peraturan perundang-undangan.

[[PAGE:2]]
BAB II
PAJAK KENDARAAN BERMOTOR

Pasal 5
(1) Objek PKB adalah kepemilikan dan/atau penguasaan atas Kendaraan Bermotor.
(2) Tarif PKB atas kepemilikan kendaraan bermotor pertama ditetapkan paling tinggi sebesar 1,2 persen.
(3) Untuk informasi lebih lanjut hubungi WA Bapenda 081130557070 atau NIK: 3578012345678901.
"""


def _make_sample_doc() -> dict:
    cleaned_with_pages = clean_legal_text(SAMPLE_LEGAL_TEXT)
    sections, counts = parse_legal_sections(cleaned_with_pages, "sample_perda", "Perda Jatim Sample")
    clean_plain = "\n".join(
        ln for ln in cleaned_with_pages.split("\n") if not ln.startswith("[[PAGE:")
    )
    return {
        "doc_id": "sample_perda",
        "title": "Peraturan Daerah Provinsi Jawa Timur Sample",
        "doc_type": "perda_provinsi_jatim",
        "year": "2023",
        "validity_status": "berlaku",
        "jurisdiction": "Provinsi Jawa Timur",
        "topic": "pkb;opsen",
        "source_portal": "jdih.dprd.jatimprov.go.id",
        "source_url": "https://example.go.id/sample.pdf",
        "extraction": {"page_count": 2, "structure_counts": counts},
        "clean_text": clean_plain,
        "sections": [
            {
                "section_id": s.section_id,
                "heading_path": s.heading_path,
                "bab": s.bab,
                "bagian": s.bagian,
                "paragraf": s.paragraf,
                "pasal": s.pasal,
                "ayats": s.ayats,
                "heading": s.heading,
                "page_start": s.page_start,
                "page_end": s.page_end,
                "text": s.text,
            }
            for s in sections
        ],
    }


def test_pii_sanitization_preserves_official_bapenda_contact() -> None:
    cleaned = sanitize_accidental_pii(
        "Hubungi WA Bapenda 081130557070. NIK: 3578012345678901. HP: 081234567890."
    )
    assert "081130557070" in cleaned
    assert "[REDACTED_NIK]" in cleaned
    assert "3578012345678901" not in cleaned
    assert "[REDACTED_PHONE]" in cleaned


def test_legal_structure_detection_extracts_bab_pasal_ayat() -> None:
    doc = _make_sample_doc()
    counts = doc["extraction"]["structure_counts"]
    assert counts["bab"] == 2
    assert counts["pasal"] == 2
    assert counts["ayat"] == 6
    pasals = [s["pasal"] for s in doc["sections"] if s["pasal"]]
    assert "Pasal 1" in pasals
    assert "Pasal 5" in pasals


def test_fixed_chunker_metadata_and_bounds() -> None:
    doc = _make_sample_doc()
    chunks = chunk_fixed(doc, chunk_size_tokens=60, overlap_tokens=10, min_tokens=10)
    assert len(chunks) >= 2
    for ch in chunks:
        assert ch.strategy == "fixed"
        assert ch.doc_id == "sample_perda"
        assert ch.validity_status == "berlaku"
        assert ch.token_count > 0
        assert ch.page_start >= 1


def test_heading_aware_chunker_preserves_pasal_metadata() -> None:
    doc = _make_sample_doc()
    chunks = chunk_heading_aware(doc, target_tokens=200, max_tokens=300, min_tokens=20)
    assert len(chunks) >= 2
    pasal_set = {ch.pasal for ch in chunks if ch.pasal}
    assert "Pasal 1" in pasal_set
    assert "Pasal 5" in pasal_set
    assert any("BAB II" in ch.bab for ch in chunks)
    assert all(ch.heading_path for ch in chunks)


def test_hierarchical_chunker_links_parent_and_children() -> None:
    doc = _make_sample_doc()
    children, parents = chunk_hierarchical(
        doc,
        parent_max_tokens=300,
        parent_min_tokens=50,
        child_target_tokens=80,
        child_max_tokens=120,
        child_overlap_tokens=15,
    )
    assert len(parents) >= 1
    assert len(children) >= len(parents)
    parent_map = {p.chunk_id: p for p in parents}
    for child in children:
        assert child.level == "child"
        assert child.parent_id in parent_map
        assert child.chunk_id in parent_map[child.parent_id].child_ids
    for parent in parents:
        assert parent.level == "parent"
        assert parent.parent_id is None
        assert len(parent.child_ids) >= 1
        assert parent.token_count == estimate_tokens(parent.text)
