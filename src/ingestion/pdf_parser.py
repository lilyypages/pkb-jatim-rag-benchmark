"""Ekstraksi teks PDF & HTML, pembersihan teks, sanitasi PII, dan deteksi struktur BAB/Pasal/Ayat.

Input:
    data/raw/source_register.csv + berkas di data/raw/documents/
Output:
    data/processed/extracted_text/<doc_id>.json
    data/processed/extracted_text/extraction_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    try:
        import fitz  # type: ignore[no-redef]
    except ImportError:
        fitz = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None


LOGGER = logging.getLogger("pkb_jatim.pdf_parser")

OFFICIAL_CONTACTS_WHITELIST = {
    "081130557070",
    "6281130557070",
    "0312957070",
    "cs@bapenda.jatimprov.go.id",
}

PAGE_MARKER_RE = re.compile(r"^\[\[PAGE:(\d+)\]\]$")
BAB_RE = re.compile(r"^(BAB\s+[IVXLCDM]+)\b[\s:.\-]*(.*)$", re.IGNORECASE)
BAGIAN_RE = re.compile(r"^(Bagian\s+(?:Ke[a-z]+|\d+))\b[\s:.\-]*(.*)$", re.IGNORECASE)
PARAGRAF_RE = re.compile(r"^(Paragraf\s+\d+)\b[\s:.\-]*(.*)$", re.IGNORECASE)
PASAL_RE = re.compile(r"^(Pasal\s+\d+[A-Za-z]?)\b[\s:.\-]*(.*)$")
AYAT_RE = re.compile(r"^\((\d+[a-z]?)\)\s+(.*)$")
MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")

NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*[-–—]\s*\d+\s*[-–—]\s*$"),
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^\s*halaman\s+\d+(?:\s+dari\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:www\.)?(?:peraturan\.go\.id|djpp\.kemenkumham\.go\.id|jdih\.kemenkeu\.go\.id|bpk\.go\.id)\s*$", re.IGNORECASE),
    re.compile(r"^\s*salinan\s*$", re.IGNORECASE),
    re.compile(r"^\s*\.{4,}\s*$"),
]


@dataclass
class LegalSection:
    section_id: str
    heading_path: str
    bab: str
    bagian: str
    paragraf: str
    pasal: str
    ayats: list[str]
    heading: str
    page_start: int
    page_end: int
    text: str


def sanitize_accidental_pii(text: str) -> str:
    """Samarkan pola PII warga tidak disengaja (NIK/HP pribadi) tanpa menghapus kontak resmi Bapenda."""
    # Samarkan 16 digit NIK yang didahului label NIK/KTP
    text = re.sub(
        r"(\b(?:NIK|No\.?\s*KTP)\s*[:\-]?\s*)\d{16}\b",
        r"\1[REDACTED_NIK]",
        text,
        flags=re.IGNORECASE,
    )

    def _mask_phone(match: re.Match[str]) -> str:
        prefix, raw = match.group(1), match.group(2)
        digits = re.sub(r"\D", "", raw)
        if digits in OFFICIAL_CONTACTS_WHITELIST:
            return match.group(0)
        return f"{prefix}[REDACTED_PHONE]"

    # Hanya samarkan nomor HP pribadi yang eksplisit didahului label pribadi (bukan hotline resmi)
    text = re.sub(
        r"(\b(?:HP|No\.?\s*HP|Telepon\s+Pribadi)\s*[:\-]\s*)((?:\+62|62|0)8\d{8,12})\b",
        _mask_phone,
        text,
        flags=re.IGNORECASE,
    )
    return text


def clean_legal_text(raw_text: str) -> str:
    """Bersihkan artefak ekstraksi PDF/HTML sambil mempertahankan penanda halaman dan baris struktur."""
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")  # soft hyphen

    # Gabungkan kata yang terpotong tanda hubung di akhir baris (contoh: pemba-\nyaran)
    text = re.sub(r"([A-Za-z]{2,})-\n([a-z]{2,})", r"\1\2", text)

    cleaned_lines: list[str] = []
    blank_run = 0
    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            blank_run += 1
            if blank_run <= 1:
                cleaned_lines.append("")
            continue
        if PAGE_MARKER_RE.match(line):
            cleaned_lines.append(line)
            blank_run = 0
            continue
        if any(pat.match(line) for pat in NOISE_LINE_PATTERNS):
            continue
        cleaned_lines.append(line)
        blank_run = 0

    joined = "\n".join(cleaned_lines).strip()
    return sanitize_accidental_pii(joined)


def extract_pdf_text(pdf_path: Path) -> tuple[str, int, str]:
    """Ekstrak teks PDF per halaman menggunakan PyMuPDF (fallback ke pypdf)."""
    pages_out: list[str] = []
    if fitz is not None:
        try:
            with fitz.open(pdf_path) as doc:
                page_count = len(doc)
                for idx, page in enumerate(doc, start=1):
                    txt = page.get_text("text") or ""
                    pages_out.append(f"[[PAGE:{idx}]]\n{txt}")
                return "\n".join(pages_out), page_count, "pymupdf"
        except Exception as exc:
            LOGGER.warning("PyMuPDF gagal untuk %s (%s); mencoba fallback pypdf.", pdf_path.name, exc)

    if PdfReader is not None:
        reader = PdfReader(str(pdf_path))
        page_count = len(reader.pages)
        for idx, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            pages_out.append(f"[[PAGE:{idx}]]\n{txt}")
        return "\n".join(pages_out), page_count, "pypdf"

    raise RuntimeError("Tidak ada library PDF extractor (pymupdf/pypdf) yang tersedia.")


def _extract_inertia_dprd_html(soup: BeautifulSoup) -> str | None:
    """Ekstrak konten terstruktur dari portal Inertia JDIH DPRD Jawa Timur."""
    sc = soup.find("script", {"type": "application/json"})
    if not sc or not sc.text:
        return None
    try:
        props = json.loads(sc.text).get("props", {})
    except json.JSONDecodeError:
        return None
    topic = props.get("topic")
    if not isinstance(topic, dict):
        return None

    lines: list[str] = ["[[PAGE:1]]"]
    title = (topic.get("title") or "").strip()
    if title:
        lines.append(f"# {title}")
    lines.append("## Metadata Peraturan")
    for field in props.get("pageFields") or []:
        ftitle = (field.get("title") or "").strip()
        fval = (
            field.get("selectedLabel")
            or field.get("formattedValue")
            or field.get("value")
            or ""
        )
        fval_str = re.sub(r"\s+", " ", str(fval)).strip()
        if ftitle and fval_str and fval_str != "-":
            lines.append(f"- {ftitle}: {fval_str}")
    details_html = topic.get("detailsHtml") or ""
    if details_html:
        det_soup = BeautifulSoup(details_html, "html.parser")
        det_txt = det_soup.get_text("\n", strip=True)
        if det_txt:
            lines.append("## Uraian Dokumen")
            lines.append(det_txt)
    return "\n".join(lines)


def _html_node_to_structured_lines(root: BeautifulSoup) -> list[str]:
    """Konversi blok HTML utama menjadi teks bersih sambil mempertahankan heading, list, dan tabel."""
    for tag in root.find_all(["script", "style", "noscript", "iframe", "svg", "nav", "footer", "header", "aside", "form", "button"]):
        tag.decompose()

    lines: list[str] = ["[[PAGE:1]]"]
    seen_lines: set[str] = set()

    for elem in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
        if elem.name == "tr":
            cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in elem.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if not cells:
                continue
            line = " | ".join(cells)
        else:
            # Hindari duplikasi jika tag berada di dalam <tr> atau <li> yang juga dibaca
            if elem.find_parent("tr") is not None:
                continue
            txt = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
            if not txt:
                continue
            if elem.name in ("h1", "h2", "h3", "h4"):
                level = int(elem.name[1])
                line = f"{'#' * level} {txt}"
            elif elem.name == "li":
                line = f"- {txt}"
            else:
                line = txt

        if line not in seen_lines or line.startswith("#"):
            lines.append(line)
            seen_lines.add(line)

    return lines


def extract_html_text(html_path: Path, source_portal: str = "") -> tuple[str, int, str]:
    """Ekstrak teks terstruktur dari berkas HTML dengan adaptasi portal sumber."""
    raw_html = html_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "html.parser")

    if "jdih.dprd.jatimprov.go.id" in source_portal:
        inertia_txt = _extract_inertia_dprd_html(soup)
        if inertia_txt:
            return inertia_txt, 1, "html_inertia_dprd"

    # Pilih kontainer konten utama agar menu/sidebar tidak ikut masuk
    container = None
    for selector in ("article", "main", ".post-content", ".entry-content", ".card-body", ".content", "#content"):
        found = soup.select_one(selector)
        if found and len(found.get_text(" ", strip=True)) >= 120:
            container = found
            break
    target = container or soup.body or soup
    lines = _html_node_to_structured_lines(target)

    # Jika hasil seleksi terlalu pendek, fallback ke seluruh body
    if sum(len(l) for l in lines) < 120 and container is not None and soup.body is not None:
        fresh_soup = BeautifulSoup(raw_html, "html.parser")
        lines = _html_node_to_structured_lines(fresh_soup.body or fresh_soup)

    return "\n".join(lines), 1, "html_bs4"


def parse_legal_sections(clean_text_with_pages: str, doc_id: str, doc_title: str) -> tuple[list[LegalSection], dict[str, int]]:
    """Identifikasi struktur BAB, Bagian, Paragraf, Pasal, Ayat, atau heading dokumen."""
    lines = clean_text_with_pages.split("\n")
    sections: list[LegalSection] = []

    current_page = 1
    current_bab = ""
    current_bagian = ""
    current_paragraf = ""
    current_pasal = ""
    current_heading = doc_title

    buf_lines: list[str] = []
    buf_ayats: list[str] = []
    buf_page_start = 1
    buf_page_end = 1

    counts = {"bab": 0, "bagian": 0, "paragraf": 0, "pasal": 0, "ayat": 0, "md_heading": 0}

    def _build_heading_path() -> str:
        parts = [p for p in (current_bab, current_bagian, current_paragraf, current_pasal) if p]
        if parts:
            return " > ".join(parts)
        return current_heading or doc_title

    def _flush() -> None:
        nonlocal buf_lines, buf_ayats, buf_page_start, buf_page_end
        body = "\n".join(buf_lines).strip()
        if body:
            sec_idx = len(sections) + 1
            sections.append(
                LegalSection(
                    section_id=f"{doc_id}__sec_{sec_idx:04d}",
                    heading_path=_build_heading_path(),
                    bab=current_bab,
                    bagian=current_bagian,
                    paragraf=current_paragraf,
                    pasal=current_pasal,
                    ayats=list(dict.fromkeys(buf_ayats)),
                    heading=current_heading,
                    page_start=buf_page_start,
                    page_end=buf_page_end,
                    text=body,
                )
            )
        buf_lines = []
        buf_ayats = []
        buf_page_start = current_page
        buf_page_end = current_page

    i = 0
    while i < len(lines):
        line = lines[i]
        pm = PAGE_MARKER_RE.match(line)
        if pm:
            current_page = int(pm.group(1))
            if not buf_lines:
                buf_page_start = current_page
            buf_page_end = current_page
            i += 1
            continue

        # Cek BAB
        m_bab = BAB_RE.match(line)
        if m_bab and len(line) <= 140:
            _flush()
            bab_head = m_bab.group(1).upper()
            bab_rest = m_bab.group(2).strip()
            # Sering kali judul BAB berada di baris tepat setelah "BAB II"
            if not bab_rest and i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and not PAGE_MARKER_RE.match(nxt) and not PASAL_RE.match(nxt) and not BAGIAN_RE.match(nxt) and len(nxt) <= 120:
                    bab_rest = nxt
                    i += 1
            current_bab = f"{bab_head} {bab_rest}".strip()
            current_bagian = ""
            current_paragraf = ""
            current_pasal = ""
            current_heading = current_bab
            counts["bab"] += 1
            buf_page_start = current_page
            buf_page_end = current_page
            buf_lines.append(current_bab)
            i += 1
            continue

        # Cek Bagian
        m_bag = BAGIAN_RE.match(line)
        if m_bag and len(line) <= 140:
            _flush()
            bag_head = m_bag.group(1).strip()
            bag_rest = m_bag.group(2).strip()
            if not bag_rest and i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and not PAGE_MARKER_RE.match(nxt) and not PASAL_RE.match(nxt) and not PARAGRAF_RE.match(nxt) and len(nxt) <= 120:
                    bag_rest = nxt
                    i += 1
            current_bagian = f"{bag_head} {bag_rest}".strip()
            current_paragraf = ""
            current_pasal = ""
            current_heading = current_bagian
            counts["bagian"] += 1
            buf_page_start = current_page
            buf_page_end = current_page
            buf_lines.append(current_bagian)
            i += 1
            continue

        # Cek Paragraf
        m_par = PARAGRAF_RE.match(line)
        if m_par and len(line) <= 120:
            _flush()
            current_paragraf = line.strip()
            current_pasal = ""
            current_heading = current_paragraf
            counts["paragraf"] += 1
            buf_page_start = current_page
            buf_page_end = current_page
            buf_lines.append(current_paragraf)
            i += 1
            continue

        # Cek Pasal (batas unit utama dokumen hukum)
        m_pasal = PASAL_RE.match(line)
        if m_pasal and len(line) <= 100 and not line.lower().endswith(("sebagaimana dimaksud", "huruf a", "huruf b")):
            _flush()
            current_pasal = m_pasal.group(1).strip()
            current_heading = current_pasal
            counts["pasal"] += 1
            buf_page_start = current_page
            buf_page_end = current_page
            buf_lines.append(line)
            i += 1
            continue

        # Cek Markdown heading (untuk panduan/berita HTML Bapenda)
        m_md = MD_HEADING_RE.match(line)
        if m_md and not current_pasal:
            _flush()
            current_heading = m_md.group(2).strip()
            counts["md_heading"] += 1
            buf_page_start = current_page
            buf_page_end = current_page
            buf_lines.append(current_heading)
            i += 1
            continue

        # Cek Ayat di dalam Pasal
        m_ayat = AYAT_RE.match(line)
        if m_ayat:
            buf_ayats.append(f"({m_ayat.group(1)})")
            counts["ayat"] += 1

        if not buf_lines and line:
            buf_page_start = current_page
        if line or buf_lines:
            buf_lines.append(line)
            buf_page_end = current_page
        i += 1

    _flush()
    return sections, counts


def strip_page_markers(text: str) -> str:
    return "\n".join(ln for ln in text.split("\n") if not PAGE_MARKER_RE.match(ln)).strip()


def process_corpus(
    raw_dir: Path | str = "data/raw",
    out_dir: Path | str = "data/processed/extracted_text",
) -> dict:
    """Jalankan ekstraksi & deteksi struktur pada seluruh korpus di source_register.csv."""
    raw_path = Path(raw_dir)
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    reg_path = raw_path / "source_register.csv"

    rows = list(csv.DictReader(reg_path.open("r", encoding="utf-8", newline="")))
    LOGGER.info("Memproses %d dokumen dari %s ...", len(rows), reg_path)

    total_chars = 0
    total_words = 0
    total_pages = 0
    total_sections = 0
    total_babs = 0
    total_pasals = 0
    total_ayats = 0
    scanned_docs: list[str] = []
    failed_docs: list[dict[str, str]] = []
    extractor_counts: Counter[str] = Counter()
    legal_structured_docs = 0

    for idx, row in enumerate(rows, start=1):
        doc_id = row["doc_id"]
        file_path = raw_path / row["file_path"]
        ext = file_path.suffix.lower()

        if not file_path.is_file():
            failed_docs.append({"doc_id": doc_id, "error": f"File not found: {file_path}"})
            continue

        try:
            if ext == ".pdf":
                raw_text, page_count, extractor = extract_pdf_text(file_path)
            else:
                raw_text, page_count, extractor = extract_html_text(file_path, row.get("source_portal", ""))

            cleaned_with_pages = clean_legal_text(raw_text)
            clean_text = strip_page_markers(cleaned_with_pages)
            sections, struct_counts = parse_legal_sections(cleaned_with_pages, doc_id, row["title"])

            char_count = len(clean_text)
            word_count = len(clean_text.split())
            avg_chars_per_page = char_count / max(page_count, 1)
            is_scanned_suspect = ext == ".pdf" and char_count < 250 and avg_chars_per_page < 100
            has_legal_structure = (struct_counts["bab"] + struct_counts["pasal"]) > 0

            if is_scanned_suspect:
                scanned_docs.append(doc_id)
            if has_legal_structure:
                legal_structured_docs += 1

            extractor_counts[extractor] += 1
            total_chars += char_count
            total_words += word_count
            total_pages += page_count
            total_sections += len(sections)
            total_babs += struct_counts["bab"]
            total_pasals += struct_counts["pasal"]
            total_ayats += struct_counts["ayat"]

            payload = {
                "doc_id": doc_id,
                "title": row["title"],
                "doc_type": row["doc_type"],
                "year": row["year"],
                "source_url": row["source_url"],
                "fetched_at": row["fetched_at"],
                "license": row["license"],
                "validity_status": row["validity_status"],
                "sha256": row["sha256"],
                "source_portal": row.get("source_portal", ""),
                "jurisdiction": row.get("jurisdiction", ""),
                "topic": row.get("topic", ""),
                "file_path": row["file_path"],
                "status_notes": row.get("status_notes", ""),
                "extraction": {
                    "extractor": extractor,
                    "page_count": page_count,
                    "char_count": char_count,
                    "word_count": word_count,
                    "is_scanned_suspect": is_scanned_suspect,
                    "has_legal_structure": has_legal_structure,
                    "structure_counts": struct_counts,
                    "section_count": len(sections),
                },
                "clean_text": clean_text,
                "sections": [asdict(s) for s in sections],
            }
            (output_path / f"{doc_id}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if idx % 50 == 0 or idx == len(rows):
                LOGGER.info("Processed %d/%d documents (total words=%d, pasals=%d)", idx, len(rows), total_words, total_pasals)
        except Exception as exc:
            LOGGER.error("Gagal memproses %s: %s", doc_id, exc)
            failed_docs.append({"doc_id": doc_id, "error": str(exc)})

    summary = {
        "total_registered_docs": len(rows),
        "processed_docs": len(rows) - len(failed_docs),
        "failed_docs": failed_docs,
        "scanned_pdf_suspects_count": len(scanned_docs),
        "scanned_pdf_suspects": scanned_docs,
        "legal_structured_docs": legal_structured_docs,
        "extractor_counts": dict(extractor_counts),
        "total_pages": total_pages,
        "total_chars": total_chars,
        "total_words": total_words,
        "total_sections": total_sections,
        "total_babs_detected": total_babs,
        "total_pasals_detected": total_pasals,
        "total_ayats_detected": total_ayats,
    }
    (output_path / "extraction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    LOGGER.info("Extraction summary written to %s", output_path / "extraction_summary.json")
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tahap 2 — Ekstraksi & Preprocessing Dokumen PKB Jatim")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed/extracted_text")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    summary = process_corpus(args.raw_dir, args.out_dir)
    print(json.dumps({k: v for k, v in summary.items() if k != "scanned_pdf_suspects"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
