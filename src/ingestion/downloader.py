"""Multi-source polite corpus collector untuk Tahap 1 (Corpus Collection) RAG PKB Jawa Timur.

Sumber resmi terbuka (tanpa bypass anti-bot/CAPTCHA):
1. JDIH DPRD Provinsi Jawa Timur (https://jdih.dprd.jatimprov.go.id)
2. Bapenda Provinsi Jawa Timur (https://bapenda.jatimprov.go.id)
3. Database Peraturan Ditjen PP Kemenkumham RI (https://peraturan.go.id)
4. JDIH Kementerian Keuangan RI (https://jdih.kemenkeu.go.id)

Setiap dokumen disimpan terstruktur pada:
    data/raw/documents/<doc_type>/<year>/<doc_id>.<ext>
dan dicatat ke:
    data/raw/source_register.csv
    data/raw/corpus_manifest.sha256
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from src.observability.hashing import sha256_bytes, write_sha256_manifest


LOGGER = logging.getLogger("pkb_jatim.downloader")

USER_AGENT = (
    "RAG-PKB-Jatim-ResearchBot/0.1 "
    "(Academic NLP Research; polite rate-limited official corpus collector)"
)

LICENSE_GOV_PUBLIC = "Public Domain / Informasi Publik Pemerintah RI (UU KIP & Pasal 43 UU Hak Cipta)"

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB safety cap per PDF

JATIM_PEMRAKARSA_NAMES = {
    "provinsi jawa timur",
    "kabupaten bangkalan",
    "kabupaten banyuwangi",
    "kabupaten blitar",
    "kabupaten bojonegoro",
    "kabupaten bondowoso",
    "kabupaten gresik",
    "kabupaten jember",
    "kabupaten jombang",
    "kabupaten kediri",
    "kabupaten lamongan",
    "kabupaten lumajang",
    "kabupaten madiun",
    "kabupaten magetan",
    "kabupaten malang",
    "kabupaten mojokerto",
    "kabupaten nganjuk",
    "kabupaten ngawi",
    "kabupaten pacitan",
    "kabupaten pamekasan",
    "kabupaten pasuruan",
    "kabupaten ponorogo",
    "kabupaten probolinggo",
    "kabupaten sampang",
    "kabupaten sidoarjo",
    "kabupaten situbondo",
    "kabupaten sumenep",
    "kabupaten trenggalek",
    "kabupaten tuban",
    "kabupaten tulungagung",
    "kota batu",
    "kota blitar",
    "kota kediri",
    "kota madiun",
    "kota malang",
    "kota mojokerto",
    "kota pasuruan",
    "kota ponorogo",
    "kota probolinggo",
    "kota surabaya",
}

CSV_FIELDS = [
    "doc_id",
    "title",
    "doc_type",
    "year",
    "source_url",
    "fetched_at",
    "license",
    "validity_status",
    "sha256",
    "source_portal",
    "jurisdiction",
    "topic",
    "file_path",
    "content_type",
    "status_notes",
]


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    doc_type: str
    year: str
    source_url: str
    fetched_at: str
    license: str
    validity_status: str
    sha256: str
    source_portal: str
    jurisdiction: str
    topic: str
    file_path: str
    content_type: str
    status_notes: str = ""


def slugify(text: str, max_len: int = 72) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return cleaned[:max_len].strip("_") or "doc"


def extract_year(text: str, default: str = "unknown") -> str:
    # Cari pola "Tahun YYYY" terlebih dahulu agar lebih akurat
    m = re.search(r"(?:tahun|th\.?)\s*(19\d{2}|20\d{2})", text, flags=re.I)
    if m:
        return m.group(1)
    years = re.findall(r"\b(19[89]\d|20[0-2]\d)\b", text)
    if years:
        return years[-1]
    return default


def normalize_status(raw_status: str, title: str = "", doc_type: str = "") -> tuple[str, str]:
    """Normalisasi status keberlakuan dokumen + catatan lintas-regulasi yang terverifikasi."""
    low = (raw_status or "").strip().lower()
    title_low = (title or "").lower()

    # Cross-checked statutory overrides (fakta legislasi PKB/HKPD)
    if "nomor 28 tahun 2009" in title_low or "no.28 tahun 2009" in title_low or "uu 28 tahun 2009" in title_low:
        return "dicabut", "Dicabut oleh UU No. 1 Tahun 2022 tentang HKPD"
    if (
        ("nomor 9 tahun 2010" in title_low or "no. 9 tahun 2010" in title_low)
        and "jawa timur" in title_low
        and "pajak daerah" in title_low
    ):
        return "dicabut", "Dicabut oleh Perda Provinsi Jawa Timur No. 8 Tahun 2023"
    if (
        ("nomor 8 tahun 2023" in title_low or "no. 8 tahun 2023" in title_low)
        and "jawa timur" in title_low
        and "pajak daerah" in title_low
        and "perubahan atas" not in title_low
    ):
        return "diubah", "Diubah sebagian oleh Perda Provinsi Jawa Timur No. 3 Tahun 2026"
    if (
        ("nomor 3 tahun 2026" in title_low or "no. 3 tahun 2026" in title_low)
        and "jawa timur" in title_low
        and "pajak daerah" in title_low
    ):
        return "berlaku", "Mengubah Perda Provinsi Jawa Timur No. 8 Tahun 2023"

    if "dicabut" in low or "tidak berlaku" in low:
        return "dicabut", raw_status.strip()
    if "diubah" in low:
        return "diubah", raw_status.strip()
    if "berlaku" in low:
        return "berlaku", raw_status.strip()

    if doc_type in {"pengumuman_bapenda", "berita_kebijakan_bapenda"}:
        if any(k in title_low for k in ("pemutihan", "pembebasan", "insentif", "keringanan", "diskon")):
            return "berlaku_periodik", "Kebijakan insentif/pemutihan bersifat periodik sesuai masa berlaku pengumuman"
        return "informasional", "Publikasi/pengumuman resmi Bapenda Jatim"
    if doc_type in {"panduan_bapenda", "sop_bapenda"}:
        return "berlaku", "Halaman panduan/SOP aktif pada portal resmi Bapenda Jatim"

    return "perlu_verifikasi", raw_status.strip()


def infer_topic(title: str, extra: str = "") -> str:
    text = f"{title} {extra}".lower()
    tags: list[str] = []
    if any(k in text for k in ("pkb", "kendaraan bermotor", "samsat", "stnk", "njkb")):
        tags.append("pkb")
    if any(k in text for k in ("bbnkb", "bbn", "balik nama")):
        tags.append("bbnkb")
    if "opsen" in text:
        tags.append("opsen")
    if any(k in text for k in ("hkpd", "hubungan keuangan antara pemerintah pusat")):
        tags.append("hkpd")
    if any(k in text for k in ("pemutihan", "pembebasan", "insentif", "keringanan")):
        tags.append("insentif_pemutihan")
    if any(k in text for k in ("pajak daerah", "retribusi", "pdrd", "pendapatan daerah")):
        tags.append("pajak_daerah")
    if any(k in text for k in ("alur proses", "e-samsat", "mutasi", "pembayaran", "layanan", "standar pelayanan")):
        tags.append("prosedur_layanan")
    return ";".join(tags) if tags else "pajak_daerah_umum"


def is_relevant_regulation(title: str, extra: str = "") -> bool:
    """Filter relevansi agar korpus tetap fokus pada PKB, BBNKB, Opsen, HKPD, dan Pajak Daerah."""
    text = f"{title} {extra}".lower()
    excluded = (
        "anggaran pendapatan dan belanja daerah",
        "pertanggungjawaban pelaksanaan anggaran",
        "perhitungan anggaran pendapatan",
        "sisa perhitungan anggaran",
        "apbd",
        "kode etik",
        "tata beracara",
        "pembentukan susunan organisasi",
        "pajak pertambahan nilai atas penyerahan",
        "pajak penghasilan",
        "bea masuk",
        "cukai hasil tembakau",
        "pajak bumi dan bangunan sektor pertambangan",
    )
    if any(ex in text for ex in excluded):
        return False

    included = (
        "pajak kendaraan bermotor",
        "pkb",
        "bea balik nama kendaraan",
        "bbnkb",
        "pajak daerah",
        "retribusi daerah",
        "pdrd",
        "opsen",
        "hubungan keuangan antara pemerintah pusat",
        "hkpd",
        "samsat",
        "bapenda",
        "njkb",
        "bahan bakar kendaraan bermotor",
        "pajak alat berat",
        "pajak air permukaan",
        "pengenaan pajak kendaraan",
        "pemutihan",
        "pembebasan pajak",
        "insentif pajak",
        "penagihan pajak daerah",
        "pemungutan pajak daerah",
        "bagi hasil pajak",
    )
    return any(inc in text for inc in included)


def infer_doc_type(raw_jenis: str, title: str, fallback: str = "dokumen_resmi") -> str:
    combo = f"{raw_jenis} {title}".lower()
    if "/puu-" in combo or "uji materi" in combo or "pengujian uu" in combo or "pengujian undang-undang" in combo:
        return "putusan_mk"
    if "keputusan bersama" in combo or "kepber" in combo:
        return "kepber_samsat"
    if "undang-undang" in combo or re.search(r"\buu\b", combo):
        return "uu"
    if "peraturan pemerintah" in combo or re.search(r"\bpp\b", combo):
        return "pp"
    if "peraturan presiden" in combo or "perpres" in combo:
        return "perpres"
    if "peraturan menteri dalam negeri" in combo or "permendagri" in combo:
        return "permendagri"
    if "peraturan menteri keuangan" in combo or "pmk" in combo:
        return "pmk"
    if "keputusan menteri" in combo or "kmk" in combo:
        return "kmk"
    if "peraturan menteri" in combo or "permen" in combo:
        return "permen"
    if "peraturan gubernur" in combo or "pergub" in combo:
        return "pergub_jatim"
    if "keputusan bersama" in combo or "kepber" in combo:
        return "kepber_samsat"
    if "keputusan gubernur" in combo or "kepgub" in combo:
        return "kepgub_jatim"
    if "peraturan daerah" in combo or "perda" in combo:
        if "provinsi jawa timur" in combo or "perda jatim" in combo:
            return "perda_provinsi_jatim"
        return "perda_kabkota_jatim"
    if "peraturan dprd" in combo:
        return "peraturan_dprd_jatim"
    return fallback


class CorpusDownloader:
    """Polite, resumable multi-source downloader dengan deduplikasi URL & SHA-256."""

    def __init__(
        self,
        raw_dir: Path | str = "data/raw",
        delay_seconds: float = 0.5,
        timeout: int = 25,
        max_docs: int = 450,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.docs_dir = self.raw_dir / "documents"
        self.register_path = self.raw_dir / "source_register.csv"
        self.manifest_path = self.raw_dir / "corpus_manifest.sha256"
        self.delay_seconds = delay_seconds
        self.timeout = timeout
        self.max_docs = max_docs

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

        self.records: list[DocumentRecord] = []
        self.seen_urls: set[str] = set()
        self.seen_hashes: set[str] = set()
        self.seen_ids: set[str] = set()
        self.seen_portal_titles: set[tuple[str, str]] = set()
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.register_path.is_file():
            return
        with self.register_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row.get("doc_id"):
                    continue
                rec = DocumentRecord(
                    doc_id=row.get("doc_id", ""),
                    title=row.get("title", ""),
                    doc_type=row.get("doc_type", ""),
                    year=row.get("year", "unknown"),
                    source_url=row.get("source_url", ""),
                    fetched_at=row.get("fetched_at", ""),
                    license=row.get("license", LICENSE_GOV_PUBLIC),
                    validity_status=row.get("validity_status", "perlu_verifikasi"),
                    sha256=row.get("sha256", ""),
                    source_portal=row.get("source_portal", ""),
                    jurisdiction=row.get("jurisdiction", ""),
                    topic=row.get("topic", ""),
                    file_path=row.get("file_path", ""),
                    content_type=row.get("content_type", ""),
                    status_notes=row.get("status_notes", ""),
                )
                self.records.append(rec)
                self.seen_urls.add(rec.source_url)
                if rec.sha256:
                    self.seen_hashes.add(rec.sha256)
                self.seen_ids.add(rec.doc_id)
                self.seen_portal_titles.add((rec.source_portal, re.sub(r"[^a-z0-9]+", " ", rec.title.lower()).strip()))
        if self.records:
            LOGGER.info("Loaded %d existing records from %s", len(self.records), self.register_path)

    def _reached_limit(self) -> bool:
        return len(self.records) >= self.max_docs

    def _get(self, url: str, stream: bool = False) -> requests.Response | None:
        for attempt in range(3):
            try:
                if self.delay_seconds > 0:
                    time.sleep(self.delay_seconds)
                resp = self.session.get(url, timeout=self.timeout, allow_redirects=True, stream=stream)
                if resp.status_code == 200:
                    if not stream and ("challenges.cloudflare.com" in resp.text[:2000] or "<title>Just a moment" in resp.text[:1000]):
                        LOGGER.warning("Anti-bot challenge detected at %s; skipping without bypass.", url)
                        return None
                    return resp
                if resp.status_code in (429, 502, 503, 504):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                LOGGER.debug("HTTP %d for %s", resp.status_code, url)
                return None
            except requests.RequestException as exc:
                LOGGER.debug("Request error (%d/3) for %s: %s", attempt + 1, url, exc)
                time.sleep(1.5 * (attempt + 1))
        return None

    def _download_bytes(self, url: str, expect_pdf: bool = False) -> tuple[bytes, str] | None:
        resp = self._get(url, stream=True)
        if resp is None:
            return None
        content_type = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if expect_pdf and total > MAX_PDF_BYTES:
                    LOGGER.warning("Skipping oversized PDF (>%d MB): %s", MAX_PDF_BYTES // (1024 * 1024), url)
                    return None
                chunks.append(chunk)
        finally:
            resp.close()

        data = b"".join(chunks)
        if not data:
            return None
        if expect_pdf:
            if not data[:8].startswith(b"%PDF"):
                LOGGER.debug("Expected PDF but got non-PDF (%s) from %s", content_type, url)
                return None
            return data, "application/pdf"
        if len(data) < 300:
            return None
        return data, content_type or "text/html"

    def _make_unique_id(self, prefix: str, title: str, year: str) -> str:
        base = f"{prefix}_{year}_{slugify(title, 54)}"
        candidate = base
        idx = 2
        while candidate in self.seen_ids:
            candidate = f"{base}_{idx}"
            idx += 1
        return candidate

    def save_document(
        self,
        *,
        data: bytes,
        ext: str,
        title: str,
        doc_type: str,
        year: str,
        source_url: str,
        source_portal: str,
        jurisdiction: str,
        raw_status: str = "",
        topic_hint: str = "",
        content_type: str = "",
        id_prefix: str = "doc",
    ) -> DocumentRecord | None:
        norm_key = (source_portal, re.sub(r"[^a-z0-9]+", " ", title.lower()).strip())
        if source_url in self.seen_urls or norm_key in self.seen_portal_titles:
            return None
        digest = sha256_bytes(data)
        if digest in self.seen_hashes:
            LOGGER.debug("Duplicate SHA-256 skipped: %s (%s)", title[:60], source_url)
            self.seen_urls.add(source_url)
            self.seen_portal_titles.add(norm_key)
            return None

        clean_year = year if re.fullmatch(r"\d{4}", str(year)) else extract_year(title)
        clean_type = slugify(doc_type, 32)
        doc_id = self._make_unique_id(id_prefix, title, clean_year)
        target_dir = self.docs_dir / clean_type / clean_year
        target_dir.mkdir(parents=True, exist_ok=True)
        target_file = target_dir / f"{doc_id}.{ext}"
        target_file.write_bytes(data)

        validity_status, status_notes = normalize_status(raw_status, title=title, doc_type=clean_type)
        rel_path = target_file.relative_to(self.raw_dir).as_posix()

        rec = DocumentRecord(
            doc_id=doc_id,
            title=re.sub(r"\s+", " ", title).strip(),
            doc_type=clean_type,
            year=clean_year,
            source_url=source_url,
            fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            license=LICENSE_GOV_PUBLIC,
            validity_status=validity_status,
            sha256=digest,
            source_portal=source_portal,
            jurisdiction=jurisdiction,
            topic=infer_topic(title, topic_hint),
            file_path=rel_path,
            content_type=content_type or ("application/pdf" if ext == "pdf" else "text/html"),
            status_notes=status_notes,
        )
        self.records.append(rec)
        self.seen_urls.add(source_url)
        self.seen_hashes.add(digest)
        self.seen_ids.add(doc_id)
        self.seen_portal_titles.add(norm_key)
        LOGGER.info(
            "[%d] Saved %-20s | %-4s | %-16s | %s",
            len(self.records),
            rec.doc_type,
            rec.year,
            rec.validity_status,
            rec.title[:70],
        )
        return rec

    def persist_metadata(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        with self.register_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for rec in self.records:
                writer.writerow(asdict(rec))

        all_files = sorted(
            p for p in self.docs_dir.rglob("*") if p.is_file() and p.name != ".gitkeep"
        )
        write_sha256_manifest(all_files, self.manifest_path, base_dir=self.raw_dir)
        LOGGER.info(
            "Persisted %d rows to %s and %d entries to %s",
            len(self.records),
            self.register_path,
            len(all_files),
            self.manifest_path,
        )

    # ------------------------------------------------------------------
    # Source 1: JDIH DPRD Provinsi Jawa Timur
    # ------------------------------------------------------------------
    def collect_jdih_dprd_jatim(self) -> int:
        LOGGER.info("=== Collecting from JDIH DPRD Provinsi Jawa Timur ===")
        base = "https://jdih.dprd.jatimprov.go.id"
        keywords = ["pajak", "kendaraan", "bea balik nama", "bahan bakar", "samsat"]
        candidate_urls: dict[str, str] = {}

        for kw in keywords:
            page = 1
            while page <= 4:
                url = f"{base}/web/peraturan?search_word={requests.utils.quote(kw)}&page={page}"
                resp = self._get(url)
                if not resp:
                    break
                soup = BeautifulSoup(resp.text, "html.parser")
                sc = soup.find("script", {"type": "application/json"})
                if not sc or not sc.text:
                    break
                try:
                    props = json.loads(sc.text).get("props", {})
                except json.JSONDecodeError:
                    break
                topics = props.get("topics") or []
                for t in topics:
                    t_url = t.get("url")
                    t_title = t.get("title", "")
                    if t_url and t_url not in candidate_urls and is_relevant_regulation(t_title, t_url):
                        candidate_urls[t_url] = t_title
                pagination = props.get("pagination") or {}
                if page >= int(pagination.get("lastPage", 1) or 1):
                    break
                page += 1

        LOGGER.info("JDIH DPRD Jatim relevant candidates: %d", len(candidate_urls))
        added = 0
        for detail_url, fallback_title in candidate_urls.items():
            if self._reached_limit():
                break
            if detail_url in self.seen_urls:
                continue
            resp = self._get(detail_url)
            if not resp:
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            sc = soup.find("script", {"type": "application/json"})
            if not sc or not sc.text:
                continue
            try:
                props = json.loads(sc.text).get("props", {})
            except json.JSONDecodeError:
                continue
            topic = props.get("topic") or {}
            title = topic.get("title") or fallback_title or detail_url.rsplit("/", 1)[-1]
            fields = {f.get("title", ""): f for f in (props.get("pageFields") or [])}

            nomor = (fields.get("Nomor Peraturan") or {}).get("value", "")
            tahun_from_title = extract_year(title, default="")
            tahun_field = fields.get("Tahun Terbit") or {}
            tahun_label = str(tahun_field.get("selectedLabel") or "").strip()
            tahun = tahun_from_title or (tahun_label if re.fullmatch(r"\d{4}", tahun_label) else "unknown")

            jenis = (fields.get("Singkatan Jenis") or {}).get("value", "PERDA")
            status_field = fields.get("Keterangan Status") or {}
            raw_status = str(status_field.get("selectedLabel") or "").strip()
            lampiran = fields.get("Lampiran") or {}
            pdf_url = lampiran.get("fileUrl") or topic.get("attachFileUrl") or ""

            if nomor and "nomor" not in title.lower():
                full_title = f"Peraturan Daerah Provinsi Jawa Timur Nomor {nomor} Tahun {tahun} {title}"
            else:
                full_title = title

            if not is_relevant_regulation(full_title, detail_url):
                continue

            doc_type = infer_doc_type(jenis, f"{full_title} provinsi jawa timur", fallback="perda_provinsi_jatim")
            saved = None
            if pdf_url and pdf_url.startswith("http"):
                dl = self._download_bytes(pdf_url, expect_pdf=True)
                if dl:
                    saved = self.save_document(
                        data=dl[0],
                        ext="pdf",
                        title=full_title,
                        doc_type=doc_type,
                        year=tahun,
                        source_url=pdf_url,
                        source_portal="jdih.dprd.jatimprov.go.id",
                        jurisdiction="Provinsi Jawa Timur",
                        raw_status=raw_status,
                        topic_hint=f"provinsi jawa timur {detail_url}",
                        content_type=dl[1],
                        id_prefix="dprd_jatim",
                    )
            if saved is None:
                saved = self.save_document(
                    data=resp.content,
                    ext="html",
                    title=full_title,
                    doc_type=doc_type,
                    year=tahun,
                    source_url=detail_url,
                    source_portal="jdih.dprd.jatimprov.go.id",
                    jurisdiction="Provinsi Jawa Timur",
                    raw_status=raw_status,
                    topic_hint=f"provinsi jawa timur {detail_url}",
                    content_type="text/html",
                    id_prefix="dprd_jatim",
                )
            if saved:
                added += 1
                if added % 15 == 0:
                    self.persist_metadata()

        self.persist_metadata()
        LOGGER.info("JDIH DPRD Jatim added %d documents.", added)
        return added

    # ------------------------------------------------------------------
    # Source 2: Bapenda Provinsi Jawa Timur
    # ------------------------------------------------------------------
    def collect_bapenda_jatim(self, max_blog_pages: int = 18) -> int:
        LOGGER.info("=== Collecting from Bapenda Provinsi Jawa Timur ===")
        base = "https://bapenda.jatimprov.go.id"
        added = 0

        # 2A. Arsip Peraturan & Arsip Resmi Bapenda (/arsip/peraturan, /arsip/renstra, /arsip/majalah, /arsip/laporan-keuangan)
        arsip_endpoints = [
            ("/arsip/peraturan", None, "bapenda_reg", "bapenda jawa timur peraturan"),
            ("/arsip/renstra", "renstra_bapenda", "bapenda_renstra", "renstra kebijakan pkb bapenda jatim"),
            ("/arsip/majalah", "publikasi_bapenda", "bapenda_majalah", "majalah artha praja pkb bapenda jatim"),
            ("/arsip/laporan-keuangan", "laporan_bapenda", "bapenda_lapkeu", "laporan keuangan pad pkb bapenda jatim"),
        ]
        for arsip_path, forced_type, id_pref, hint in arsip_endpoints:
            resp_arsip = self._get(f"{base}{arsip_path}")
            if not resp_arsip:
                continue
            soup = BeautifulSoup(resp_arsip.text, "html.parser")
            for tr in soup.select("table tr"):
                if self._reached_limit():
                    break
                a = tr.find("a", href=True)
                if not a or ".pdf" not in a["href"].lower():
                    continue
                pdf_url = urljoin(base, a["href"].strip())
                if pdf_url in self.seen_urls:
                    continue
                cols = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                title = next((c for c in cols if c and c.lower() not in {"download", "unduh"}), a.get_text(" ", strip=True))
                year = extract_year(title)
                doc_type = forced_type or infer_doc_type("", title, fallback="pergub_jatim")
                jurisdiction = "Nasional" if doc_type in {"uu", "pp", "perpres", "permendagri", "pmk"} else "Provinsi Jawa Timur"
                dl = self._download_bytes(pdf_url, expect_pdf=True)
                if dl:
                    rec = self.save_document(
                        data=dl[0],
                        ext="pdf",
                        title=title,
                        doc_type=doc_type,
                        year=year,
                        source_url=pdf_url,
                        source_portal="bapenda.jatimprov.go.id",
                        jurisdiction=jurisdiction,
                        raw_status="Berlaku",
                        topic_hint=hint,
                        content_type=dl[1],
                        id_prefix=id_pref,
                    )
                    if rec:
                        added += 1

        # 2B. Halaman Panduan Layanan & SOP/Maklumat PDF dari beranda Bapenda
        resp_home = self._get(f"{base}/")
        guide_urls: dict[str, str] = {}
        extra_pdfs: dict[str, str] = {}
        if resp_home:
            soup_h = BeautifulSoup(resp_home.text, "html.parser")
            for a in soup_h.find_all("a", href=True):
                href = a["href"].strip()
                txt = a.get_text(" ", strip=True)
                full = urljoin(base, href)
                if not full.startswith(base):
                    continue
                if "/p/" in urlparse(full).path:
                    guide_urls[full] = txt or full.rsplit("/", 1)[-1]
                elif full.lower().endswith(".pdf") and "/storage/arsips/" in full:
                    extra_pdfs[full] = txt or full.rsplit("/", 1)[-1]

        for guide_url, link_title in guide_urls.items():
            if self._reached_limit():
                break
            if guide_url in self.seen_urls:
                continue
            rg = self._get(guide_url)
            if not rg:
                continue
            sg = BeautifulSoup(rg.text, "html.parser")
            h1 = sg.find(["h1", "h2"])
            title = (h1.get_text(" ", strip=True) if h1 else "") or link_title
            if len(title) < 4:
                title = link_title
            rec = self.save_document(
                data=rg.content,
                ext="html",
                title=f"Panduan Bapenda Jatim - {title}",
                doc_type="panduan_bapenda",
                year=extract_year(rg.text[:4000], default="2025"),
                source_url=guide_url,
                source_portal="bapenda.jatimprov.go.id",
                jurisdiction="Provinsi Jawa Timur",
                raw_status="Berlaku",
                topic_hint=f"panduan samsat bapenda {guide_url}",
                content_type="text/html",
                id_prefix="bapenda_guide",
            )
            if rec:
                added += 1

        for pdf_url, link_title in extra_pdfs.items():
            if self._reached_limit():
                break
            if pdf_url in self.seen_urls:
                continue
            dl = self._download_bytes(pdf_url, expect_pdf=True)
            if dl:
                rec = self.save_document(
                    data=dl[0],
                    ext="pdf",
                    title=f"Dokumen Layanan Bapenda Jatim - {link_title}",
                    doc_type="sop_bapenda",
                    year=extract_year(f"{link_title} {pdf_url}", default="2025"),
                    source_url=pdf_url,
                    source_portal="bapenda.jatimprov.go.id",
                    jurisdiction="Provinsi Jawa Timur",
                    raw_status="Berlaku",
                    topic_hint="sop pelayanan bapenda jatim",
                    content_type=dl[1],
                    id_prefix="bapenda_sop",
                )
                if rec:
                    added += 1

        # 2C. Pengumuman & Berita Kebijakan Resmi Bapenda (/blog, /blog/pengumuman, /blog/upt)
        post_urls: list[tuple[str, str]] = []
        seen_post_urls: set[str] = set()
        blog_feeds = [
            (f"{base}/blog/pengumuman", "pengumuman_bapenda", 5),
            (f"{base}/blog/upt", "berita_kebijakan_bapenda", 5),
            (f"{base}/blog/berita", "berita_kebijakan_bapenda", max_blog_pages),
        ]
        for feed_url, feed_type, max_p in blog_feeds:
            for page in range(1, max_p + 1):
                page_url = f"{feed_url}?page={page}" if page > 1 else feed_url
                rb = self._get(page_url)
                if not rb:
                    break
                sb = BeautifulSoup(rb.text, "html.parser")
                found_on_page = 0
                for a in sb.find_all("a", href=True):
                    full = urljoin(base, a["href"].strip())
                    parsed = urlparse(full)
                    if parsed.netloc != "bapenda.jatimprov.go.id":
                        continue
                    parts = [p for p in parsed.path.split("/") if p]
                    # format: /blog/<category>/<slug>
                    if len(parts) >= 3 and parts[0] == "blog":
                        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                        if clean_url not in seen_post_urls:
                            seen_post_urls.add(clean_url)
                            post_urls.append((clean_url, feed_type))
                            found_on_page += 1
                if found_on_page == 0:
                    break

        for post_url, feed_type in post_urls:
            if self._reached_limit():
                break
            if post_url in self.seen_urls:
                continue
            rp = self._get(post_url)
            if not rp:
                continue
            sp = BeautifulSoup(rp.text, "html.parser")
            h1 = sp.find("h1") or sp.find("h2")
            title = (h1.get_text(" ", strip=True) if h1 else "") or post_url.rsplit("/", 1)[-1].replace("-", " ").title()
            if title.lower() in {"bapenda", "berita", "pengumuman"}:
                title = post_url.rsplit("/", 1)[-1].replace("-", " ").title()
            year = extract_year(sp.get_text(" ", strip=True)[:2500], default="2025")
            rec = self.save_document(
                data=rp.content,
                ext="html",
                title=title,
                doc_type=feed_type,
                year=year,
                source_url=post_url,
                source_portal="bapenda.jatimprov.go.id",
                jurisdiction="Provinsi Jawa Timur",
                raw_status="",
                topic_hint=f"bapenda jatim {post_url}",
                content_type="text/html",
                id_prefix="bapenda_post",
            )
            if rec:
                added += 1

        self.persist_metadata()
        LOGGER.info("Bapenda Jatim added %d documents.", added)
        return added

    # ------------------------------------------------------------------
    # Source 3: Database Peraturan Ditjen PP Kemenkumham (peraturan.go.id)
    # ------------------------------------------------------------------
    def _discover_jatim_pemrakarsa_ids(self) -> dict[str, str]:
        resp = self._get("https://peraturan.go.id/perda")
        if not resp:
            return {}
        soup = BeautifulSoup(resp.text, "html.parser")
        sel = soup.find("select", {"name": "PerdaSearch[pemrakarsa_id]"})
        if not sel:
            return {}
        found: dict[str, str] = {}
        for opt in sel.find_all("option"):
            name = opt.get_text(" ", strip=True).lower()
            val = (opt.get("value") or "").strip()
            if val and name in JATIM_PEMRAKARSA_NAMES:
                found[name] = val
        return found

    def _collect_peraturan_detail(self, detail_url: str, default_jurisdiction: str) -> bool:
        if detail_url in self.seen_urls or self._reached_limit():
            return False
        resp = self._get(detail_url)
        if not resp:
            return False
        soup = BeautifulSoup(resp.text, "html.parser")
        meta: dict[str, str] = {}
        for tr in soup.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if len(cells) >= 2:
                meta[cells[0].lower()] = cells[1]

        jenis = meta.get("jenis/bentuk peraturan", "")
        pemrakarsa = meta.get("pemrakarsa", default_jurisdiction)
        nomor = meta.get("nomor", "")
        tahun = meta.get("tahun", "")
        tentang = meta.get("tentang", "")
        raw_status = meta.get("status", "")

        if tentang and nomor and tahun:
            title = f"{jenis.title()} {pemrakarsa.title()} Nomor {nomor} Tahun {tahun} tentang {tentang}"
        else:
            title = soup.title.get_text(strip=True) if soup.title else detail_url.rsplit("/", 1)[-1]
        if not re.fullmatch(r"\d{4}", tahun):
            tahun = extract_year(title)

        if not is_relevant_regulation(title, f"{tentang} {pemrakarsa}"):
            self.seen_urls.add(detail_url)
            return False

        doc_type = infer_doc_type(jenis, f"{title} {pemrakarsa}", fallback="peraturan_pusat")
        jurisdiction = pemrakarsa.title() if pemrakarsa else default_jurisdiction

        # Cari file PDF utama (prioritas bukan penjelasan 'pjl' jika ada batang tubuh 'bt')
        pdf_links = [
            urljoin("https://peraturan.go.id", a["href"].strip())
            for a in soup.find_all("a", href=True)
            if ".pdf" in a["href"].lower() and "/files/" in a["href"].lower()
        ]
        pdf_links = list(dict.fromkeys(pdf_links))
        pdf_links.sort(key=lambda u: ("pjl" in u.lower(), len(u)))

        saved = None
        for pdf_url in pdf_links[:1]:
            if pdf_url in self.seen_urls:
                self.seen_urls.add(detail_url)
                return False
            dl = self._download_bytes(pdf_url, expect_pdf=True)
            if dl:
                saved = self.save_document(
                    data=dl[0],
                    ext="pdf",
                    title=title,
                    doc_type=doc_type,
                    year=tahun,
                    source_url=pdf_url,
                    source_portal="peraturan.go.id",
                    jurisdiction=jurisdiction,
                    raw_status=raw_status,
                    topic_hint=f"{tentang} {pemrakarsa}",
                    content_type=dl[1],
                    id_prefix="peraturan_go",
                )
                self.seen_urls.add(detail_url)
                break

        if saved is None:
            saved = self.save_document(
                data=resp.content,
                ext="html",
                title=title,
                doc_type=doc_type,
                year=tahun,
                source_url=detail_url,
                source_portal="peraturan.go.id",
                jurisdiction=jurisdiction,
                raw_status=raw_status,
                topic_hint=f"{tentang} {pemrakarsa}",
                content_type="text/html",
                id_prefix="peraturan_go",
            )
        return saved is not None

    def collect_peraturan_go_id(self) -> int:
        LOGGER.info("=== Collecting from peraturan.go.id (Pusat + Perda Jatim & Kab/Kota) ===")
        base = "https://peraturan.go.id"
        added = 0

        # 3A. Regulasi Nasional terkait PKB, BBNKB, HKPD, PDRD, Opsen
        global_queries = [
            ("pajak kendaraan bermotor", 5),
            ("bea balik nama kendaraan bermotor", 2),
            ("hubungan keuangan antara pemerintah pusat", 2),
            ("pajak daerah dan retribusi daerah", 3),
            ("pajak daerah", 4),
            ("retribusi daerah", 2),
            ("pajak bahan bakar kendaraan", 1),
            ("pajak air permukaan", 1),
            ("opsen pajak", 1),
        ]
        detail_queue: list[tuple[str, str]] = []
        queued_set: set[str] = set()

        for kw, max_pages in global_queries:
            for page in range(1, max_pages + 1):
                url = f"{base}/cariglobal?PeraturanSearch%5Bidglobal%5D={requests.utils.quote(kw)}&page={page}"
                resp = self._get(url)
                if not resp:
                    break
                soup = BeautifulSoup(resp.text, "html.parser")
                ids = list(
                    dict.fromkeys(
                        urljoin(base, a["href"].strip())
                        for a in soup.find_all("a", href=True)
                        if a["href"].startswith("/id/") and a["href"] != "/id/#"
                    )
                )
                if not ids:
                    break
                for item_url in ids:
                    # Fokus pada regulasi pusat (uu, pp, perpres, permen) atau provinsi/kabkota Jatim
                    slug = item_url.rsplit("/", 1)[-1].lower()
                    is_national = slug.startswith(("uu-", "pp-", "perpres-", "permendagri-", "pmk-", "permen"))
                    is_jatim = "jawa-timur" in slug or any(
                        city.replace(" ", "-") in slug for city in JATIM_PEMRAKARSA_NAMES
                    )
                    if (is_national or is_jatim) and item_url not in queued_set:
                        queued_set.add(item_url)
                        detail_queue.append((item_url, "Nasional" if is_national else "Jawa Timur"))

        # 3B. Perda Provinsi Jawa Timur & 33+ Kab/Kota Jawa Timur (Pajak Daerah / Opsen)
        pemrakarsa_map = self._discover_jatim_pemrakarsa_ids()
        LOGGER.info("Discovered %d Jatim pemrakarsa IDs on peraturan.go.id", len(pemrakarsa_map))
        for name, pid in sorted(pemrakarsa_map.items()):
            search_terms = ["pajak", "retribusi"] if name == "provinsi jawa timur" else ["pajak daerah", "pajak"]
            for term in search_terms:
                url = (
                    f"{base}/cariperda?PerdaSearch%5Bpemrakarsa_id%5D={pid}"
                    f"&PerdaSearch%5Btentang%5D={requests.utils.quote(term)}"
                )
                resp = self._get(url)
                if not resp:
                    continue
                soup = BeautifulSoup(resp.text, "html.parser")
                ids = list(
                    dict.fromkeys(
                        urljoin(base, a["href"].strip())
                        for a in soup.find_all("a", href=True)
                        if a["href"].startswith("/id/") and a["href"] != "/id/#"
                    )
                )
                for item_url in ids:
                    if item_url not in queued_set:
                        queued_set.add(item_url)
                        detail_queue.append((item_url, name.title()))

        LOGGER.info("Queued %d unique regulation pages on peraturan.go.id", len(detail_queue))
        for idx, (detail_url, jurisdiction) in enumerate(detail_queue, start=1):
            if self._reached_limit():
                break
            if self._collect_peraturan_detail(detail_url, jurisdiction):
                added += 1
            if idx % 25 == 0:
                self.persist_metadata()

        self.persist_metadata()
        LOGGER.info("peraturan.go.id added %d documents.", added)
        return added

    # ------------------------------------------------------------------
    # Source 4: JDIH Kementerian Keuangan RI (jdih.kemenkeu.go.id)
    # ------------------------------------------------------------------
    def collect_jdih_kemenkeu(self) -> int:
        LOGGER.info("=== Collecting from JDIH Kementerian Keuangan RI ===")
        base = "https://jdih.kemenkeu.go.id"
        # Seed dokumen inti HKPD/PDRD yang wajib masuk korpus
        seed_slugs = [
            "uu-1-tahun-2022",
            "pp-35-tahun-2023",
            "pp-4-tahun-2023",
            "pp-37-tahun-2023",
            "pp-38-tahun-2023",
            "uu-28-tahun-2009",
            "pmk-7-tahun-2025",
        ]
        dok_urls: list[str] = [f"{base}/dok/{slug}" for slug in seed_slugs]
        seen_dok: set[str] = set(dok_urls)

        queries = [
            ("hubungan keuangan antara pemerintah pusat", 4),
            ("pajak daerah", 5),
            ("opsen pajak", 3),
            ("pajak kendaraan bermotor", 2),
            ("ketentuan umum pajak daerah", 2),
            ("retribusi daerah", 3),
            ("dana bagi hasil", 2),
        ]

        for kw, max_pages in queries:
            for page in range(1, max_pages + 1):
                url = f"{base}/search?q={requests.utils.quote(kw)}&page={page}"
                resp = self._get(url)
                if not resp:
                    break
                soup = BeautifulSoup(resp.text, "html.parser")
                links = list(
                    dict.fromkeys(
                        urljoin(base, a["href"].strip())
                        for a in soup.find_all("a", href=True)
                        if a["href"].startswith("/dok/")
                    )
                )
                if not links:
                    break
                for link in links:
                    if link not in seen_dok:
                        seen_dok.add(link)
                        dok_urls.append(link)

        added = 0
        for dok_url in dok_urls:
            if self._reached_limit():
                break
            if dok_url in self.seen_urls:
                continue
            resp = self._get(dok_url)
            if not resp:
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            raw_title = soup.title.get_text(strip=True) if soup.title else dok_url.rsplit("/", 1)[-1]
            title = re.sub(r"\s*\|\s*JDIH Kementerian Keuangan.*$", "", raw_title).strip()
            if not is_relevant_regulation(title, dok_url):
                self.seen_urls.add(dok_url)
                continue
            year = extract_year(title)

            # Deteksi status dari teks halaman detail
            lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]
            raw_status = ""
            for ln in lines[:80]:
                low = ln.lower()
                if low in {"berlaku", "dicabut", "tidak berlaku", "diubah", "berlaku sebagian"}:
                    raw_status = ln
                    break
            doc_type = infer_doc_type("", title, fallback="pmk")

            pdf_links = [
                urljoin(base, a["href"].strip())
                for a in soup.find_all("a", href=True)
                if "/api/download/" in a["href"] and ".pdf" in a["href"].lower()
            ]
            saved = None
            if pdf_links:
                pdf_url = pdf_links[0]
                if pdf_url not in self.seen_urls:
                    dl = self._download_bytes(pdf_url, expect_pdf=True)
                    if dl:
                        saved = self.save_document(
                            data=dl[0],
                            ext="pdf",
                            title=title,
                            doc_type=doc_type,
                            year=year,
                            source_url=pdf_url,
                            source_portal="jdih.kemenkeu.go.id",
                            jurisdiction="Nasional",
                            raw_status=raw_status,
                            topic_hint="kemenkeu hkpd pajak daerah opsen",
                            content_type=dl[1],
                            id_prefix="kemenkeu",
                        )
                        self.seen_urls.add(dok_url)
            if saved is None and dok_url not in self.seen_urls:
                saved = self.save_document(
                    data=resp.content,
                    ext="html",
                    title=title,
                    doc_type=doc_type,
                    year=year,
                    source_url=dok_url,
                    source_portal="jdih.kemenkeu.go.id",
                    jurisdiction="Nasional",
                    raw_status=raw_status,
                    topic_hint="kemenkeu hkpd pajak daerah opsen",
                    content_type="text/html",
                    id_prefix="kemenkeu",
                )
            if saved:
                added += 1

        self.persist_metadata()
        LOGGER.info("JDIH Kemenkeu added %d documents.", added)
        return added

    def print_summary(self) -> None:
        by_portal: dict[str, int] = {}
        by_type: dict[str, int] = {}
        by_status: dict[str, int] = {}
        by_ext: dict[str, int] = {}
        for rec in self.records:
            by_portal[rec.source_portal] = by_portal.get(rec.source_portal, 0) + 1
            by_type[rec.doc_type] = by_type.get(rec.doc_type, 0) + 1
            by_status[rec.validity_status] = by_status.get(rec.validity_status, 0) + 1
            ext = Path(rec.file_path).suffix.lstrip(".") or "unknown"
            by_ext[ext] = by_ext.get(ext, 0) + 1

        print("\n" + "=" * 68)
        print(f"CORPUS COLLECTION SUMMARY — Total Documents: {len(self.records)}")
        print("=" * 68)
        print("By Source Portal :", dict(sorted(by_portal.items())))
        print("By Document Type :", dict(sorted(by_type.items(), key=lambda kv: -kv[1])))
        print("By Validity Stat :", dict(sorted(by_status.items(), key=lambda kv: -kv[1])))
        print("By File Format   :", dict(sorted(by_ext.items())))
        print("=" * 68)


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tahap 1 Corpus Collection — RAG PKB Jawa Timur")
    parser.add_argument(
        "--sources",
        default="dprd_jatim,bapenda,peraturan,kemenkeu",
        help="Comma-separated sources: dprd_jatim,bapenda,peraturan,kemenkeu",
    )
    parser.add_argument("--raw-dir", default="data/raw", help="Target directory for raw corpus")
    parser.add_argument("--delay", type=float, default=0.4, help="Polite delay between requests (seconds)")
    parser.add_argument("--max-docs", type=int, default=420, help="Maximum total documents to collect")
    parser.add_argument("--max-blog-pages", type=int, default=18, help="Max Bapenda blog pages to crawl")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    collector = CorpusDownloader(
        raw_dir=args.raw_dir,
        delay_seconds=args.delay,
        max_docs=args.max_docs,
    )
    selected = [s.strip().lower() for s in args.sources.split(",") if s.strip()]

    if "dprd_jatim" in selected:
        collector.collect_jdih_dprd_jatim()
    if "bapenda" in selected:
        collector.collect_bapenda_jatim(max_blog_pages=args.max_blog_pages)
    if "peraturan" in selected:
        collector.collect_peraturan_go_id()
    if "kemenkeu" in selected:
        collector.collect_jdih_kemenkeu()

    collector.persist_metadata()
    collector.print_summary()


if __name__ == "__main__":
    main()
