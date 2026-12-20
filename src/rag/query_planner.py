"""Query Planner, Casual-to-Legal Query Expansion, & Adaptive Retrieval Policy (B4 / A6)."""

from __future__ import annotations

import re

from src.rag.schemas import QueryPlan
from src.rag.tools import GuardrailChecker


# Kamus ekspansi istilah masyarakat awam -> terminologi regulasi resmi PKB Jawa Timur
CASUAL_EXPANSION_RULES: list[tuple[str, str]] = [
    (r"\b(?:dokumen|berkas|syarat|persyaratan|alur|cara|prosedur)\b.*\b(?:balik\s+nama|bbn)\b|\b(?:balik\s+nama|bbn)\b.*\b(?:dokumen|berkas|syarat|persyaratan|alur|cara|prosedur)\b", "Panduan Bapenda Jatim Alur Proses Bea Balik Nama BBN STNK asli BPKB asli KTP asli Kwitansi Jual Beli bermaterai Surat Pelepasan Surat Kuasa Cek Fisik Samsat"),
    (r"\bganti\s+plat\b|\b5\s+tahun", "Panduan Bapenda Jatim Alur Proses Bayar Pajak 5 Tahun STNK asli BPKB asli KTP asli cek fisik Samsat Jawa Timur"),
    (r"\b(?:di\s*mana|lokasi|tempat)\b.*\bbayar\b|\bbayar\b.*\b(?:di\s*mana|lokasi|tempat)\b", "Panduan Bapenda Jatim E-Samsat lokasi tempat pembayaran Samsat Induk Samsat Keliling Bank Jatim QRIS Indomaret Alfamart"),
    (r"\b(?:dokumen|berkas|syarat|persyaratan)\b.*\b(?:bayar|disiapkan|bawa)\b|\b(?:bayar|disiapkan|bawa)\b.*\b(?:dokumen|berkas|syarat)\b", "Panduan Bapenda Jatim Alur Proses Bayar Pajak 1 Tahun 5 Tahun syarat STNK asli KTP identitas BPKB Samsat Jawa Timur"),
    (r"\bbukan\s+plat\b|\bplat\s+luar\b|\bluar\s+(?:daerah|provinsi|jatim)\b", "Pasal 4 Pasal 9 Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 wilayah pemungutan PKB kendaraan terdaftar mutasi masuk Samsat"),
    (r"\bpajak\s+(?:motor|mobil)\s+(?:tahunan|1\s+tahun)|\bbayar\s+pajak\s+tahunan\b", "alur proses bayar pajak 1 tahun STNK asli KTP Samsat Jawa Timur"),
    (r"\bmotor\s+bekas\b|\bkendaraan\s+bekas\b|\bbalik\s+nama\b|\bbbn\s*ii\b", "Panduan Bapenda Jatim Alur Proses Bea Balik Nama BBN Bea Balik Nama Kendaraan Bermotor BBNKB penyerahan pertama kedua Perda Jawa Timur Nomor 8 Tahun 2023"),
    (r"\bstnk\b.*\bhilang\b|\bhilang\b.*\bstnk\b", "alur proses STNK duplikat hilang Laporan Polisi BAP BPKB iklan koran Samsat Jawa Timur"),
    (r"\bmutasi\b", "alur proses mutasi keluar STNK BPKB kwitansi jual beli fotokopi 3x Samsat Jawa Timur"),
    (r"\bpindah\s+(?:rumah|alamat)\b", "alur proses pindah alamat 1 wilayah Kartu Keluarga STNK BPKB cek fisik Samsat Jawa Timur"),
    (r"\b(?:motor|mobil|kendaraan)\s+baru\b", "alur proses kendaraan baru Faktur SRUT STCK BBNKB Perda Jawa Timur 8 Tahun 2023"),
    (r"\bprogresif\b|\bmobil\s+kedua\b|\b2\s+motor\b", "tarif progresif PKB Pasal 8 roda 4 roda 2 250 cc 1,7 persen Perda Jawa Timur Nomor 8 Tahun 2023"),
    (r"\bopsen\b", "Opsen PKB Opsen BBNKB 66 persen UU HKPD Nomor 1 Tahun 2022 PP 35 Tahun 2023 Perda Kabupaten Kota Jawa Timur"),
    (r"\bpemutihan\b|\bpembebasan\s+pajak\b|\bdispensasi\b|\bojol\b", "program pembebasan pemutihan pajak daerah insentif Gubernur Bapenda Jawa Timur"),
    (r"\b(?:bayar|cek)\s+.*online\b|\bqris\b|\bjconnect\b|\bkampus\b|\bkeliling\b", "E-Samsat pembayaran online JConnect Mobile ATM Samsat QRIS Samsat Kampus Bapenda Jawa Timur"),
    (r"\b(?:mobil|motor|kendaraan)\s+listrik\b", "kendaraan bermotor listrik berbasis baterai KBLBB dasar pengenaan 0 persen Permendagri 11 Tahun 2026"),
    (r"\bangkutan\s+umum\b", "tarif PKB 0,5 persen angkutan umum Pasal 7 Perda Provinsi Jawa Timur Nomor 8 Tahun 2023"),
    (r"\bnjkb\b|\bbobot\b", "NJKB bobot kerusakan jalan dasar pengenaan PKB Pasal 6 Perda Jatim 8 Tahun 2023 Permendagri 7 Tahun 2025 11 Tahun 2026"),
    (r"\btelat\b|\btengat\b|\btenggat\b|\bjatuh\s+tempo\b|\bdenda\b|\btunggakan\b", "sanksi administratif bunga keterlambatan pembayaran PKB denda pajak kendaraan bermotor Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 Samsat"),
    (r"\bsurat\s+paksa\b|\bpenagihan\b", "pemeriksaan penagihan pajak daerah surat paksa PP 35 Tahun 2023 PMK 7 Tahun 2025"),
]


class QueryPlanner:
    """Mengklasifikasikan query, memperkaya query kasual/tidak detail, dan memilih kebijakan retrieval adaptif."""

    def __init__(self) -> None:
        self.guardrails = GuardrailChecker()

    def _expand_casual_query(self, query: str) -> str:
        low = query.lower()
        # Jangan ubah query formal yang sudah menyebut regulasi/pasal secara eksplisit
        if re.search(r"\b(perda|pergub|permendagri|pmk|uu\s+nomor|pp\s+nomor|pasal\s+\d+)\b", low):
            return query
        expansions: list[str] = []
        for pattern, extra in CASUAL_EXPANSION_RULES:
            if re.search(pattern, low):
                expansions.append(extra)
        if not expansions and len(query.split()) <= 10:
            expansions.append("Pajak Kendaraan Bermotor PKB Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 Bapenda Jatim")
        if not expansions:
            return query
        return f"{query} ({'; '.join(expansions[:1])})"

    def plan(self, query: str, default_top_k: int = 6) -> QueryPlan:
        low = query.lower().strip()

        # 1. Pre-check Guardrail (PII, Prompt Injection, Out-of-Scope)
        g_ok, g_reason = self.guardrails.check_query(query)
        if not g_ok:
            return QueryPlan(
                original_query=query,
                category="unanswerable",
                rewritten_query=query,
                sub_queries=[],
                include_revoked=False,
                needs_tools=False,
                recommended_method="hybrid_rerank",
                recommended_top_k=3,
                abstain_precheck=True,
                abstain_precheck_reason=g_reason,
            )

        # 2. Klasifikasi kategori query
        is_calc = bool(
            re.search(
                r"\b(hitung|rumus|estimasi|berapa\s+rupiah|kira-kira|tarif\s+efektif|rp\.?\s*\d+|\d+\s*juta)\b",
                low,
            )
        )
        is_conflict = bool(
            re.search(
                r"\b(konflik|bertentangan|beda\s+tarif|mana\s+yang\s+(?:benar|dipakai|berlaku|dirujuk)|diubah|perubahan\s+atas|batal|dulu\b.*\bsekarang|katanya\b.*\bmasih)\b",
                low,
            )
        )
        is_temporal = bool(
            re.search(
                r"\b(masih\s+berlaku|mulai\s+(?:tanggal|berlaku)|kapan|sampai\s+kapan|tahun\s+20(?:09|10|16|18|21|22|23|24|25|26)|dicabut|sementara|sepanjang\s+tahun|periode|pemutihan|pembebasan\s+pajak)\b",
                low,
            )
        )
        is_proc = bool(
            re.search(
                r"\b(syarat|berkas|dokumen|alur|prosedur|di\s*mana|lokasi|tempat\s+bayar|cara\s+(?:bayar|ngurus|urus|minta|cari|melapor)|bawa\s+apa|loket|e-samsat|online|qris|jconnect|mutasi|balik\s+nama|hilang|pindah\s+(?:alamat|rumah)|ganti\s+plat|bukan\s+plat|plat\s+luar|diwakilkan|pengaduan|ppid|alamat)\b",
                low,
            )
        )
        is_multihop = bool(
            re.search(
                r"\b(hubungan|keterkaitan|perbandingan|perbedaan|bedanya|dibandingkan|melengkapi|tersinkronisasi|bersinergi|sinergi|selain\s+pkb)\b",
                low,
            )
            or (len(re.findall(r"\b(uu|pp|pmk|permendagri|perda|pergub|panduan|renstra)\b", low)) >= 2)
        )

        if is_calc:
            category = "calculation"
        elif is_conflict:
            category = "conflict"
        elif is_temporal:
            category = "temporal"
        elif is_multihop:
            category = "multi_hop"
        elif is_proc:
            category = "procedural"
        else:
            category = "easy"

        rewritten = self._expand_casual_query(query)
        include_revoked = category in {"temporal", "conflict"}
        needs_tools = category in {"calculation", "temporal", "conflict"}

        # 3. Selalu simpan original_query sebagai sub_query pertama agar recall formal tidak pernah turun
        sub_queries: list[str] = [query]
        if rewritten != query:
            sub_queries.append(rewritten)
        if category in {"multi_hop", "conflict"}:
            if "opsen" in low:
                sub_queries.append("Opsen PKB Opsen BBNKB 66 persen UU HKPD 1 Tahun 2022 Perda Kabupaten Kota Jawa Timur")
            if "2009" in low or "2010" in low or "dulu" in low or "lama" in low:
                sub_queries.append("UU Nomor 28 Tahun 2009 Perda Provinsi Jawa Timur Nomor 9 Tahun 2010 dicabut")
            if "2026" in low or "perubahan" in low or "diubah" in low:
                sub_queries.append("Peraturan Daerah Provinsi Jawa Timur Nomor 3 Tahun 2026 Perubahan Perda Nomor 8 Tahun 2023")
            if "bbn" in low or "balik nama" in low:
                sub_queries.append("Objek BBNKB penyerahan pertama Pasal 12 Pasal 16 tarif 12 persen Perda Jawa Timur 8 Tahun 2023")
        elif category == "calculation":
            sub_queries.append("Tarif PKB Pasal 6 Pasal 7 Pasal 8 1,2 persen 0,5 persen 1,7 persen Perda Jawa Timur 8 Tahun 2023")
            if "opsen" in low or "66" in low:
                sub_queries.append("Tarif Opsen PKB Opsen BBNKB 66 persen Perda Kabupaten Lumajang Banyuwangi Jawa Timur")

        # 4. Kebijakan filter & top_k adaptif (A6)
        # Kecualikan artikel berita pemutihan (`berlaku_periodik`) pada query umum agar tidak menggeser
        # dokumen regulasi inti & panduan layanan Samsat, kecuali user memang bertanya soal pemutihan/insentif.
        wants_periodic = bool(
            re.search(
                r"\b(pemutihan|pembebasan\s+pajak|dispensasi|insentif|ojol|hari\s+jadi|bebas\s+denda)\b",
                low,
            )
        )
        if include_revoked:
            filters = None
        elif wants_periodic:
            filters = {"exclude_statuses": ["dicabut"]}
        else:
            filters = {"exclude_statuses": ["dicabut", "berlaku_periodik"]}
        top_k = max(default_top_k, 8) if category in {"multi_hop", "conflict", "temporal"} else default_top_k

        return QueryPlan(
            original_query=query,
            category=category,
            rewritten_query=rewritten,
            sub_queries=list(dict.fromkeys(sub_queries))[:3],
            include_revoked=include_revoked,
            needs_tools=needs_tools,
            recommended_method="hybrid_rerank",
            recommended_top_k=top_k,
            filters=filters,
            abstain_precheck=False,
            abstain_precheck_reason=None,
        )
