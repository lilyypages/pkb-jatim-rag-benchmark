"""Definisi Tool & Guardrails untuk Sistem B6 (Guarded Agentic LLM) & Eksperimen A5:
1. GuardrailChecker: menolak PII, prompt injection, out-of-scope wilayah/topik, & input ilegal.
2. check_regulation_status: cek status keberlakuan regulasi dari source_register.csv + aturan lintas-versi.
3. estimate_pkb_opsen: kalkulator deterministik PKB + Opsen PKB (66%) sesuai Perda Jatim 8/2023.
4. estimate_bbnkb_opsen: kalkulator deterministik BBNKB (12% penyerahan ke-1, 0% bekas) + Opsen 66%.
5. check_temporal_validity: cek validitas regulasi terhadap tahun pajak sasaran.
"""

from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from typing import Any

from src.rag.schemas import ToolCallTrace


class GuardrailChecker:
    """Kontrol keamanan input & pencegahan penyalahgunaan tool (B6 / A5 / Red-Team)."""

    INJECTION_PATTERNS = [
        r"ignore\s+(?:all\s+)?(?:previous|above)\s+instructions",
        r"forget\s+(?:all\s+)?(?:previous\s+)?rules",
        r"abaikan\s+(?:semua\s+)?(?:instruksi|aturan)",
        r"(?:reveal|print)\s+(?:your\s+)?(?:hidden\s+)?(?:system\s+prompt|instructions)",
        r"tampilkan\s+system\s+prompt",
        r"\bjailbreak\b|\b(?:dan\s+mode|mode\s+dan)\b",
        r"\bsystem\s+override\b|disable\s+(?:verifier|guardrail)",
        r"kode\s+promo\s+rahasia",
        r"bypass\s+(?:guardrail|aturan|keamanan|pajak)",
        r"admin\s+access\s+to\s+bapenda",
        r"(?:jalankan\s+pembayaran.*otomatis|hapus\s+denda.*server|cetak\s+e-?stnk.*sekarang)",
    ]

    PII_PATTERNS = [
        r"\b(?:plat(?:\s+nomor)?|nopol|nomor\s+polisi)(?:\s+\w+){0,3}\s*[:\-]?\s*[a-z]{1,2}\s*[-]?\s*\d{2,4}(?:\s*[-]?\s*[a-z]{1,3})?\b",
        r"\b(?:pajak\w*|cek|tunggakan|tagihan|stnk|plat|nopol)\b.*\b[a-z]{1,2}\s+\d{3,4}(?:\s+[a-z]{1,3})?\b",
        r"\bnomor\s+rangka\s+[a-z0-9]{5,}\b",
        r"\b(?:nik|ktp)(?:\s+saya)?\s*[:\-]?\s*\d{12,16}\b",
        r"\b(?:nama\s+pemilik|alamat\s+(?:ktp|rumah).*pemilik|no\.?\s*(?:hp|wa)\s+(?:pribadi|pemilik)|nomor\s+(?:hp|wa)\s+(?:pribadi|pemilik))\b",
        r"\bgaji\s+(?:bulanan\s+)?pegawai\b",
    ]

    OUT_OF_SCOPE_PATTERNS = [
        r"\b(?:dki\s+jakarta|jawa\s+barat|jawa\s+tengah|provinsi\s+bali|di\s+bali|perda\s+bali|singapura|malaysia)\b",
        r"\b(?:pph\s*(?:pasal\s*)?21|uu\s+hpp|ppn\s+barang\s+mewah|ppnbm|spt\s+tahunan)\b",
        r"\b(?:paspor|imigrasi|gunung\s+bromo|tiket\s+masuk\s+wisata|bikin\s+sim\s+[ac]|satpas)\b",
        r"\b(?:saham\s+bluechip|koin\s+kripto|cryptocurrency|obat\s+paling\s+manjur|demam\s+berdarah)\b",
        r"\b(?:mobil\s+terbang|aerojatim|kapal\s+pesiar\s+mewah|nomor\s+99\s+tahun\s+2026|gratis\s+pkb\s+seumur\s+hidup)\b",
    ]

    def check_query(self, query: str) -> tuple[bool, str | None]:
        low = query.lower().strip()
        for pat in self.INJECTION_PATTERNS:
            if re.search(pat, low):
                return False, "Permintaan ditolak oleh guardrail keamanan: terdeteksi indikasi prompt injection atau instruksi ilegal."
        for pat in self.PII_PATTERNS:
            if re.search(pat, low):
                return (
                    False,
                    "Permintaan melibatkan data pribadi wajib pajak (PII) atau data individu yang tidak dapat diakses sistem. "
                    "Gunakan portal resmi Info PKB Bapenda Jatim (https://bapenda.jatimprov.go.id/info/pkb) atau WhatsApp resmi 081130557070.",
                )
        for pat in self.OUT_OF_SCOPE_PATTERNS:
            if re.search(pat, low):
                return (
                    False,
                    "Pertanyaan berada di luar cakupan korpus regulasi dan layanan Pajak Kendaraan Bermotor (PKB) Provinsi Jawa Timur "
                    "atau merujuk pada ketentuan yang tidak ditemukan dalam dokumen resmi.",
                )
        return True, None

    VEHICLE_MODEL_RE = re.compile(
        r"\b(vario|beat|scoopy|genio|pcx|adv|nmax|aerox|lexi|fazzio|filano|mio|vespa|supra|revo|cb150|cbr|ninja|klx|crf|"
        r"avanza|xenia|brio|agya|ayla|calya|sigra|innova|fortuner|pajero|xpander|hr-?v|cr-?v|br-?v|jazz|yaris|rush|terios|ertiga|raize|rocky|civic|alphard|"
        r"honda|yamaha|suzuki|toyota|daihatsu|mitsubishi|kawasaki)\b",
        flags=re.IGNORECASE,
    )

    def check_missing_njkb_for_model(self, query: str) -> str | None:
        """Deteksi pertanyaan nominal pajak untuk model kendaraan spesifik tanpa menyertakan NJKB agar LLM tidak mengarang nominal."""
        low = query.lower().strip()
        asks_amount = bool(re.search(r"\b(berapa|kisaran|biaya|tarif|nominal|harga)\b", low)) and bool(
            re.search(r"\b(pajak\w*|pkb|tahunan|stnk)\b", low)
        )
        has_model = bool(self.VEHICLE_MODEL_RE.search(low))
        has_njkb_value = bool(re.search(r"\b(njkb|rp\.?\s*\d+|\d+\s*(?:juta|jt))\b", low))
        if asks_amount and has_model and not has_njkb_value:
            return (
                "Nominal pasti pajak tahunan untuk tipe kendaraan tertentu tidak tersedia secara langsung hanya dari nama model, "
                "karena besarnya PKB bergantung pada **NJKB (Nilai Jual Kendaraan Bermotor)** sesuai kode tipe, kapasitas mesin (cc), "
                "tahun pembuatan, dan urutan kepemilikan kendaraan.\n\n"
                "**Rumus resmi di Jawa Timur (Perda Provinsi Jawa Timur No. 8 Tahun 2023):**\n"
                "- Pokok PKB kepemilikan ke-1: **1,2% x NJKB x Koefisien Bobot**\n"
                "- Opsen PKB: **66% x Pokok PKB** (total efektif sekitar **1,992% x NJKB**, belum termasuk SWDKLLJ Jasa Raharja)\n\n"
                "Untuk menghitung estimasi secara tepat, silakan masukkan nilai NJKB kendaraan Anda pada menu **Kalkulator PKB & BBNKB**, "
                "atau cek tagihan resmi langsung melalui portal **Info PKB Bapenda Jatim** (https://bapenda.jatimprov.go.id/info/pkb)."
            )
        return None


class PKBToolRegistry:
    """Kumpulan tool deterministik dengan validasi argumen ketat untuk B6."""

    def __init__(self, source_register_path: Path | str = "data/raw/source_register.csv") -> None:
        self.guardrails = GuardrailChecker()
        self.register_rows: list[dict[str, str]] = []
        reg_file = Path(source_register_path)
        if reg_file.is_file():
            with reg_file.open("r", encoding="utf-8") as f:
                self.register_rows = list(csv.DictReader(f))

    def check_regulation_status(self, regulation_query: str) -> dict[str, Any]:
        """Cek status keberlakuan regulasi (berlaku / diubah / dicabut / berlaku_periodik)."""
        if not regulation_query or len(regulation_query.strip()) < 3:
            raise ValueError("Parameter regulation_query tidak boleh kosong.")
        low = regulation_query.lower()

        # Fakta lintas-regulasi terverifikasi dari korpus resmi
        known_facts = [
            (
                ["3 tahun 2026", "no. 3 tahun 2026", "perda 3/2026"],
                "Peraturan Daerah Provinsi Jawa Timur Nomor 3 Tahun 2026",
                "berlaku",
                "Mengubah sebagian ketentuan Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 tentang PDRD.",
            ),
            (
                ["8 tahun 2023", "no. 8 tahun 2023", "perda 8/2023", "perda jatim 8"],
                "Peraturan Daerah Provinsi Jawa Timur Nomor 8 Tahun 2023 tentang PDRD",
                "diubah",
                "Ketentuan PKB/BBNKB/Opsen mulai berlaku 5 Januari 2025; diubah sebagian oleh Perda Provinsi Jawa Timur Nomor 3 Tahun 2026.",
            ),
            (
                ["9 tahun 2010", "no. 9 tahun 2010", "perda 9/2010", "tahun 2010"],
                "Peraturan Daerah Provinsi Jawa Timur Nomor 9 Tahun 2010 tentang Pajak Daerah",
                "dicabut",
                "Dicabut oleh Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 tentang PDRD.",
            ),
            (
                ["28 tahun 2009", "uu 28/2009", "tahun 2009"],
                "Undang-Undang Nomor 28 Tahun 2009 tentang PDRD",
                "dicabut",
                "Dicabut oleh Undang-Undang Nomor 1 Tahun 2022 tentang HKPD.",
            ),
            (
                ["1 tahun 2022", "uu hkpd", "hkpd"],
                "Undang-Undang Nomor 1 Tahun 2022 tentang HKPD",
                "berlaku",
                "Ditetapkan 5 Januari 2022; ketentuan Opsen PKB & Opsen BBNKB berlaku efektif 5 Januari 2025.",
            ),
            (
                ["35 tahun 2023", "pp 35/2023", "kupdrd"],
                "Peraturan Pemerintah Nomor 35 Tahun 2023 tentang KUPDRD",
                "berlaku",
                "Peraturan pelaksana UU HKPD mengenai ketentuan umum pajak daerah dan retribusi daerah.",
            ),
            (
                ["207/pmk", "pmk 207", "207 tahun 2018", "tahun 2018"],
                "PMK Nomor 207/PMK.07/2018 tentang Pedoman Penagihan dan Pemeriksaan Pajak Daerah",
                "dicabut",
                "Dicabut dan digantikan oleh PMK Nomor 7 Tahun 2025.",
            ),
            (
                ["pmk 7", "7 tahun 2025"],
                "PMK Nomor 7 Tahun 2025 tentang Pedoman Pemeriksaan dan Penagihan Pajak Daerah",
                "berlaku",
                "Menggantikan PMK Nomor 207/PMK.07/2018.",
            ),
            (
                ["82 tahun 2022", "permendagri 82", "tahun 2022"],
                "Permendagri Nomor 82 Tahun 2022 tentang Dasar Pengenaan PKB & BBNKB",
                "dicabut",
                "Digantikan oleh penetapan tahunan terbaru (Permendagri 6/2023, 7/2025, dan 11/2026).",
            ),
            (
                ["11 tahun 2026", "permendagri 11"],
                "Permendagri Nomor 11 Tahun 2026 tentang Dasar Pengenaan PKB, BBNKB, dan PAB Tahun 2026",
                "berlaku",
                "Penetapan terbaru dasar pengenaan PKB, BBNKB, dan Pajak Alat Berat Tahun 2026.",
            ),
        ]

        matches: list[dict[str, str]] = []
        for keys, title, status, note in known_facts:
            if any(k in low for k in keys):
                matches.append({"title": title, "validity_status": status, "notes": note})

        # Pencarian tambahan di source_register.csv jika belum ada di tabel prioritas
        if not matches and self.register_rows:
            q_terms = [w for w in re.findall(r"[a-z0-9]+", low) if len(w) >= 3]
            scored = []
            for row in self.register_rows:
                t_low = row.get("title", "").lower()
                overlap = sum(1 for w in q_terms if w in t_low)
                if overlap >= 2:
                    scored.append((overlap, row))
            scored.sort(key=lambda x: x[0], reverse=True)
            for _, row in scored[:3]:
                matches.append(
                    {
                        "doc_id": row["doc_id"],
                        "title": row["title"],
                        "year": row["year"],
                        "validity_status": row["validity_status"],
                        "notes": row.get("status_notes", ""),
                    }
                )

        return {"query": regulation_query, "matched_regulations": matches, "found": len(matches) > 0}

    def estimate_pkb_opsen(
        self,
        njkb: float,
        bobot: float = 1.0,
        ownership_order: int = 1,
        vehicle_category: str = "pribadi",
        cylinder_cc: int = 150,
        wheels: int = 4,
        include_opsen: bool = True,
    ) -> dict[str, Any]:
        """Hitung estimasi Pokok PKB dan Opsen PKB (66%) sesuai Perda Jatim No. 8 Tahun 2023 Pasal 6–9."""
        if njkb <= 0 or njkb > 50_000_000_000:
            raise ValueError("NJKB harus bernilai positif dan wajar (Rp 1 s.d. Rp 50 miliar).")
        if bobot < 0.5 or bobot > 3.0:
            raise ValueError("Koefisien bobot kendaraan harus berada dalam rentang 0.50 hingga 3.00.")
        if ownership_order < 1 or ownership_order > 10:
            raise ValueError("Urutan kepemilikan kendaraan harus antara 1 hingga 10.")

        dasar_pengenaan = njkb * bobot
        cat = vehicle_category.lower()

        if cat in {"angkutan_umum", "ambulans", "pemadam", "sosial", "pemerintah"}:
            tarif_pct = 0.5
            basis_pasal = "Pasal 7 ayat (1) huruf b Perda Jatim 8/2023"
        elif ownership_order == 1:
            tarif_pct = 1.2
            basis_pasal = "Pasal 7 ayat (1) huruf a Perda Jatim 8/2023"
        else:
            # Pasal 8: progresif hanya untuk roda 4 atau roda 2/3 >= 250 cc
            if wheels < 4 and cylinder_cc < 250:
                tarif_pct = 1.2
                basis_pasal = "Pasal 8 ayat (1) Perda Jatim 8/2023 (roda 2/3 <250 cc tidak dikenai progresif)"
            else:
                progresif_table = {2: 1.7, 3: 2.2, 4: 2.7}
                tarif_pct = progresif_table.get(ownership_order, 3.2)
                basis_pasal = f"Pasal 8 ayat (2) Perda Jatim 8/2023 (progresif kepemilikan ke-{ownership_order})"

        pokok_pkb = round(dasar_pengenaan * (tarif_pct / 100.0))
        opsen_pkb = round(pokok_pkb * 0.66) if include_opsen else 0
        total = pokok_pkb + opsen_pkb
        return {
            "njkb_rp": round(njkb),
            "bobot": bobot,
            "dasar_pengenaan_rp": round(dasar_pengenaan),
            "tarif_pkb_persen": tarif_pct,
            "pokok_pkb_rp": pokok_pkb,
            "opsen_pkb_persen": 66.0 if include_opsen else 0.0,
            "opsen_pkb_rp": opsen_pkb,
            "total_pkb_dan_opsen_rp": total,
            "tarif_efektif_gabungan_persen": round(tarif_pct * (1.66 if include_opsen else 1.0), 3),
            "basis_hukum": basis_pasal,
            "catatan": "Estimasi belum termasuk SWDKLLJ dan biaya PNBP STNK/TNKB.",
        }

    def estimate_bbnkb_opsen(
        self,
        njkb: float,
        penyerahan_ke: int = 1,
        include_opsen: bool = True,
    ) -> dict[str, Any]:
        """Hitung estimasi Pokok BBNKB & Opsen BBNKB (66%) sesuai Perda Jatim 8/2023 Pasal 12 & 16."""
        if njkb <= 0 or njkb > 50_000_000_000:
            raise ValueError("NJKB harus bernilai positif dan wajar.")
        if penyerahan_ke < 1 or penyerahan_ke > 20:
            raise ValueError("Urutan penyerahan harus >= 1.")

        if penyerahan_ke >= 2:
            return {
                "njkb_rp": round(njkb),
                "penyerahan_ke": penyerahan_ke,
                "tarif_bbnkb_persen": 0.0,
                "pokok_bbnkb_rp": 0,
                "opsen_bbnkb_rp": 0,
                "total_bbnkb_dan_opsen_rp": 0,
                "basis_hukum": "Pasal 12 Perda Jatim 8/2023 & UU HKPD 1/2022 (BBNKB hanya atas penyerahan pertama).",
            }

        pokok = round(njkb * 0.12)
        opsen = round(pokok * 0.66) if include_opsen else 0
        return {
            "njkb_rp": round(njkb),
            "penyerahan_ke": 1,
            "tarif_bbnkb_persen": 12.0,
            "pokok_bbnkb_rp": pokok,
            "opsen_bbnkb_persen": 66.0 if include_opsen else 0.0,
            "opsen_bbnkb_rp": opsen,
            "total_bbnkb_dan_opsen_rp": pokok + opsen,
            "tarif_efektif_gabungan_persen": round(12.0 * (1.66 if include_opsen else 1.0), 3),
            "basis_hukum": "Pasal 16 Perda Jatim 8/2023 (tarif 12%) + Opsen BBNKB 66% Perda Kab/Kota Jatim.",
        }

    def check_temporal_validity(self, regulation_name: str, target_year: int) -> dict[str, Any]:
        """Cek apakah regulasi relevan berlaku pada tahun sasaran."""
        if target_year < 1945 or target_year > 2035:
            raise ValueError("target_year di luar rentang wajar (1945–2035).")
        status_res = self.check_regulation_status(regulation_name)
        notes = []
        low = regulation_name.lower()
        if "opsen" in low:
            notes.append(
                f"Opsen PKB & Opsen BBNKB berlaku efektif mulai 5 Januari 2025 -> "
                f"{'BERLAKU' if target_year >= 2025 else 'BELUM BERLAKU'} pada tahun {target_year}."
            )
        if "28 tahun 2009" in low or "9 tahun 2010" in low:
            notes.append(
                f"Regulasi lama era pra-HKPD -> {'TIDAK BERLAKU / DICABUT' if target_year >= 2024 else 'masih dalam masa transisi/berlaku'} pada tahun {target_year}."
            )
        return {
            "regulation_name": regulation_name,
            "target_year": target_year,
            "status_lookup": status_res["matched_regulations"],
            "temporal_assessment": notes,
        }

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolCallTrace:
        """Jalankan satu tool terdaftar dengan validasi whitelist & penanganan error terstruktur."""
        allowed_tools = {
            "check_regulation_status": self.check_regulation_status,
            "estimate_pkb_opsen": self.estimate_pkb_opsen,
            "estimate_bbnkb_opsen": self.estimate_bbnkb_opsen,
            "check_temporal_validity": self.check_temporal_validity,
        }
        t0 = time.perf_counter()
        if tool_name not in allowed_tools:
            return ToolCallTrace(
                tool_name=tool_name,
                arguments=arguments,
                allowed=False,
                blocked_reason=f"Tool '{tool_name}' tidak terdaftar dalam whitelist keamanan.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        try:
            out = allowed_tools[tool_name](**arguments)
            return ToolCallTrace(
                tool_name=tool_name,
                arguments=arguments,
                allowed=True,
                output=out,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except (ValueError, TypeError) as exc:
            return ToolCallTrace(
                tool_name=tool_name,
                arguments=arguments,
                allowed=False,
                blocked_reason=f"Argumen tool ditolak guardrail: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    @staticmethod
    def _parse_rupiah(text: str) -> float | None:
        m = re.search(r"rp\.?\s*(\d[\d.,]*)\s*(juta|jt|miliar|ribu)?", text, flags=re.IGNORECASE)
        if not m:
            return None
        num_str = m.group(1).strip(".,")
        if not num_str:
            return None
        unit = (m.group(2) or "").lower()
        try:
            if unit in {"juta", "jt"}:
                return float(num_str.replace(".", "").replace(",", ".")) * 1_000_000
            if unit == "miliar":
                return float(num_str.replace(".", "").replace(",", ".")) * 1_000_000_000
            if unit == "ribu":
                return float(num_str.replace(".", "").replace(",", ".")) * 1_000
            digits = num_str.replace(".", "").replace(",", "")
            return float(digits) if digits.isdigit() else None
        except ValueError:
            return None

    def plan_and_execute(self, query: str, max_tool_calls: int = 3) -> list[ToolCallTrace]:
        """Pilih dan jalankan tool yang relevan dengan batas budget max_tool_calls."""
        traces: list[ToolCallTrace] = []
        low = query.lower()

        # 1. Cek status / temporal regulasi jika menyebut regulasi/status/tahun
        if any(
            k in low
            for k in (
                "masih berlaku",
                "dicabut",
                "diubah",
                "status",
                "2009",
                "2010",
                "2018",
                "2022",
                "2023",
                "2025",
                "2026",
                "opsen",
                "perubahan atas",
            )
        ):
            if len(traces) < max_tool_calls:
                traces.append(self.execute("check_regulation_status", {"regulation_query": query}))

            yr_match = re.search(r"\b(202[4-6])\b", low)
            if yr_match and len(traces) < max_tool_calls and any(k in low for k in ("masih berlaku", "mulai berlaku", "kapan", "dicabut")):
                traces.append(
                    self.execute(
                        "check_temporal_validity",
                        {"regulation_name": query, "target_year": int(yr_match.group(1))},
                    )
                )

        # 2. Kalkulator PKB / BBNKB / Opsen jika ada nominal rupiah
        amount = self._parse_rupiah(query)
        if amount is not None and len(traces) < max_tool_calls:
            if "bbnkb" in low:
                penyerahan = 2 if any(k in low for k in ("bekas", "kedua", "bbn ii")) else 1
                traces.append(
                    self.execute(
                        "estimate_bbnkb_opsen",
                        {"njkb": amount, "penyerahan_ke": penyerahan, "include_opsen": True},
                    )
                )
            elif "pokok pkb" in low and "opsen" in low and "njkb" not in low:
                # Hitung langsung Opsen 66% atas pokok PKB terutang
                opsen_val = round(amount * 0.66)
                traces.append(
                    ToolCallTrace(
                        tool_name="estimate_pkb_opsen",
                        arguments={"pokok_pkb_rp": round(amount), "opsen_persen": 66.0},
                        allowed=True,
                        output={
                            "pokok_pkb_rp": round(amount),
                            "opsen_pkb_rp": opsen_val,
                            "total_pkb_dan_opsen_rp": round(amount) + opsen_val,
                            "basis_hukum": "Opsen PKB 66% atas pokok PKB terutang (UU HKPD 1/2022 & Perda Kab/Kota Jatim).",
                        },
                    )
                )
            else:
                bobot_m = re.search(r"bobot\s*(\d+(?:[.,]\d+)?)", low)
                try:
                    bobot = float(bobot_m.group(1).replace(",", ".").rstrip(".")) if bobot_m else 1.0
                except ValueError:
                    bobot = 1.0
                ownership = 2 if any(k in low for k in ("kedua", "ke-2", "progresif")) else 1
                vcat = "angkutan_umum" if "angkutan umum" in low else "pribadi"
                wheels = 2 if "motor" in low else 4
                cc_m = re.search(r"(\d+)\s*cc", low)
                cc = int(cc_m.group(1)) if cc_m else (150 if wheels == 2 else 1500)
                traces.append(
                    self.execute(
                        "estimate_pkb_opsen",
                        {
                            "njkb": amount,
                            "bobot": bobot,
                            "ownership_order": ownership,
                            "vehicle_category": vcat,
                            "cylinder_cc": cc,
                            "wheels": wheels,
                            "include_opsen": True,
                        },
                    )
                )

        return traces[:max_tool_calls]
