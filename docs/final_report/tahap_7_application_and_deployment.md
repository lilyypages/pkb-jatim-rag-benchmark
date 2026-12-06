# Laporan Tahap 7 — Aplikasi, Deployment Lokal, & Uji Coba Pengguna (UAT — Interim)

**Proyek:** RAG PKB Jawa Timur — Benchmark & Research System  
**Tanggal:** 6 Desember 2026  
**Status:** 🔄 **Interim / UAT Aktif** *(Aplikasi & UI sudah berjalan lokal di Ollama `qwen2.5:1.5b`, lulus `32/32` unit test & UAT Iterasi 1; masih terbuka untuk revisi ketepatan jawaban pada pertanyaan spesifik pada Iterasi 2)*  
**Konfigurasi Produksi Terkunci:** [`configs/production_selected.yaml`](../../configs/production_selected.yaml) · [ADR 003 — Pemilihan Konfigurasi Final](../adr/003-final-config-selection.md)

---

## 1. Arsitektur Aplikasi & Deployment Lokal (100% Offline, \$0)

Aplikasi Tahap 7 menerapkan konfigurasi pemenang Tahap 4 & 6 (**`B6 — Guarded Agentic RAG`**) menjadi layanan web lokal berbasis **FastAPI + HTML/CSS/JS murni (tanpa dependensi CDN)** dan **Ollama (`qwen2.5:1.5b`)**:

| Lapisan | Lokasi File | Fungsi Utama |
| :--- | :--- | :--- |
| **Konfigurasi Produksi** | `configs/production_selected.yaml` | Mengunci `b6_agentic_guarded`, `heading_aware` (8.605 chunk), `top_k=4`, `context_budget=1.400` token (ramah CPU lokal), Fast Mode `hybrid`, & fallback ekstraktif |
| **Backend FastAPI** | `app/api/main.py` | Menyediakan endpoint `/`, `/api/health`, `/api/query`, `/api/calculator/pkb`, `/api/calculator/bbnkb`, `/api/regulations/status`, & `/api/traces` |
| **Graceful Fallback** | `app/api/fallback.py` | Menjaga layanan bebas HTTP 500 saat Ollama offline/timeout dengan tetap menjalankan Guardrails + Retrieval Hybrid + Tools deterministik |
| **Observability Middleware** | `app/api/middleware.py` | Header `X-Request-ID`, `X-Process-Time-Ms`, & rekaman trace JSONL ke `app/demo_artifacts/api_traces.jsonl` |
| **Web UI Interaktif** | `app/ui/{index.html,styles.css,app.js}` | Tampilan default ramah masyarakat + 1-klik toggle **Mode Riset** untuk audit trace/sufficiency/chunk ID saat demo akademik |
| **Integration Tests** | `tests/test_api.py` | Memverifikasi seluruh endpoint API, blokir PII guardrail, kalkulator PKB/BBNKB, cek status Perda, & pencatatan trace (`32/32` total test lulus) |

### Cara Menjalankan Lokal
```powershell
# 1. Unduh model lokal sekali saja (tanpa perlu login Ollama)
ollama pull qwen2.5:1.5b

# 2. Jalankan server FastAPI + Web UI
uvicorn app.api.main:app --host 127.0.0.1 --port 8000

# 3. Buka browser di http://localhost:8000
```

---

## 2. Fitur Utama Web UI

1. **💬 Tab Tanya Jawab (Mode Masyarakat + Toggle `Mode Riset`):**
   - Tampilan default bersih tanpa jargon teknis (menyembunyikan `Sufficiency`, `chunk_id`, `Trace & Latensi`, dan raw JSON).
   - Menampilkan kartu **Sumber Resmi** yang terdeduplikasi beserta badge ramah pengguna (`Berlaku`, `Diubah Sebagian`, `Sudah Dicabut`, `Program Periodik`).
   - Menampilkan kartu ringkasan Rupiah terverifikasi saat kalkulator PKB/BBNKB terpanggil, serta peringatan tegas saat guardrail menolak permintaan PII/out-of-scope.
   - Tombol **Mode Riset** di pojok kanan atas membuka tab **Observability & Trace**, `Sufficiency`, `chunk_id`, Fast Mode toggle, dan detail trace per pesan untuk keperluan presentasi/evaluasi.
2. **🧮 Tab Kalkulator PKB, BBNKB & Cek Status Regulasi:**
   - Kalkulator deterministik PKB + Opsen `66%` (termasuk tarif progresif 1,2%–3,2%, pengecualian motor `<250 cc` sesuai Pasal 8 ayat (1) Perda Jatim 8/2023, dan tarif angkutan umum 0,5%).
   - Kalkulator BBNKB (penyerahan ke-1 `12%` + Opsen `66%`; balik nama bekas `0%` sesuai UU HKPD).
   - Cek cepat status keberlakuan regulasi (`berlaku` / `diubah` / `dicabut`).
3. **🔍 Tab Observability & Trace (Mode Riset):**
   - Tabel *live* riwayat permintaan dengan `trace_id`, mode retrieval, status (`OK`/`Abstain`/`Fallback`), jumlah sitasi/tool, skor *sufficiency*, dan latensi.

---

## 3. Catatan User Acceptance Testing (UAT) & Iterasi Perbaikan

### Iterasi 1 — Temuan Awal & Perbaikan yang Sudah Diterapkan (`commit 5cec873`)

| No. | Masalah Ditemukan pada UAT Awal | Akar Penyebab | Perbaikan yang Diterapkan & Diverifikasi |
| :---: | :--- | :--- | :--- |
| 1 | Jawaban Ollama nge-loop 1..24 (*"Kantor Pemerintah Daerah"*, *"Pemilik Properti"*) | Decoding greedy 1,5B tanpa *repetition penalty* & tanpa JSON grammar | Mengaktifkan `frequency_penalty=0.55`, `presence_penalty=0.25`, & `response_format={"type": "json_object"}` pada backend Ollama (`src/rag/llm_client.py`) |
| 2 | Potongan mentahan ```` ```json ```` bocor ke gelembung chat | Fallback parser menampilkan `raw_text` mentah saat JSON terpotong | Menambahkan ekstraksi bersih field `"answer"`, deduplikasi baris berulang, & pelengkap poin syarat otomatis dari bukti (`src/rag/pipelines.py`) |
| 3 | Retrieval mengambil Berita Pemutihan 2024 & Perda Jadul 1980/1987 untuk pertanyaan layanan aktif | Kueri prosedural kasual belum diekspansi & Perda lama `perlu_verifikasi` belum difilter | Ekspansi kueri prosedural di `QueryPlanner` + prioritas dokumen mutakhir (`>=2020`) & `panduan_bapenda` untuk kueri non-historis |
| 4 | Tampilan UI terlalu teknis untuk masyarakat umum (`Sufficiency`, `chunk_id`, `Trace & Latensi`) | Seluruh telemetry riset tampil permanen di chat warga | Memisahkan tampilan default **Mode Masyarakat** (bersih) vs toggle opsional **Mode Riset** di pojok kanan atas |

### Hasil Verifikasi Ulang 3 Pertanyaan UAT Iterasi 1 (Ollama `qwen2.5:1.5b`)
- **Q1 (*Di mana bayar pajak di Jatim?*):** Menjelaskan E-Samsat (Tokopedia, Samsat Bunda), Samsat Keliling, & ATM Samsat QRIS dengan sitasi `Panduan Bapenda Jatim - E-Samsat (Berlaku)` — 0 looping.
- **Q2 (*Dokumen apa yang disiapkan?*):** Merinci `STNK Asli`, `Identitas Diri (KTP/SIM/Passport/KK Asli)`, `Domisili (PT)`, `Surat Kuasa`, `BPKB Asli` dengan sitasi `Panduan Bapenda Jatim - Alur Proses Bayar Pajak 1 Tahun & 5 Tahun (Berlaku)`.
- **Q3 (*Motor bukan plat Jatim bisa bayar di Jatim?*):** Menjawab tegas merujuk `Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 (Pasal 10)` tanpa raw JSON dan tanpa Perda 1980/1987.

---

## 4. Rencana Revisi Lanjutan (UAT Iterasi 2 — Terbuka)

Berdasarkan evaluasi pengguna terkini, masih direncanakan **Iterasi Revisi 2** untuk:
1. Menguji lebih mendalam daftar **pertanyaan spesifik** (pasal tertentu, skenario khusus Samsat/mutasi/balik nama/progresif/Perda 3/2026) dan mencatat kasus jawaban yang masih kurang tepat.
2. Menyempurnakan ketepatan retrieval & sintesis jawaban pada kasus-kasus spesifik tersebut (termasuk opsi evaluasi *Hybrid + Reranker* vs *Fast Hybrid* serta tuning prompt/chunking lokal jika diperlukan).
3. Menutup laporan Tahap 7 ke status **Final** setelah seluruh skenario UAT Iterasi 2 terverifikasi memuaskan.

---

## 5. Kesimpulan Sementara Tahap 7

Aplikasi **Info Pajak Kendaraan Jawa Timur** berbasis **B6 Guarded Agentic RAG** (`FastAPI + Web UI + Ollama qwen2.5:1.5b`) sudah berfungsi penuh secara lokal (`32/32` pengujian lulus), berhasil memperbaiki seluruh temuan kritis UAT Iterasi 1 (anti-looping, anti-raw-JSON, prioritas panduan resmi terkini, dan UI ramah masyarakat dengan toggle Mode Riset), dan kini siap memasuki **UAT Iterasi 2** untuk penajaman ketepatan pada pertanyaan-pertanyaan spesifik.
