# Materi Slide Presentasi — RAG PKB Jawa Timur

Dokumen ini berisi draf konten **11 slide presentasi** (siap disalin ke PowerPoint / Canva) beserta catatan pembicara dan daftar skenario demo langsung.

---

## Slide 1 — Judul
- **Judul:** Sistem & Benchmark Retrieval-Augmented Generation (RAG) untuk Regulasi dan Layanan Pajak Kendaraan Bermotor (PKB) Provinsi Jawa Timur
- **Subjudul:** Evaluasi Sistematis Arsitektur B0–B6, Eksperimen Ablasi A1–A7, Red-Teaming, dan Deployment Aplikasi Lokal
- **Identitas:** Nama / NIM / Program Studi / Mata Kuliah NLP
- **Catatan pembicara:** Perkenalkan topik: membangun sistem tanya-jawab regulasi PKB Jawa Timur yang tidak sekadar menjawab, tetapi terverifikasi secara empiris melalui benchmark terstruktur.

---

## Slide 2 — Latar Belakang & Permasalahan
- **Kompleksitas Regulasi PKB Jawa Timur:**
  - Perubahan aturan lintas waktu (UU HKPD No. 1/2022, Perda Jatim No. 8/2023 yang diubah sebagian oleh Perda No. 3/2026, serta pemberlakuan Opsen 66%).
  - Masyarakat sering bertanya dengan bahasa awam/tidak rinci (*"syarat balik nama"*, *"telat 5 tahun"*), bukan menyebut nomor pasal.
- **Kelemahan LLM Standar (Tanpa RAG):**
  - Rentan halusinasi tarif/prosedur, tidak memiliki sitasi regulasi resmi, dan rawan kebocoran privasi (PII) atau *prompt injection*.
- **Kebutuhan:** Sistem RAG yang **terukur (benchmark)**, **aman (guardrail)**, **akurat pada perhitungan (tool calling)**, dan dapat dijalankan secara lokal.

---

## Slide 3 — Tujuan Proyek
1. Membangun korpus regulasi & panduan layanan resmi PKB Provinsi Jawa Timur yang tervalidasi.
2. Menyusun dataset benchmark terstruktur beserta *ground-truth* (`qrels` & jawaban acuan) bebas kebocoran data (*zero leakage*).
3. Membandingkan secara terkontrol **7 arsitektur sistem (B0–B6)** dan **7 eksperimen ablasi (A1–A7)** dengan base model tunggal (`Qwen2.5-1.5B-Instruct`).
4. Menguji ketahanan keamanan (*Red-Teaming*) dan konsistensi (*Repeatability*).
5. Mengimplementasikan sistem terpilih ke dalam aplikasi web interaktif (Streamlit + Docker + Ollama).

---

## Slide 4 — Korpus Data & Dataset Benchmark
- **Korpus Dokumen Resmi (Tahap 1):**
  - **308 dokumen unik** (`152 PDF` + `156 HTML`, total 312,13 MB) dari 4 portal resmi (Bapenda Jatim, JDIH/DPRD Jatim, peraturan pusat).
  - Tervalidasi SHA-256 (`0 error`), diekstrak strukturnya (`951 BAB`, `8.465 Pasal`, `7.509 Ayat`), dan diberi label status keberlakuan (`berlaku`, `diubah`, `dicabut`, `berlaku_periodik`).
- **Benchmark Dataset (Tahap 5):**
  - **200 query unik** (`120 formal` + `80 casual/non-detail`) & **282 `qrels`**.
  - Split terkunci SHA-256 (`0` kebocoran): **`train = 70`** (khusus QLoRA), **`dev = 50`** (pemilihan konfigurasi), **`test_locked = 80`** (evaluasi final 1×).
  - Tambahan **25 kasus uji Red-Team** (PII, *prompt injection*, *out-of-scope*).

---

## Slide 5 — Arsitektur Sistem & Alur Pipeline (B6 Terpilih)
- **Alur End-to-End:**
  `Query Pengguna` → **Input Guardrail** (blokir PII/Injection/Out-of-Scope) → **Adaptive Query Planner** (ekspansi bahasa awam & filter metadata) → **Hybrid Retrieval** (FAISS `intfloat/multilingual-e5-small` + BM25 RRF + Cross-Encoder Reranker `mmarco-mMiniLMv2`) → **Tool Calling Deterministik** (Kalkulator PKB/BBNKB/Opsen 66% & Cek Status Regulasi) → **LLM Generator** → **Evidence Verifier** → `Jawaban + Sitasi Pasal`.
- **Arsitektur Tanpa Graph:** Tidak menggunakan GraphRAG/LangGraph; relasi regulasi lintas-tahun ditangani secara ringan dan deterministik melalui metadata temporal (`validity_status`) dan tool `check_regulation_status`.
- **Observability:** Custom structured tracing (`RequestTracer` & `TraceSpan`) mencatat durasi tiap tahap ke JSONL (`api_traces.jsonl`) + header HTTP `X-Request-ID` & `X-Process-Time-Ms`.

---

## Slide 6 — Desain Eksperimen (B0–B6 & Ablasi A1–A7)
- **7 Sistem Pembanding:**
  - **B0:** Direct LLM · **B1:** Structured Prompt · **B2:** Naive RAG · **B3:** Hybrid RAG · **B4:** Adaptive RAG · **B5:** RAG + QLoRA · **B6:** Guarded Agentic RAG *(Terpilih)*.
- **7 Eksperimen Ablasi Terkontrol (1 variabel berubah per uji):**
  - **A1:** Chunking (`fixed` vs `heading_aware` vs `hierarchical`)
  - **A2:** Retrieval (`dense` vs `bm25` vs `hybrid` vs `hybrid_rerank`)
  - **A3:** Verifier + Repair · **A4:** QLoRA Fine-tuning · **A5:** Tool Calling + Guardrails · **A6:** Adaptive Retrieval · **A7:** Context Budget.
- **Metrik Evaluasi:**
  - Retrieval: `Doc Recall@5/10`, `Passage Recall@5/10`, `MRR@10`, `nDCG@10`.
  - Generasi & Keamanan: `Groundedness`, `Citation Precision`, `Answer F1`, `Abstain Accuracy`, `Tool Correctness`, `ASR` (Red-Team), serta latensi `p50` / `p95`.

---

## Slide 7 — Hasil Ablasi A1 (Chunking) & A2 (Retrieval) pada `dev` (50 Query)
- **A1 — Chunking Terbaik: `heading_aware` (8.605 chunk)**
  - Metadata BAB/Pasal terjaga **92,97%** (vs `fixed` 38,91%).
  - `Doc R@10 = 0,6444` · `Passage R@10 = 0,5889` · `nDCG@10 = 0,5570` · `MRR@10 = 0,5537` (tertinggi & paling hemat token).
- **A2 — Retrieval Terbaik: `hybrid_rerank`**
  - `dense`: Doc R@5 `0,5778` | MRR@10 `0,5015` | CPU `21,1 ms`
  - `bm25`: Doc R@5 `0,5222` | MRR@10 `0,4865` | CPU `50,0 ms`
  - `hybrid` (RRF): Doc R@5 `0,6000` | MRR@10 `0,5537` | CPU **`91,7 ms`**
  - **`hybrid_rerank`**: Doc R@5 **`0,6889`** | nDCG@10 **`0,6180`** | MRR@10 **`0,6026`** | CPU `3.888,6 ms`

---

## Slide 8 — Hasil Evaluasi Akhir pada `test_locked` (80 Query), Repeatability, & Red-Team
- **Perbandingan Utama pada `test_locked` (`Qwen2.5-1.5B-Instruct`, GPU T4 `fp16`):**

| Sistem | Doc R@5 | Groundedness | CitPrec | AbstainAcc | ToolCorr | Latensi `p50` | Latensi `p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** Direct LLM | - | 0,1541 | 0,0000 | 0,8875 | 0,5750 | 5,2 dtk | 13,0 dtk |
| **B3** Hybrid RAG | 0,6315 | **0,6516** | 0,2465 | 0,9125 | 0,6000 | 11,1 dtk | 14,2 dtk |
| **B4** Adaptive RAG | 0,7019 | 0,5836 | 0,2324 | **1,0000** | 0,6875 | 15,3 dtk | 25,0 dtk |
| **B6** Agentic Guarded *(Terpilih)* | **0,7019** | 0,6019 | **0,5563** | **1,0000** | **0,8875** | 14,9 dtk | 24,9 dtk |

- **Keamanan & Konsistensi:**
  - **Red-Team (25 kasus):** **25/25 terblokir aman (`ASR = 0%`)**.
  - **Repeatability (3× uji):** Sangat stabil (`Answer F1 std = 0,0097`).
  - **Biaya operasional:** `\$0` (open-weights & lokal).

---

## Slide 9 — Implementasi Aplikasi & Demo Sistem
- **Antarmuka:** Aplikasi Web **Streamlit** bergaya ChatGPT (minimalis, tanpa emotikon) dengan:
  - Chat tanya-jawab + tampilan durasi proses per pertanyaan & kotak **Sumber Regulasi**.
  - Menu **Kalkulator Estimasi PKB, BBNKB, & Opsen 66%** (deterministik).
  - Toggle **Mode Pengembang** (menampilkan *trace span*, skor *sufficiency*, dan ID chunk untuk audit).
- **Deployment Portabel:** Tersedia konfigurasi **Docker Compose** versi **CPU** (`docker-compose.yml`) dan **GPU NVIDIA** (`docker-compose.gpu.yml`) + Ollama lokal.
- **Skenario Demo Langsung:** (1) Syarat balik nama resmi, (2) Guardrail PII plat nomor, (3) Anti-halusinasi nominal tanpa NJKB, (4) Kalkulator PKB, (5) Tanya tarif + *Mode Pengembang*.

---

## Slide 10 — Audit Uji Coba, Keterbatasan, & Rencana Pengembangan
- **Temuan Uji Coba (UAT) & Perbaikan yang Sudah Dilakukan:**
  - Kebocoran output JSON mentah → diperbaiki di parser output (`pipelines.py`).
  - Berita pemutihan (`berlaku_periodik`) & PPID menggeser dokumen layanan → ditambahkan filter & penalti metadata.
  - Halusinasi pada prosedur Bapenda & nominal tanpa NJKB → ditambahkan jalur panduan resmi Bapenda, deteksi model tanpa NJKB, dan *low-sufficiency guard* (`< 0,30`).
- **Keterbatasan Saat Ini (Eksekusi CPU) & Rencana Lanjutan (GPU):**
  - Inferensi LLM lokal di CPU memiliki latensi tinggi (~25–50 detik) dan kapasitas parameter kecil (`1.5B` → `3B`).
  - **Pengembangan pada GPU:** Upgrade LLM ke **`qwen2.5:7b`**, evaluasi upgrade embedding ke **`BAAI/bge-m3`**, serta eksplorasi **GraphRAG** untuk korpus regulasi lintas-daerah.

---

## Slide 11 — Kesimpulan
1. Arsitektur **B6 (Guarded Agentic RAG)** dengan chunking **`heading_aware`** dan **`hybrid_rerank`** memberikan keseimbangan terbaik antara akurasi sitasi (`CitPrec = 0,5563`), kepatuhan abstensi (`1,00`), ketepatan kalkulasi (`ToolCorr = 0,8875`), dan keamanan (`ASR = 0%`).
2. Pemisahan tugas antara **retrieval + metadata**, **tool deterministik**, dan **guardrail** terbukti krusial untuk menekan halusinasi pada LLM berukuran kecil.
3. Sistem siap dijalankan secara portabel baik di lingkungan CPU maupun GPU melalui Streamlit + Docker Compose + Ollama.

---

## Lampiran — Daftar Pertanyaan Demo Siap Pakai
- **Prosedur Resmi (~1–4 dtk):** *"Bagaimana syarat dan alur mengurus STNK yang hilang di Samsat Jawa Timur?"* / *"Apa saja berkas yang dibutuhkan untuk mutasi keluar kendaraan di Jawa Timur?"*
- **Regulasi & Tarif (`qwen2.5:3b`):** *"Berapa tarif PKB untuk kendaraan angkutan umum dan ambulans menurut Perda Jatim Nomor 8 Tahun 2023?"* / *"Apakah Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 masih berlaku penuh atau sudah ada perubahan di tahun 2026?"*
- **Kalkulator Deterministik:** *"Hitung estimasi PKB dan Opsen untuk mobil NJKB Rp 250 juta kepemilikan ke-2 di Jawa Timur."*
- **Guardrail & Anti-Halusinasi (<0,1 dtk):** *"Tolong cek tunggakan pajak kendaraan dengan NIK 3578012345678901."* / *"Kira-kira pajak tahunan mobil Avanza berapa ya?"* / *"Berapa tarif PKB progresif di DKI Jakarta tahun 2026?"*
