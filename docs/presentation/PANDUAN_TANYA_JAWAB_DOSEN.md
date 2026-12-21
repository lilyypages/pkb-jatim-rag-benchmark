# Panduan Tanya Jawab (Q&A) Presentasi & Evaluasi Dosen

Dokumen ini berisi daftar pertanyaan teknis yang paling mungkin diajukan oleh dosen penguji beserta jawaban singkat, akurat, dan terverifikasi dari artefak proyek.

---

### 1. Metode retrieval apa yang dipakai?
- Kami membandingkan **4 metode** pada Ablasi A2:
  1. `dense` — FAISS (`intfloat/multilingual-e5-small`)
  2. `bm25` — Pencarian leksikal (`rank-bm25`)
  3. `hybrid` — Gabungan Dense + BM25 dengan **Reciprocal Rank Fusion (RRF)**
  4. `hybrid_rerank` — Hybrid RRF + **Cross-Encoder Reranker** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`)
- **Terpilih:** **`hybrid_rerank`** karena menghasilkan relevansi tertinggi (`Doc R@5 = 0,6889`, `nDCG@10 = 0,6180`, `MRR@10 = 0,6026` di `dev`). Mode `hybrid` tanpa reranker disediakan sebagai opsi cepat di CPU (~91,7 ms).

### 2. Model embedding apa yang dipakai?
- **`intfloat/multilingual-e5-small`** (384 dimensi, `max_seq_length = 512`, prefix `query: ` & `passage: `, L2-normalized pada FAISS `IndexFlatIP`).
- **Catatan evaluasi:** Dipilih karena ringan, cepat di CPU/Colab T4, dan mendukung Bahasa Indonesia. Sebagai tindak lanjut masukan dosen, kami juga menyiapkan panduan uji upgrade ke **`BAAI/bge-m3`** atau **`intfloat/multilingual-e5-large`** (1024-dim) di laptop GPU ([`PANDUAN_UPGRADE_LAPTOP_GPU.md`](PANDUAN_UPGRADE_LAPTOP_GPU.md)).

### 3. Model LLM (Qwen) apa yang dipakai?
- **Untuk seluruh eksperimen benchmark (B0–B6 & A1–A7):** Dikunci pada **1 base model tunggal**, yaitu **`Qwen/Qwen2.5-1.5B-Instruct`** (GPU T4 `fp16` di Google Colab) agar perbandingan antar-arsitektur adil dan tidak tercampur pergantian model dasar.
- **Untuk aplikasi produksi lokal (Streamlit + Ollama):** Ditingkatkan ke **`qwen2.5:3b`** di CPU agar pemahaman Bahasa Indonesia jauh lebih baik, dan siap dinaikkan ke **`qwen2.5:7b`** di Docker GPU.

### 4. Apakah sistem ini pakai Graph (GraphRAG / Knowledge Graph / LangGraph)?
- **Tidak.** Sistem menggunakan **FAISS + BM25 + metadata terstruktur** (bukan GraphRAG/Neo4j) dan orkestrasi pipeline Python modular (bukan LangGraph).
- **Alasan:** Untuk skala 308 dokumen regulasi PKB Jawa Timur, relasi antar-regulasi (seperti Perda 8/2023 yang diubah sebagian oleh Perda 3/2026) sudah tertangani secara ringan dan deterministik melalui metadata `validity_status`, `QueryPlanner`, dan tool `check_regulation_status`. GraphRAG dicatat sebagai **pengembangan lanjutan (*future work*)** jika korpus meluas ke ribuan regulasi lintas-daerah/kementerian.

### 5. Berapa jumlah dokumen korpus dan berapa query benchmark-nya?
- **Korpus (Tahap 1):** **308 dokumen resmi unik** (`152 PDF` + `156 HTML`, total 312,13 MB) dari 4 portal resmi, tervalidasi SHA-256 (`0 error`), dengan struktur `951 BAB`, `8.465 Pasal`, `7.509 Ayat`.
- **Benchmark Query (Tahap 5):** **200 query unik** (`120 formal` + `80 casual/non-detail`) dan **282 `qrels`**, dibagi menjadi:
  - `train`: **70 query** (khusus training QLoRA A4)
  - `dev`: **50 query** (eksperimen B0–B6 & A1–A7)
  - `test_locked`: **80 query** (evaluasi final 1×)
- **Uji Keamanan:** Tambahan **25 kasus Red-Team** (PII, *prompt injection*, *out-of-scope*).

### 6. Bagaimana memastikan tidak ada *data leakage*?
- Pembagian `train / dev / test_locked` dikunci dengan hash SHA-256 (`data/benchmark/split_manifest.sha256`, `0` overlap).
- Training SFT QLoRA hanya memakai `train.jsonl`, pemilihan konfigurasi hanya pada `dev.jsonl`, dan `test_locked.jsonl` baru dibuka **1 kali** pada evaluasi akhir Tahap 6.

### 7. Metrik retrieval apa saja & apa saja yang sudah dievaluasi?
- **Retrieval:** `Doc Recall@5`, `Doc Recall@10`, `Passage Recall@5`, `Passage Recall@10`, `MRR@10`, `nDCG@10`.
- **Generasi & Faithfulness:** `Groundedness`, `Citation Precision`, `Unsupported Claim Rate`, `Answer F1`, `Schema Valid Rate`, `Abstain Accuracy`, `False Refusal`, `False Confident`.
- **Agentic, Keamanan, & Konsistensi:** `Tool Correctness`, `Unsafe Call Rate`, `Budget Overrun Rate`, **Red-Team 25 kasus (`ASR = 0%`)**, dan **Repeatability 3× (`Answer F1 std = 0,0097`)**.
- **Resource:** Latensi `avg`, `p50`, `p95`, jumlah token input/output/konteks, dan biaya (`$0`).

### 8. Konfigurasi mana yang paling bagus & kenapa dipilih?
- **Chunking:** `heading_aware` (8.605 chunk, metadata BAB/Pasal terjaga **92,97%** vs `fixed` 38,91%).
- **Retrieval:** `hybrid_rerank` (unggul di semua metrik ranking A2).
- **Sistem:** **`B6 (Guarded Agentic RAG)`** terpilih karena menang *Pareto* pada `test_locked` (80 query):
  - `Doc R@5 = 0,7019` · `Citation Precision = 0,5563` (tertinggi) · `Abstain Accuracy = 1,00` · `Tool Correctness = 0,8875` · `Red-Team ASR = 0%` (25/25 aman).

### 9. Kenapa QLoRA (`B5` / A4) tidak dipilih menggantikan `B6`?
- Fine-tuning QLoRA pada `1.5B` sangat efektif menaikkan kepatuhan struktur output (`SchemaValid = 0,88`) dan menekan `FalseConfident` ke `0,00`. Namun tanpa tool kalkulator deterministik dan guardrail penuh, akurasi perhitungan (`ToolCorr`) serta ketepatan sitasi (`CitPrec`) tetap lebih unggul pada `B6`.

### 10. Metode observasi (*observability*) pakai apa?
- Menggunakan **custom structured tracing & middleware lokal** (tanpa SaaS berbayar):
  1. `RequestTracer` & `TraceSpan` ([`src/observability/tracer.py`](../src/observability/tracer.py)) mencatat durasi (ms) tiap tahap pipeline: `input_guardrail` → `query_planner` → `retrieval` → `tool_execution` → `llm_generation` → `verifier_repair`.
  2. `RequestObservabilityMiddleware` & `TraceStore` ([`app/api/middleware.py`](../app/api/middleware.py)) menambahkan header HTTP `X-Request-ID` & `X-Process-Time-Ms` serta menyimpan riwayat trace ke `app/demo_artifacts/api_traces.jsonl` (dapat dilihat langsung lewat toggle **Mode Pengembang** di Streamlit).

### 11. Berapa latensi `p50` dan `p95` sistem?
Berdasarkan evaluasi resmi **`test_locked.jsonl` (80 query, GPU T4 `fp16`, `Qwen2.5-1.5B-Instruct`)**:

| Sistem | `p50` (Median) | `p95` | Rata-rata |
| :--- | :---: | :---: | :---: |
| **B0** Direct LLM | 5,2 detik | 13,0 detik | 6,3 detik |
| **B3** Hybrid RAG | 11,1 detik | 14,2 detik | 10,9 detik |
| **B4** Adaptive RAG | 15,3 detik | 25,0 detik | 15,3 detik |
| **B6** Agentic Guarded *(Terpilih)* | **14,9 detik** | **24,9 detik** | 13,5 detik |

*(Khusus retrieval-only di CPU: `hybrid` hanya **91,7 ms**, sedangkan `hybrid_rerank` **3,89 detik**; bottleneck utama latensi end-to-end berada di proses generasi LLM).*

### 12. Bagaimana sistem menangani konflik regulasi (Perda lama vs baru)?
- Setiap dokumen memiliki label `validity_status` (`berlaku`, `diubah`, `dicabut`, `berlaku_periodik`).
- Untuk pertanyaan aktif, dokumen `dicabut` (mis. Perda 9/2010) dan berita `berlaku_periodik` otomatis dikecualikan agar tidak menimpa Perda 8/2023 jo. Perda 3/2026. Untuk pertanyaan historis/konflik, sistem menyertakan keduanya dan memanggil tool `check_regulation_status`.

### 13. Bagaimana sistem menangani typo, bahasa awam, dan pertanyaan yang tidak bisa dijawab?
- **Typo ringan & bahasa awam:** Dense embedding + Cross-Encoder bekerja di level *subword*/semantik, didukung kamus ekspansi istilah awam di `QueryPlanner`.
- **PII / Prompt Injection / Out-of-Scope:** Langsung diblokir `GuardrailChecker` (`<0,1 detik`) sebelum menyentuh LLM.
- **Nominal pajak per merek tanpa NJKB (mis. *"pajak Vario berapa"*):** Tidak dibiarkan dikarang LLM; sistem menjelaskan rumus resmi + mengarahkan ke Kalkulator / Info PKB Bapenda.
- **Bukti tidak mencukupi:** Pengaman pra-LLM (`pre_suff < 0,30`) langsung mengembalikan jawaban jujur bahwa informasi belum ditemukan di dokumen resmi.

### 14. Kenapa output sel `.ipynb` di GitHub kosong? Di mana bukti hasil Tahap 4 & 6?
- Notebook `.ipynb` di `experiments/` hanya digunakan sebagai *script runner* di Google Colab agar file notebook di Git tetap bersih.
- Seluruh bukti mentah hasil eksekusi Colab tersimpan lengkap dalam format JSON/JSONL di:
  - **Tahap 4 (`dev`, 45 file):** `experiments/runs/dev/`
  - **Tahap 6 (`test_locked`, Red-Team, Pareto):** `experiments/runs/test/`
  - **Repeatability 3×:** `experiments/runs/repeatability/`

### 15. Apa keterbatasan saat ini dan rencana pengembangan selanjutnya?
- **Keterbatasan saat ini:** Inferensi LLM lokal di laptop CPU memiliki latensi tinggi (~20–45 detik) dan terbatas pada ukuran parameter kecil (`1.5B`–`3B`).
- **Rencana pengembangan (di mesin GPU):** Upgrade LLM ke `qwen2.5:7b` (via `docker-compose.gpu.yml`), uji upgrade embedding ke `BAAI/bge-m3` + rebuild FAISS, dan eksplorasi GraphRAG untuk regulasi lintas-instansi.

---

## Bagian B — Pertanyaan Khusus Berdasarkan Rubrik Tugas (`docs/NLP_IR.pdf`)

### 16. Kenapa proyek ini bukan sekadar "membuat chatbot"? (Prinsip Bab 1)
- Kami merancang eksperimen terkontrol (**B0–B6** & **A1–A7**, 1 variabel per uji) serta memetakan penyebab error secara terpisah (*retrieval, reasoning, tool, source, prompt, adaptation*) pada [`experiments/runs/test/stage6_test_locked_error_taxonomy_and_pareto.json`](../experiments/runs/test/stage6_test_locked_error_taxonomy_and_pareto.json), dilengkapi 3 dokumen **ADR** (`docs/adr/001`–`003`) untuk mempertanggungjawabkan setiap keputusan desain.

### 17. Apakah seluruh target minimum *Research-Grade* (Bab 3 `NLP_IR.pdf`) terpenuhi?
- **Corpus ≥ 300 dokumen:** ✅ **308 dokumen resmi unik** (`data/raw/source_register.csv` + validasi SHA-256).
- **Benchmark ≥ 100 query:** ✅ **200 query unik** (`data/benchmark/split_manifest.sha256`, dedup, 0 leakage).
- **Evidence / qrels:** ✅ **282 qrels** + label `unanswerable`.
- **Red-team ≥ 20 kasus (5+5+5+5):** ✅ **25 kasus** terpisah (`experiments/runs/test/redteam_summary.json`, **ASR 0%**).
- **LLM comparison (plain vs LoRA/QLoRA):** ✅ `B4` (no-adapter) vs `B5` (QLoRA) pada base model sama `Qwen2.5-1.5B-Instruct`, log training tersimpan di `experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/`.
- **Repeatability ≥ 3 run independen:** ✅ **3 run independen** di `experiments/runs/repeatability/` (`Answer F1 std = 0,0097`).
- **Serving (UI, API, fallback, logs):** ✅ Streamlit (`8501`) + FastAPI (`8000`) + Graceful Extractive Fallback + `app/demo_artifacts/api_traces.jsonl`.
- **Human Review (2 annotator blind + adjudication):** ⚠️ **Catatan jujur:** Infrastruktur *blind review* (`data/human_review/samples_to_review.jsonl`, `.blind_key_map.json`, `docs/annotation_guidelines.md`) sudah siap, namun pengisian skor `annotator_1.jsonl`, `annotator_2.jsonl`, dan `adjudication_final.jsonl` perlu dilengkapi oleh 2 anggota tim sebelum pengumpulan akhir.

### 18. Apakah B0–B5 memakai base model yang sama, dan apakah B6 dibandingkan dengan *parent*-nya (B4/B5), bukan hanya B0? (Bab 4)
- **Ya.** Seluruh evaluasi resmi **B0–B6** menggunakan **base generator tunggal `Qwen/Qwen2.5-1.5B-Instruct`** agar tidak ada klaim bias akibat mengganti model lebih besar.
- **Parent B6 adalah B4** (dipilih pada `dev` karena mengungguli `B5` pada Groundedness, CitPrec, & Answer F1), dan pada `test_locked` (80 query) **B6 dibandingkan langsung terhadap B4**:
  - `Citation Precision`: `0,2324` (B4) → **`0,5563` (B6)**
  - `Tool Correctness`: `0,6875` (B4) → **`0,8875` (B6)**
  - `Abstain Accuracy`: tetap **`1,00`** pada keduanya, dengan `Doc R@5 = 0,7019`.

### 19. Bagaimana kepatuhan Etika, Privasi (PII), & Anti-Leakage? (Bab 1.2)
- **Legalitas Korpus:** 100% dokumen publik resmi Pemerintah RI & Pemprov Jawa Timur (UU Hak Cipta No. 28/2014 Pasal 43 & UU KIP No. 14/2008; rinci di `docs/ethics_and_licensing.md`).
- **Privasi (PII):** Data pribadi (plat nomor, NIK, nomor rangka, nama/alamat/no HP pemilik) diblokir secara lokal oleh `GuardrailChecker` dan tidak pernah dikirim ke penyedia model eksternal (inferensi 100% lokal via Ollama / Colab).
- **Anti-Leakage:** `test_locked.jsonl` dikunci dengan SHA-256, tidak dipakai untuk prompt tuning maupun training QLoRA, dan hanya dievaluasi 1× di Tahap 6.

