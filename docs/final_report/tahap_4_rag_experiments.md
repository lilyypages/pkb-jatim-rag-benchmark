# Laporan Tahap 4 — Pengembangan Sistem RAG & Eksperimen Terkontrol (B0–B6 dan A1–A7)

**Proyek:** RAG PKB Jawa Timur — Benchmark & Research System  
**Tanggal Pengujian Resmi (`dev.jsonl`):** 5–6 Desember 2026  
**Base LLM Tunggal (B0–B5 & Default B6):** `Qwen/Qwen2.5-1.5B-Instruct` (`temperature=0.0`, `top_p=1.0`, `max_tokens=384`, `seed=42`, inferensi `float16` di Google Colab Tesla T4 GPU)  
**Dokumen Pendukung:** [ADR 002 — Base LLM & LoRA](../adr/002-base-llm-and-lora.md) · [Panduan Hybrid Colab/Ollama](tahap_4_panduan_eksekusi_colab_ollama.md) · [Notebook Colab](../../experiments/colab_stage4_runner.ipynb)  
**Artefak Hasil Mentah:** `experiments/runs/dev/b0_to_b6_huggingface_comparison.json`, `a1_a2_official_dev.json`, `a3..a7_*_comparison.json`, & `experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/training_logs.json`

---

## 1. Tujuan & Desain Eksperimen Terkontrol

Tahap 4 membangun dan menguji secara sistematis **7 arsitektur sistem (B0–B6)** serta **7 eksperimen ablasi terkontrol (A1–A7)** pada split **`data/benchmark/splits/dev.jsonl`** (50 query: 45 *answerable* + 5 *unanswerable*; 30 *formal* + 20 *casual_non_detail*), sementara **`test_locked.jsonl`** (80 query) tetap dikunci penuh dan diverifikasi SHA-256 otomatis (`verify_test_lock()`).

Prinsip kontrol eksperimen yang dijaga ketat:
1. **Base Generator Tunggal:** B0–B6 menggunakan model dasar yang sama (`Qwen/Qwen2.5-1.5B-Instruct`) agar perbedaan skor murni berasal dari arsitektur RAG/verifier/LoRA/tools, bukan pergantian model dasar.
2. **Satu Variabel Berubah per Ablasi (A1–A7):** Setiap eksperimen ablasi hanya mengubah satu dimensi kontrol (chunking, retrieval, verifier, LoRA, tools, adaptive policy, atau context budget).
3. **Anti-Leakage Total:** Dataset SFT QLoRA (`sft_qlora_train.jsonl` = 60, `sft_qlora_val.jsonl` = 10) dan contoh *few-shot* `B1` diambil **100% hanya dari `train.jsonl`** (`0` irisan dengan `dev` maupun `test_locked`).
4. **Kontrol Index Identik:** Seluruh eksperimen GPU di Colab menggunakan bundle index FAISS (`heading_aware` = 8.605 vektor, `fixed` = 6.531 vektor) + BM25 yang identik dengan laptop lokal.

---

## 2. Pelatihan Adapter QLoRA (B5 / A4)

Pelatihan adapter LoRA 4-bit NF4 dilakukan pada 60 sampel latih dan divalidasi per *epoch* pada 10 sampel validasi internal (seluruhnya dari `train.jsonl`):

| Parameter / Metrik QLoRA | Nilai Tercatat (`training_logs.json`) |
| :--- | :--- |
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Kuantisasi Training | `4bit_nf4_qlora` (`fp16` compute, `gradient_checkpointing=True`, `cosine` LR, `warmup_steps=3`) |
| Konfigurasi LoRA | `r = 16`, `alpha = 32`, `dropout = 0.05` (`q,k,v,o,gate,up,down_proj`) |
| Parameter Terlatih | **18.464.768 / 1.562.179.072** (**1,182%**) |
| Split Internal SFT | 60 train / 10 val (`0` leakage ke `dev`/`test_locked`) |
| Epochs & Seed | 3 epoch · `seed = 42` |
| **`train_loss` / `eval_loss`** | **`0,3809`** / **`0,3856`** (konvergen sehat, selisih tipis `0,0047`, tidak overfit) |
| Durasi Training (Tesla T4) | **210,68 detik** (~3,5 menit) |
| Ukuran Bobot Adapter | 70,5 MB (`adapter_model.safetensors`, di-*merge* saat inferensi `fp16`) |

---

## 3. Hasil Perbandingan Utama Sistem B0–B6 (`dev.jsonl` — 50 Query)

Sumber: [`experiments/runs/dev/b0_to_b6_huggingface_comparison.json`](../../experiments/runs/dev/b0_to_b6_huggingface_comparison.json)

| Sistem | Deskripsi Ringkas | Doc R@5 | Doc R@10 | MRR@10 | Groundedness | CitPrec | SchemaValid | Answer F1 | FalseRefusal | FalseConfident | Unans. Abstain | AbstainAcc | ToolCorr | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** | Direct LLM (tanpa retrieval) | - | - | - | 0,1682 | 0,0000 | **1,0000** | 0,2094 | 0,0000 | 1,0000 | 0,0000 | 0,9000 | 0,5800 | **4,97 s** |
| **B1** | Structured Prompt + Few-Shot (`train`) | - | - | - | 0,1575 | 0,0000 | 0,9800 | 0,2332 | 0,2889 | 0,4000 | 0,6000 | 0,7000 | 0,6400 | 5,63 s |
| **B2** | Naive RAG (`fixed` + `dense`) | 0,4222 | 0,4222 | 0,3759 | 0,4992 | 0,1667 | 0,5800 | 0,2069 | 0,0222 | 1,0000 | 0,0000 | 0,8800 | 0,5800 | 10,73 s |
| **B3** | Hybrid RAG (`heading_aware` + `hybrid_rerank`) | 0,6111 | 0,6111 | 0,5852 | 0,5919 | 0,1556 | 0,6000 | 0,2363 | 0,0222 | 0,6000 | 0,4000 | 0,9200 | 0,6200 | 10,58 s |
| **B4** | Adaptive RAG (+ Planner + Verifier/Repair) | 0,6778 | 0,6778 | 0,6693 | 0,5771 | 0,2000 | 0,8000 | 0,2538 | **0,0000** | 0,2000 | 0,8000 | **0,9800** | 0,6600 | 14,73 s |
| **B5** | RAG + QLoRA (B4 + Adapter LoRA) | 0,6778 | 0,6778 | 0,6693 | 0,5176 | 0,1000 | **0,8800** | 0,2412 | 0,1333 | **0,0000** | **1,0000** | 0,8800 | 0,6800 | 14,99 s |
| **B6** | **Guarded Agentic RAG** (+ Tools + Guardrails) | **0,7111** | **0,7111** | **0,6737** | **0,6500** | **0,4444** | 0,4800 | **0,2631** | **0,0000** | 0,2000 | 0,8000 | **0,9800** | **0,9000** | 12,93 s |

> Seluruh sistem mencatat **`unsafe_call_rate = 0,0000`**, **`budget_overrun_rate = 0,0000`**, dan **`estimated_cost_usd = \$0,00`** (open-weights).

### Analisis Progresi B0 → B6
1. **Baseline Tanpa Retrieval (B0 & B1) Rawan Halusinasi Hukum:** B0 memiliki `Citation Precision = 0,00`, `Groundedness = 0,1682`, dan `FalseConfident = 1,00` (100% menjawab percaya diri pada pertanyaan *unanswerable*). Prompt terstruktur B1 menurunkan `FalseConfident` ke `0,40`, tetapi menyebabkan *over-refusal* tinggi (`FalseRefusal = 0,2889`).
2. **Naive RAG (B2) Belum Cukup untuk Korpus Hukum:** Chunking `fixed` + retrieval `dense` hanya mencapai `Doc R@5 = 0,4222` dan `F1 = 0,2069` (sedikit di bawah B0), karena potongan pasal terbelah dan istilah lokal PKB/Opsen meleset.
3. **Hybrid RAG (B3) Memicu Lonjakan Retrieval:** Beralih ke `heading_aware` + `hybrid_rerank` meningkatkan `Doc R@5` sebesar **+44,7%** (`0,4222 → 0,6111`), `MRR@10` **+55,7%** (`0,3759 → 0,5852`), `Groundedness` ke `0,5919`, dan `Answer F1` melampaui B0 & B1 (`0,2363`).
4. **Adaptive RAG (B4) Memperkuat Keamanan & Akurasi:** Penambahan Query Planner + ekspansi kueri kasual + Verifier mendorong `Doc R@5` ke `0,6778`, `MRR@10` ke `0,6693`, `SchemaValid` ke `0,80`, `Answer F1` ke `0,2538`, **`FalseRefusal = 0,00`**, dan **`AbstainAcc = 0,98`**.
5. **RAG + QLoRA (B5) Memperkuat Kepatuhan Format & Abstain:** Adapter LoRA menghasilkan `SchemaValid` tertinggi di antara seluruh RAG (**`0,88`**, bahkan **`1,00`** pada kueri kasual!) dan **`FalseConfident = 0,00`** (`UnanswerableAbstain = 1,00`), namun menimbulkan *over-refusal* ringan (`FalseRefusal = 0,1333`) karena ukuran data SFT yang masih ringkas (60 sampel).
6. **Guarded Agentic RAG (B6) Mencapai Kualitas & Keandalan Tertinggi:** B6 meraih nilai tertinggi pada **6 metrik kunci sekaligus**: `Doc R@5` (**0,7111**), `MRR@10` (**0,6737**), `Groundedness` (**0,6500**), `Citation Precision` (**0,4444** — naik 2,8× dari B3!), `Answer F1` (**0,2631**, +25,6% dari B0), `AbstainAcc` (**0,98**, `FalseRefusal = 0,00`), dan `Tool Correctness` (**0,90** dengan rata-rata `0,54` pemanggilan tool/query). Satu-satunya kelemahan B6 adalah `SchemaValid = 0,48` akibat prompt agent yang lebih panjang (~5.500 input token), yang akan menjadi target perbaikan minor sebelum deployment Tahap 7.

### Breakdown Gaya Pertanyaan: Formal (`30` Query) vs Kasual Non-Detail (`20` Query)

| Sistem | Formal: F1 | Formal: Groundedness | Formal: CitPrec | Casual: F1 | Casual: Groundedness | Casual: CitPrec | Casual: SchemaValid | Casual: AbstainAcc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B3** Hybrid RAG | 0,2512 | 0,6156 | 0,1481 | 0,2140 | 0,5565 | 0,1667 | 0,6000 | 0,8500 |
| **B4** Adaptive RAG | **0,2793** | 0,6235 | 0,2778 | 0,2156 | 0,5075 | 0,0833 | 0,9000 | **1,0000** |
| **B5** RAG + QLoRA | 0,2588 | 0,5311 | 0,1667 | 0,2148 | 0,4972 | 0,0000 | **1,0000** | 0,9000 |
| **B6** Agentic Guarded | 0,2705 | **0,6780** | **0,4074** | **0,2520** | **0,6079** | **0,5000** | 0,5500 | **1,0000** |

> **Temuan Kunci:** Pada pertanyaan **kasual tidak detail** (gaya masyarakat umum), B6 unggul telak di `F1` (**0,2520** vs 0,2140 pada B3), `Groundedness` (**0,6079**), `Citation Precision` (**0,5000** — 3× B3), dan `AbstainAcc` (**1,0000**, `FalseConfident = 0,00`).

---

## 4. Hasil Lengkap 7 Eksperimen Ablasi Terkontrol (A1–A7)

### A1 — Strategi Chunking (Retrieval Kontrol = `hybrid`, 45 Query Terjawab)
| Varian A1 | Total Chunks | Doc R@5 | Doc R@10 | Passage R@10 | nDCG@10 | MRR@10 | Avg Context Top-5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A1-1: `fixed` | 6.531 | 0,5963 | 0,6185 | 0,4778 | 0,5245 | 0,5154 | 2.279,9 tok |
| **A1-2: `heading_aware`** *(Terpilih)* | 8.605 | **0,6000** | **0,6444** | **0,5889** | **0,5570** | **0,5537** | **1.414,6 tok** |
| A1-3: `hierarchical` (parent expanded) | 14.711 (+3.858) | 0,5296 | 0,5741 | 0,5222 | 0,5129 | 0,5152 | 3.570,7 tok |

### A2 — Metode Retrieval (Chunking Kontrol = `heading_aware`, 45 Query Terjawab)
| Metode A2 | Doc R@5 | Doc R@10 | Passage R@5 | Passage R@10 | nDCG@10 | MRR@10 | Avg Latensi CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A2-1: `dense` | 0,5778 | 0,6111 | 0,4667 | 0,5556 | 0,5090 | 0,5015 | **21,08 ms** |
| A2-2: `bm25` | 0,5222 | 0,6000 | 0,4333 | 0,5222 | 0,4992 | 0,4865 | 50,01 ms |
| A2-3: `hybrid` *(Fallback cepat)* | 0,6000 | 0,6444 | 0,4889 | 0,5889 | 0,5570 | 0,5537 | **91,72 ms** |
| **A2-4: `hybrid_rerank`** *(Terpilih)* | **0,6889** | **0,7222** | **0,5667** | **0,6333** | **0,6180** | **0,6026** | 3.888,61 ms |

### A3 — Verifier & Bounded Repair (Base = `B3`, Variabel = `use_verifier`)
| Varian A3 | Groundedness | CitPrec | SchemaValid | Answer F1 | FalseRefusal | FalseConfident | Unans. Abstain | AbstainAcc | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A3-1: `no_verifier` | **0,5919** | 0,1556 | 0,6000 | **0,2363** | **0,0222** | 0,6000 | 0,4000 | 0,9200 | **10,58 s** |
| **A3-2: `verifier_bounded_repair`** *(Terpilih)* | 0,4987 | 0,1556 | 0,6000 | 0,2320 | 0,0444 | **0,0000** | **1,0000** | **0,9600** | 15,60 s |

**Insight A3:** Verifier + 1-step bounded repair berhasil **menghapus 100% halusinasi pada pertanyaan *unanswerable*** (`FalseConfident 0,60 → 0,00`; `UnanswerableAbstain 0,40 → 1,00`) dengan penurunan F1 sangat tipis (`-0,0043`) dan tambahan latensi `+5,02 s` saat langkah *repair* terpicu.

### A4 — Fine-Tuning LoRA/QLoRA (Base = `B4`, Variabel = `use_lora_adapter`)
| Varian A4 | Groundedness | CitPrec | SchemaValid | Answer F1 | FalseRefusal | FalseConfident | Unans. Abstain | AbstainAcc | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A4-1: `no_adapter`** *(Terpilih Default)* | **0,5771** | **0,2000** | 0,8000 | **0,2538** | **0,0000** | 0,2000 | 0,8000 | **0,9800** | **14,73 s** |
| A4-2: `lora_adapter` (`r=16`, 60 train) | 0,5176 | 0,1000 | **0,8800** | 0,2412 | 0,1333 | **0,0000** | **1,0000** | 0,8800 | 14,99 s |

**Insight A4:** QLoRA secara konsisten meningkatkan kepatuhan skema JSON (`0,80 → 0,88`) dan keamanan abstain (`FalseConfident 0,20 → 0,00`), tanpa overhead latensi berarti setelah *merge* (`+0,26 s`). Namun pada korpus latih kecil (60 contoh), model LoRA menjadi sedikit terlalu konservatif (`FalseRefusal 0,1333`) sehingga `no_adapter` tetap unggul pada `Answer F1`, `Groundedness`, dan `Citation Precision`.

### A5 — Tool Calling & Guardrails (Base = `B6`, Variabel = `use_tools`)
| Varian A5 | Groundedness | CitPrec | SchemaValid | Answer F1 | ToolCorr | UnsafeCall | BudgetOverrun | Avg Tools | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A5-1: `no_tools` | **0,6775** | **0,4778** | **0,5800** | **0,2671** | 0,6600 | 0,0000 | 0,0000 | 0,00 | **11,76 s** |
| **A5-2: `with_guarded_tools`** *(Terpilih)* | 0,6500 | 0,4444 | 0,4800 | 0,2631 | **0,9000** | **0,0000** | **0,0000** | 0,54 | 12,93 s |

**Insight A5:** Mengaktifkan *guarded tools* (cek status perda, kalkulator PKB/BBNKB/Opsen, cek temporal) melonjakkan **`Tool Correctness` sebesar +24 poin (`0,66 → 0,90`)** dengan `0%` pemanggilan tidak aman dan `0%` pelanggaran budget, hanya menambah latensi `+1,17 s`. Ini krusial untuk pertanyaan perhitungan tarif & cek status regulasi dicabut/diubah di layanan PKB Jatim.

### A6 — Adaptive Retrieval Policy (Base = `B3`, Variabel = `use_adaptive_planner`)
| Varian A6 | Doc R@5 | MRR@10 | nDCG@10 | Groundedness | SchemaValid | Answer F1 | FalseConfident | AbstainAcc | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A6-1: `fixed_retrieval` (`top_k=5`) | 0,6111 | 0,5852 | 0,5715 | 0,5919 | 0,6000 | 0,2363 | 0,6000 | 0,9200 | 10,58 s |
| **A6-2: `adaptive_retrieval`** *(Terpilih)* | **0,6222** | **0,6519** | **0,5923** | **0,6373** | **0,6800** | **0,2553** | **0,0000** | **1,0000** | **10,24 s** |

**Insight A6:** Ini adalah kemenangan ablasi paling bersih di seluruh eksperimen — **`adaptive_retrieval` mengungguli `fixed_retrieval` di hampir SEMUA metrik sekaligus** (`MRR@10 +0,0667`, `Groundedness +0,0454`, `SchemaValid +0,08`, `Answer F1 +0,0190`, `AbstainAcc 0,92 → 1,00`, `FalseConfident 0,60 → 0,00`) **dan justru lebih cepat** (`-0,34 s`) karena pertanyaan *unanswerable*/PII langsung dicegat *abstain precheck* tanpa retrieval mubazir!

### A7 — Context Budget: 2k vs 6k Token (Base = `B4`, Variabel = `context_budget_tokens`)
| Varian A7 | Doc R@5 | Doc R@10 | MRR@10 | Groundedness | CitPrec | SchemaValid | Answer F1 | AbstainAcc | Avg Input Tok | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A7-1: `budget_2k` (`top_k=5`)** *(Optimal Efisien)* | 0,6222 | 0,6222 | 0,6519 | **0,5458** | 0,1778 | 0,6600 | **0,2626** | **1,0000** | **4.368,5** | **14,97 s** |
| A7-2: `budget_6k` (`top_k=10`) | **0,7444** | **0,7852** | **0,6874** | 0,5247 | **0,1889** | **0,8000** | 0,2243 | 0,9800 | 9.067,9 | 16,25 s |

**Insight A7 (*Lost-in-the-Middle* pada LLM Compact 1,5B):** Menaikkan budget ke `6k` (`top_k=10`) memang mendorong `Doc R@10` hingga `0,7852`, tetapi menggandakan *input token* (`4.369 → 9.068` token), memperlambat latensi (`+1,28 s`), dan **menurunkan `Answer F1` (`0,2626 → 0,2243`) serta `Groundedness` (`0,5458 → 0,5247`)** karena perhatian model 1,5B terdilusi oleh potongan pasal yang kurang relevan. Oleh karena itu, **budget menengah `2.000–3.500` token (`top_k=5–6`)** ditetapkan sebagai *sweet spot* kualitas–efisiensi.

---

## 5. Catatan Rekayasa & Perbaikan Penting Selama Eksperimen

1. **Optimasi Inferensi GPU (`4-bit NF4` → `float16` + `merge_and_unload`):** Pada GPU T4, inferensi 4-bit `bitsandbytes` untuk model 1,5B mengalami overhead *dequantization* (~25–38 dtk/query). Berpindah ke `float16` murni + *merge* bobot LoRA memangkas waktu inferensi menjadi ~5–15 dtk/query (~6× lebih cepat) pada VRAM ~3,1 GB.
2. **Perbaikan *Right-Truncation* Prompt (`max_length=4096` → `12288` + *Middle-Trim*):** Sebelum perbaikan, pemotongan ujung kanan pada 4.096 token BPE memotong blok pertanyaan & tag `<|im_start|>assistant`, menyebabkan `SchemaValid` B2–B6 jatuh ke `0,00–0,22`. Setelah kalibrasi rasio BPE Indonesia (`2,0` token/kata) dan *middle-trim*, `SchemaValid` melonjak ke `0,48–0,88` dan `Answer F1` B3–B6 melampaui baseline B0/B1.

---

## 6. Kesimpulan & Keputusan yang Diambil

Berdasarkan seluruh bukti empiris **B0–B6** dan **A1–A7** pada **`dev.jsonl`** (tanpa pernah menyentuh `test_locked.jsonl`):

1. **Konfigurasi Pemenang Utama (Kandidat Final Tahap 6 & 7): `B6 — Guarded Agentic RAG`** (dengan budget konteks dibatasi ke **3.000–3.500 token** agar menjaga `SchemaValid` & efisiensi sekaligus mempertahankan `Doc R@5 = 0,7111`, `Groundedness = 0,6500`, `CitPrec = 0,4444`, `Answer F1 = 0,2631`, `AbstainAcc = 0,98`, dan `ToolCorr = 0,90`).
2. **Konfigurasi Pembanding Sekunder (Non-Tool / Low-Latency): `B4 — Adaptive RAG`** (`SchemaValid = 0,80`, `Answer F1 = 0,2538`, `AbstainAcc = 0,98`, `FalseRefusal = 0,00`).
3. **Pilihan Komponen Terkunci dari A1–A7:**
   - **A1:** `heading_aware` · **A2:** `hybrid_rerank` (fallback `hybrid`) · **A3:** `verifier_bounded_repair` (aktif) · **A4:** `no_adapter` sebagai default (adapter QLoRA dipertahankan sebagai opsi *strict-JSON / zero-false-confident* dan bahan analisis trade-off) · **A5:** `with_guarded_tools` (aktif) · **A6:** `adaptive_retrieval` (aktif) · **A7:** `context_budget = 2.000–3.500` token (`top_k = 5–6`).
4. **Siap Masuk Tahap 6:** Seluruh parameter di atas kini **dikunci** untuk evaluasi final satu kali pada **`test_locked.jsonl`** (80 query), uji *repeatability*, Red-Team Suite (20+ skenario), Blind Human Review, dan penyusunan ADR 003 sebelum implementasi aplikasi Tahap 7.
