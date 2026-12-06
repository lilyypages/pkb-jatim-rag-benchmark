# RAG PKB Jawa Timur — Benchmark & Research System

Repositori riset, benchmark, dan pengembangan sistem **Retrieval-Augmented Generation (RAG)** untuk regulasi dan layanan **Pajak Kendaraan Bermotor (PKB) Provinsi Jawa Timur**, mencakup perbandingan sistematis **B0–B6** dan eksperimen ablasi terkontrol **A1–A7**.

---

## 1. Status 7 Tahapan Penelitian & Keputusan Terpilih

> 📄 **Laporan Akhir Lengkap (BAB 1 – BAB 6):** **[LAPORAN_AKHIR.md](LAPORAN_AKHIR.md)** · Indeks laporan rinci per tahap: **[docs/final_report/README.md](docs/final_report/README.md)**.

| Tahap | Fokus | Status | Keputusan / Hasil Utama | Laporan & Artefak |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **Corpus Collection** | ✅ Selesai | **308 dokumen resmi unik** (`152 PDF` + `156 HTML`, 312,13 MB) dari 4 portal terbuka, valid SHA-256 (`0 error`), lengkap dengan label status keberlakuan | [Laporan Tahap 1](docs/final_report/tahap_1_corpus_collection.md) · [source_register.csv](data/raw/source_register.csv) |
| **2** | **Document Processing & A1** | ✅ Selesai | **308/308 dokumen** terekstrak (`951 BAB`, `8.465 Pasal`, `7.509 Ayat`); 3 versi chunking A1 dibangun → **`heading_aware` terpilih** untuk B3–B6 | [Laporan Tahap 2](docs/final_report/tahap_2_document_processing_a1.md) · [chunking_a1.yaml](configs/chunking_a1.yaml) |
| **3** | **Embedding, Vector DB, & A2** | ✅ Selesai | `intfloat/multilingual-e5-small` (384-dim) + **FAISS** + **BM25** + **Cross-Encoder** (29.847 vektor) → **`hybrid_rerank` terpilih** (`hybrid` fallback cepat) | [Laporan Tahap 3](docs/final_report/tahap_3_embedding_and_vectordb.md) · [ADR 001](docs/adr/001-embedding-and-vectordb.md) |
| **4** | **RAG Dev & Experiments (B0–B6, A3–A7)** | ✅ Selesai | Seluruh **B0–B6**, **A1–A7**, & QLoRA (`Qwen2.5-1.5B-Instruct`) selesai di `dev.jsonl` → **B6 Guarded Agentic RAG terpilih** (`DocR@5=0,7111`, `Groundedness=0,6500`, `CitPrec=0,4444`, `F1=0,2631`, `AbstainAcc=0,98`, `ToolCorr=0,90`) | [Laporan Tahap 4](docs/final_report/tahap_4_rag_experiments.md) · [Panduan Hybrid](docs/final_report/tahap_4_panduan_eksekusi_colab_ollama.md) · [ADR 002](docs/adr/002-base-llm-and-lora.md) |
| **5** | **Benchmark Preparation** | ✅ Selesai | **200 query unik** (`120 formal` + `80 casual_non_detail`), **282 `qrels`**, split `train=70 / dev=50 / test_locked=80`, kunci SHA-256 & `0` leakage | [Laporan Tahap 5](docs/final_report/tahap_5_benchmark_preparation.md) · [queries_all.jsonl](data/benchmark/queries_all.jsonl) · [split_manifest.sha256](data/benchmark/split_manifest.sha256) |
| **6** | **Evaluation, Repeatability, & Red-Team** | ✅ Selesai | Evaluasi 1× `test_locked.jsonl` (80 Q): **B6 menang Pareto** (`Quality=0,6344`, `CitPrec=0,5563`, `AbstainAcc=1,00`, `ToolCorr=0,8875`), **Red-Team 25/25 (ASR 0%)**, **Repeatability 3×** (`F1 std=0,0097`) | [Laporan Tahap 6](docs/final_report/tahap_6_evaluation_and_analysis.md) · [ADR 003](docs/adr/003-final-config-selection.md) · [redteam_summary.json](experiments/runs/test/redteam_summary.json) |
| **7** | **Application & Deployment** | 🔄 Interim (UAT) | Backend FastAPI + Web UI ramah masyarakat (+ toggle Mode Riset) + Kalkulator PKB/BBNKB/Opsen + Graceful Fallback via Ollama (`32/32` test lulus; UAT Iterasi 1 selesai, revisi pertanyaan spesifik berlanjut) | [Laporan Interim Tahap 7](docs/final_report/tahap_7_application_and_deployment.md) · [production_selected.yaml](configs/production_selected.yaml) · `app/` |

---

## 2. Alur Eksekusi Hybrid (Google Colab T4 + Ollama Lokal)

Agar eksperimen berat tetap cepat (**\$0**, tanpa GPU lokal) sementara demo aplikasi bisa berjalan offline di laptop:

```mermaid
flowchart LR
    L1["Laptop (Lokal)<br/>Korpus, Index FAISS/BM25,<br/>Benchmark 200 Query, Unit Tests"] --> GH["GitHub Repo"]
    GH --> CB["Google Colab T4 GPU (Gratis)<br/>Buka colab_stage4_runner.ipynb -> Run All<br/>Training QLoRA + B0-B6 + A3-A7 (~15 mnt)"]
    CB --> ZIP["Unduh stage4_colab_outputs.zip<br/>Ekstrak ke folder laptop"]
    ZIP --> L2["Laptop + Ollama (qwen2.5:1.5b)<br/>Uji Interaktif & Demo App Tahap 7 (2-4 dtk/query)"]
```

👉 **Cara langsung menjalankan Tahap 4 di Colab (1 klik):**  
Buka [colab_stage4_runner.ipynb](https://colab.research.google.com/github/lilyypages/pkb-jatim-rag-benchmark/blob/main/experiments/colab_stage4_runner.ipynb) → pilih **Runtime T4 GPU** → klik **Run All** → ekstrak `stage4_colab_outputs.zip` ke root folder laptop. Rincian lengkap ada di [Panduan Eksekusi Tahap 4](docs/final_report/tahap_4_panduan_eksekusi_colab_ollama.md).

---

## 3. Ringkasan Hasil Resmi Tahap 4 pada `dev.jsonl` (50 Query)

Seluruh hasil lengkap B0–B6 dan A1–A7 tersimpan pada `experiments/runs/dev/` dan dibahas mendalam pada [Laporan Tahap 4](docs/final_report/tahap_4_rag_experiments.md) (`test_locked.jsonl` tetap terkunci):

### Perbandingan Utama B0–B6 (`Qwen/Qwen2.5-1.5B-Instruct`, GPU T4 `fp16`)
| Sistem | Doc R@5 | Groundedness | CitPrec | SchemaValid | Answer F1 | FalseConfident | AbstainAcc | ToolCorr | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** Direct LLM | - | 0,1682 | 0,0000 | **1,0000** | 0,2094 | 1,0000 | 0,9000 | 0,5800 | **4,97 s** |
| **B1** Structured Prompt | - | 0,1575 | 0,0000 | 0,9800 | 0,2332 | 0,4000 | 0,7000 | 0,6400 | 5,63 s |
| **B2** Naive RAG | 0,4222 | 0,4992 | 0,1667 | 0,5800 | 0,2069 | 1,0000 | 0,8800 | 0,5800 | 10,73 s |
| **B3** Hybrid RAG | 0,6111 | 0,5919 | 0,1556 | 0,6000 | 0,2363 | 0,6000 | 0,9200 | 0,6200 | 10,58 s |
| **B4** Adaptive RAG *(Pembanding)* | 0,6778 | 0,5771 | 0,2000 | 0,8000 | 0,2538 | 0,2000 | **0,9800** | 0,6600 | 14,73 s |
| **B5** RAG + QLoRA | 0,6778 | 0,5176 | 0,1000 | **0,8800** | 0,2412 | **0,0000** | 0,8800 | 0,6800 | 14,99 s |
| **B6** Agentic Guarded *(Terpilih)* | **0,7111** | **0,6500** | **0,4444** | 0,4800 | **0,2631** | 0,2000 | **0,9800** | **0,9000** | 12,93 s |

### Ablasi A1 — Strategi Chunking (Retrieval Kontrol = `hybrid`)
| Varian A1 | Total Chunks | Metadata BAB/Pasal | Doc R@5 | Doc R@10 | Passage R@10 | nDCG@10 | MRR@10 | Avg Context Top-5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1-1: `fixed`** | 6.531 | 38,91% | 0,5963 | 0,6185 | 0,4778 | 0,5245 | 0,5154 | 2.279,9 tok |
| **A1-2: `heading_aware`** *(Terpilih B3–B6)* | 8.605 | **92,97%** | **0,6000** | **0,6444** | **0,5889** | **0,5570** | **0,5537** | **1.414,6 tok** |
| **A1-3: `hierarchical` (parent expanded)** | 14.711 (+3.858 parent) | 92,54% | 0,5296 | 0,5741 | 0,5222 | 0,5129 | 0,5152 | 3.570,7 tok |

### Ablasi A2 — Metode Retrieval (Chunking Kontrol = `heading_aware`)
| Metode A2 | Doc R@5 | Doc R@10 | Passage R@5 | Passage R@10 | nDCG@10 | MRR@10 | Avg Latensi CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A2-1: `dense`** | 0,5778 | 0,6111 | 0,4667 | 0,5556 | 0,5090 | 0,5015 | **21,08 ms** |
| **A2-2: `bm25`** | 0,5222 | 0,6000 | 0,4333 | 0,5222 | 0,4992 | 0,4865 | 50,01 ms |
| **A2-3: `hybrid`** *(Fallback cepat)* | 0,6000 | 0,6444 | 0,4889 | 0,5889 | 0,5570 | 0,5537 | **91,72 ms** |
| **A2-4: `hybrid_rerank`** *(Terpilih B3–B6)* | **0,6889** | **0,7222** | **0,5667** | **0,6333** | **0,6180** | **0,6026** | 3.888,61 ms |

---

## 4. Struktur Repositori

```text
pkb-jatim-rag-benchmark/
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── Makefile
├── docs/
│   ├── adr/                    # ADR 001 (Embedding/FAISS), ADR 002 (Base LLM & LoRA), ADR 003 (Final)
│   ├── annotation_guidelines.md
│   ├── ethics_and_licensing.md
│   └── final_report/           # Indeks & laporan Markdown tiap tahap (README.md + tahap_1..5.md)
├── configs/                    # YAML terkontrol: base_model, chunking_a1, retrieval_a2, systems/, ablations/
├── prompts/                    # Prompt registry terversi v1.0 (b0..agent_system)
├── data/                       # Register & manifest SHA-256, benchmark 200 query, human_review, redteam
├── src/                        # Kode modular: ingestion, retrieval, rag, training, evaluation, observability
├── experiments/                # colab_stage4_runner.ipynb, run_b0_to_b6.py, run_ablations.py, runs/, analysis/
├── app/                        # Backend FastAPI, UI frontend, & demo artifacts (Tahap 7)
└── tests/                      # 23 unit test otomatis (pytest)
```

> **Catatan Git:** Berkas biner berukuran besar (`data/raw/documents/`, `data/processed/*/*.jsonl`, `data/indexes/*/*.index`, `*.pkl`, bobot adapter mentah) dikecualikan melalui `.gitignore` agar repositori tetap ringan, sementara seluruh register metadata, manifest SHA-256, statistik chunk/index, dan hasil evaluasi dilacak penuh di Git.

---

## 5. Perintah Cepat Reproduksi Lokal

```bash
# Install dependensi & jalankan seluruh 23 unit test
pip install -e ".[dev]"
pytest -v

# Tahap 1–3: Korpus, Ekstraksi, Chunking A1, & Vector DB FAISS
python -m src.ingestion.downloader --delay 0.35 --max-docs 380
python -m src.ingestion.pdf_parser
python -m src.ingestion.chunkers --config configs/chunking_a1.yaml
python -m src.retrieval.retriever_pipeline --variants fixed,heading_aware,hierarchical

# Evaluasi resmi A1 & A2 pada dev.jsonl
python -m experiments.run_ablations --ablation a1_a2_dev

# Siapkan dataset SFT anti-leakage (hanya dari train.jsonl)
python -m src.training.prepare_sft_data

# Uji cepat B0–B6 via Ollama lokal (setelah `ollama pull qwen2.5:1.5b`)
python -m experiments.run_b0_to_b6 --backend ollama --split dev --systems b3,b4,b6 --limit 10
```

---

## 6. Lisensi & Etika
Seluruh dokumen regulasi dalam korpus merupakan dokumen publik resmi Pemerintah RI / Pemerintah Provinsi Jawa Timur (Pasal 43 UU No. 28/2014 tentang Hak Cipta & UU No. 14/2008 tentang KIP) untuk keperluan riset akademik. Detail lengkap pada [docs/ethics_and_licensing.md](docs/ethics_and_licensing.md).
