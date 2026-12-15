# Ringkasan Status & Hasil Benchmark (B0–B6 & A1–A2)

Dokumen ini menyimpan rincian status 7 tahapan penelitian serta tabel hasil eksperimen benchmark yang sebelumnya berada di `README.md`. Untuk narasi lengkap BAB 1–6, lihat **[LAPORAN_AKHIR.md](LAPORAN_AKHIR.md)** dan indeks **[docs/final_report/README.md](docs/final_report/README.md)**.

---

## 1. Status 7 Tahapan Penelitian & Keputusan Terpilih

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

## 2. Ringkasan Hasil Resmi Tahap 4 pada `dev.jsonl` (50 Query)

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
