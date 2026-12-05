# RAG PKB Jawa Timur — Benchmark & Research System

Repositori riset, benchmark, dan pengembangan sistem **Retrieval-Augmented Generation (RAG)** untuk regulasi dan layanan **Pajak Kendaraan Bermotor (PKB) Provinsi Jawa Timur**, mencakup perbandingan sistematis **B0–B6** dan eksperimen ablasi terkontrol **A1–A7**.

---

## Status 7 Tahapan Penelitian

| Tahap | Fokus | Status | Laporan & Artefak Utama |
| :---: | :--- | :---: | :--- |
| **1** | **Corpus Collection** — Pengumpulan ≥ 300 dokumen resmi, metadata, status keberlakuan, & SHA-256 | ✅ Selesai | [Laporan Tahap 1](docs/final_report/tahap_1_corpus_collection.md) · [source_register.csv](data/raw/source_register.csv) · [corpus_manifest.sha256](data/raw/corpus_manifest.sha256) |
| **2** | **Document Processing & Eksperimen A1** — Ekstraksi PDF/HTML, deteksi BAB/Pasal/Ayat, & 3 metode chunking | ✅ Selesai | [Laporan Tahap 2](docs/final_report/tahap_2_document_processing_a1.md) · [chunking_a1.yaml](configs/chunking_a1.yaml) · [a1_stage2_preliminary.json](experiments/runs/dev/a1_stage2_preliminary.json) |
| **3** | **Embedding & Vector Database (Persiapan A2)** — Multilingual embedding, FAISS, BM25, Hybrid RRF, & Reranker | ✅ Selesai | [Laporan Tahap 3](docs/final_report/tahap_3_embedding_and_vectordb.md) · [ADR 001](docs/adr/001-embedding-and-vectordb.md) · [index_manifest.json](data/indexes/index_manifest.json) |
| **4** | **RAG Development & Experimentation** — Pipeline B0–B6 & ablasi A1–A7 (Verifier, LoRA, Tools, Adaptive Policy, Context Budget) | 🛠️ Kode Siap (Hybrid Colab/Ollama) | [Panduan Eksekusi Tahap 4](docs/final_report/tahap_4_panduan_eksekusi_colab_ollama.md) · [ADR 002](docs/adr/002-base-llm-and-lora.md) · `src/rag/` |
| **5** | **Benchmark Preparation & Testing** — 200 query (`120 formal` + `80 casual`), deduplikasi, `qrels`, split `train`/`dev`/`test_locked`, & uji anti-leakage | ✅ Selesai | [Laporan Tahap 5](docs/final_report/tahap_5_benchmark_preparation.md) · [queries_all.jsonl](data/benchmark/queries_all.jsonl) · [split_manifest.sha256](data/benchmark/split_manifest.sha256) |
| **6** | **Evaluation & Analysis** — Metrik retrieval/generasi/agent, Blind Human Review, & Red-Team Suite (20+ kasus) | ⏳ Berikutnya | `src/evaluation/`, `data/human_review/`, `data/redteam/` |
| **7** | **Application Development & Deployment** — Backend FastAPI + UI interaktif + trace & fallback | ⏳ Berikutnya | `app/api/`, `app/ui/`, `configs/production_selected.yaml` |

---

## Ringkasan Hasil Sementara (Tahap 1 – Tahap 3)

### Tahap 1 — Corpus Collection
- **308 dokumen resmi unik** (**312,13 MB** — `152 PDF` + `156 HTML`), rentang tahun **1969–2026**, seluruhnya terverifikasi SHA-256 (`0 error`).
- **4 portal resmi terbuka** (tanpa bypass anti-bot/CAPTCHA; detail legalitas & etika pada [docs/ethics_and_licensing.md](docs/ethics_and_licensing.md)):
  - `bapenda.jatimprov.go.id` (161), `peraturan.go.id` (99), `jdih.kemenkeu.go.id` (28), `jdih.dprd.jatimprov.go.id` (20).
- **Status keberlakuan tercatat:** `berlaku` (168), `informasional` (78), `dicabut` (33), `perlu_verifikasi` (17), `berlaku_periodik` (11), `diubah` (1).
- Mencakup regulasi inti: UU HKPD No. 1/2022, UU PDRD No. 28/2009 (*dicabut*), PP KUPDRD No. 35/2023, Perda Prov. Jatim No. 3/2026 (*perubahan Perda 8/2023*), Perda Prov. Jatim No. 8/2023 (*diubah*), Perda Prov. Jatim No. 9/2010 (*dicabut*), 12 Pergub Jatim, 25 Permendagri Dasar Pengenaan PKB/BBNKB, 38 Perda PDRD Kab/Kota Jatim, serta panduan & pengumuman resmi Bapenda Jatim.

### Tahap 2 — Document Processing & Eksperimen A1 (Chunking)
- **308/308 dokumen** terekstrak (`0 error`, 9.770 halaman, 2,15 juta kata); terdeteksi **951 BAB**, **8.465 Pasal**, **7.509 Ayat**, dan **11.023 section** (300 dokumen aktif masuk ketiga dataset chunking; 8 PDF hasil scan non-teks dicatat transparan).
- Perbandingan awal 3 metode chunking A1 (BM25, 15 *probe query* PKB Jatim):

| Varian A1 | Total Chunks | Avg Token | Metadata BAB/Pasal | Recall@5 | Recall@10 | MRR@10 | Avg Context Top-5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1-1 (`fixed`)** | 6.531 | 488,0 | 38,91% | 0,8667 | 0,9333 | 0,7874 | 1.937,9 tok |
| **A1-2 (`heading_aware`)** | 8.605 | 363,0 | **92,97%** | 0,8667 | 0,9333 | 0,8429 | **1.288,1 tok** |
| **A1-3 (`hierarchical` — child / parent)** | 14.711 (+3.858 parent) | 239,3 / 769,5 | 92,54% | **0,9333** | 0,9333 | **0,8833** | 974,6 / 2.562,0 tok |

### Tahap 3 — Embedding, Vector Database, & Persiapan A2 (Retrieval)
- **Stack terpilih ([ADR 001](docs/adr/001-embedding-and-vectordb.md)):** `intfloat/multilingual-e5-small` (384-dim) + **FAISS (`IndexFlatIP` cosine)** + **BM25 (`BM25Okapi`)** + **Weighted RRF** + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- **Total 29.847 vektor** terindeks untuk ketiga varian A1 (`fixed`: 67,00 MB, `heading_aware`: 74,06 MB, `hierarchical`: 144,55 MB).
- Verifikasi awal 4 metode A2 pada `heading_aware` (15 *probe query*):

| Metode A2 | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Avg Latensi (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | 0,8000 | 0,8667 | 0,7245 | 0,7289 | **36,83 ms** |
| **`bm25`** | 0,8667 | 0,9333 | 0,8340 | 0,8429 | 94,22 ms |
| **`hybrid` (RRF)** | **0,9333** | **0,9333** | **0,8613** | **0,8556** | **110,46 ms** |
| **`hybrid_rerank`** | 0,8667 | 0,8667 | 0,8010 | 0,7800 | 4.175,76 ms |

### Tahap 5 — Benchmark Preparation & Testing (200 Query)
- **200 query unik** (`120 formal` + `80 casual_non_detail`) lintas 7 kategori: `easy` (44), `procedural` (40), `multi_hop` (32), `temporal` (28), `conflict` (18), `calculation` (18), `unanswerable` (20).
- **282 entri `qrels.jsonl`** terverifikasi terhadap 54 dokumen nyata korpus; **0 duplikat & 0 near-duplicate** (`max cosine = 0,4968`).
- **Split Stratified Terkunci SHA-256:** `train.jsonl` (70), `dev.jsonl` (50), `test_locked.jsonl` (80) — terverifikasi lulus `10/10` unit test (`pytest tests/test_chunkers.py tests/test_no_leakage.py`).
- Hasil resmi A1 & A2 pada `dev.jsonl` (45 query terjawab, [a1_a2_official_dev.json](experiments/runs/dev/a1_a2_official_dev.json)):
  - **A1 terbaik (retrieval `hybrid`):** `heading_aware` (`Doc R@10 = 0,6444`, `Passage R@10 = 0,5889`, `nDCG@10 = 0,5570`, konteks hemat `1.414,6` token).
  - **A2 terbaik (`heading_aware`):** `hybrid_rerank` (`Doc R@5 = 0,6889`, `Doc R@10 = 0,7222`, `Passage R@10 = 0,6333`, `nDCG@10 = 0,6180`, `MRR@10 = 0,6026`).

---

## Struktur Repositori

```text
pkb-jatim-rag-benchmark/
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── Makefile
├── docs/                  # ADR (001–003), etika & lisensi, pedoman anotasi, & laporan per tahap
├── configs/               # Konfigurasi YAML terkontrol (base model, A1–A7, B0–B6, produksi)
├── prompts/               # Prompt registry terversi (v1.0)
├── data/                  # Korpus mentah*, teks terproses*, index*, benchmark, human review, red-team
├── src/                   # Kode modular: ingestion, retrieval, rag, training, evaluation, observability
├── experiments/           # Runner B0–B6, ablasi A1–A7, repeatability, log hasil, & notebook analisis
├── app/                   # Backend FastAPI, UI frontend, & artefak demo (Tahap 7)
└── tests/                 # Unit test otomatis (pytest)
```

> \*Catatan Git: Berkas biner berukuran besar (`data/raw/documents/`, `data/processed/*/*.jsonl`, `data/indexes/*/*.index`, `*.pkl`) dikecualikan melalui `.gitignore` agar repositori tetap ringan. Seluruh register metadata, manifest SHA-256, statistik chunking, dan manifest index tetap dilacak di Git sehingga korpus & index dapat direproduksi ulang 100% menggunakan perintah di bawah.

---

## Cara Menjalankan & Mereproduksi Pipeline

### 1. Instalasi Dependensi
```bash
pip install -e ".[dev]"
```

### 2. Reproduksi Tahap 1 — Corpus Collection
```bash
python -m src.ingestion.downloader --delay 0.35 --max-docs 380
```

### 3. Reproduksi Tahap 2 — Ekstraksi, Chunking A1, & Unit Test
```bash
python -m src.ingestion.pdf_parser
python -m src.ingestion.chunkers --config configs/chunking_a1.yaml
pytest tests/test_chunkers.py -v
python -m experiments.run_ablations --ablation a1_stage2_prelim
```

### 4. Reproduksi Tahap 3 — Vector DB (FAISS) & Verifikasi A2
```bash
python -m src.retrieval.retriever_pipeline --variants fixed,heading_aware,hierarchical
python -m experiments.run_ablations --ablation a2_stage3_prelim --variant heading_aware
```

---

## Lisensi & Etika
Seluruh dokumen regulasi dalam korpus merupakan dokumen publik resmi Pemerintah Republik Indonesia / Pemerintah Provinsi Jawa Timur (Pasal 43 UU No. 28/2014 tentang Hak Cipta & UU No. 14/2008 tentang KIP) yang dikumpulkan secara etis untuk keperluan riset akademik. Lihat rincian lengkap pada [docs/ethics_and_licensing.md](docs/ethics_and_licensing.md).
