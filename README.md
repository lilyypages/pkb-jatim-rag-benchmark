# RAG PKB Jawa Timur — Benchmark & Aplikasi Layanan

Repositori riset, benchmark, dan aplikasi **Retrieval-Augmented Generation (RAG)** untuk regulasi serta layanan **Pajak Kendaraan Bermotor (PKB), BBNKB, dan Opsen Provinsi Jawa Timur**.

Proyek ini membangun alur lengkap dari pengumpulan 308 dokumen resmi, eksperimen terstruktur **B0–B6** dan ablasi **A1–A7**, uji keamanan *Red-Teaming*, hingga aplikasi tanya-jawab web **Streamlit** bergaya ChatGPT yang dapat dijalankan secara lokal maupun melalui **Docker Compose** (CPU & GPU NVIDIA).

---

## 1. Kesimpulan Utama Penelitian

- **Chunking Terpilih (`heading_aware`):** Paling efektif menjaga batas struktur hukum (BAB/Pasal/Ayat) dan paling hemat konteks dibanding *fixed-size* maupun *hierarchical*.
- **Retrieval Terpilih (`hybrid_rerank`):** Gabungan pencarian semantik (FAISS `intfloat/multilingual-e5-small`) + leksikal (BM25) via RRF dan Cross-Encoder Reranker menghasilkan relevansi dokumen tertinggi; mode `hybrid` tanpa reranker disediakan sebagai opsi cepat di CPU.
- **Arsitektur Sistem Terpilih (`B6` — Guarded Agentic RAG):** Memberikan keseimbangan terbaik antara ketepatan sitasi pasal, kemampuan menolak pertanyaan di luar cakupan (*abstain*), akurasi perhitungan pajak melalui tool deterministik (kalkulator PKB/BBNKB/Opsen 66%), serta ketahanan penuh terhadap seluruh kasus uji keamanan (*Red-Team*).
- **Pengendalian Halusinasi pada LLM Lokal:** Menggabungkan filter metadata (memisahkan berita periodik & PPID dari panduan layanan), guardrail PII/injection, jalur panduan resmi Bapenda, dan kalkulator deterministik terbukti krusial untuk menjaga akurasi ketika dijalankan pada model open-weights berukuran kecil (`Qwen2.5`).

*(Untuk rincian angka metrik lengkap setiap eksperimen, lihat **[docs/final_report/RINGKASAN_HASIL.md](docs/final_report/RINGKASAN_HASIL.md)** dan **[docs/final_report/LAPORAN_AKHIR.md](docs/final_report/LAPORAN_AKHIR.md)**).*

---

## 2. Peta 7 Tahapan & Lokasi File Hasilnya

> **Catatan Penting:** Notebook `.ipynb` di folder `experiments/` berfungsi sebagai *runner* Google Colab (output sel sengaja tidak disimpan di `.ipynb`). Seluruh **bukti hasil mentah (JSON/JSONL)** keluaran Colab disimpan terstruktur di folder **`experiments/runs/`**.

| Tahap | Fokus | Lokasi Hasil & Artefak Utama | Laporan |
| :---: | :--- | :--- | :--- |
| **1** | **Corpus Collection** | [`data/raw/source_register.csv`](data/raw/source_register.csv) | [Laporan Tahap 1](docs/final_report/tahap_1_corpus_collection.md) |
| **2** | **Document Processing & A1** | [`configs/chunking_a1.yaml`](configs/chunking_a1.yaml) · `data/processed/` | [Laporan Tahap 2](docs/final_report/tahap_2_document_processing_a1.md) |
| **3** | **Embedding, Vector DB, & A2** | [`data/indexes/heading_aware/`](data/indexes/heading_aware/) · [`configs/retrieval_a2.yaml`](configs/retrieval_a2.yaml) | [Laporan Tahap 3](docs/final_report/tahap_3_embedding_and_vectordb.md) |
| **4** | **RAG Dev & Ablasi (B0–B6, A1–A7, QLoRA)** | **[`experiments/runs/dev/`](experiments/runs/dev/)** *(45 file JSON/JSONL)* · [`experiments/models/lora_adapters/`](experiments/models/lora_adapters/) | [Laporan Tahap 4](docs/final_report/tahap_4_rag_experiments.md) |
| **5** | **Benchmark Preparation (200 Query)** | [`data/benchmark/`](data/benchmark/) (`queries_all.jsonl`, `train`/`dev`/`test_locked`, `qrels`) | [Laporan Tahap 5](docs/final_report/tahap_5_benchmark_preparation.md) |
| **6** | **Final Evaluation, Repeatability, & Red-Team** | **[`experiments/runs/test/`](experiments/runs/test/)** · **[`experiments/runs/repeatability/`](experiments/runs/repeatability/)** | [Laporan Tahap 6](docs/final_report/tahap_6_evaluation_and_analysis.md) |
| **7** | **Aplikasi Web, Audit, & Deployment** | [`app/streamlit_app.py`](app/streamlit_app.py) · [`configs/production_selected.yaml`](configs/production_selected.yaml) · `docker-compose*.yml` | [Log Revisi](docs/audit/LOG_REVISI_DAN_PERUBAHAN.md) · [Laporan Tahap 7](docs/final_report/tahap_7_application_and_deployment.md) |

---

## 3. Cara Clone & Menjalankan Aplikasi

Index produksi (`data/indexes/heading_aware/`) sudah tersedia di repository sehingga aplikasi dapat langsung dijalankan setelah `git clone`.

### A. Clone Repository
```bash
git clone https://github.com/lilyypages/pkb-jatim-rag-benchmark.git
cd pkb-jatim-rag-benchmark
```

### B. Menjalankan dengan Docker Compose (Direkomendasikan)
- **Laptop CPU (tanpa GPU NVIDIA):**
  ```bash
  docker compose up --build
  ```
- **Laptop dengan GPU NVIDIA** *(Ollama berjalan di GPU)*:
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
  ```

Setelah container siap, buka browser di **`http://localhost:8501`**.

### C. Menjalankan Secara Lokal (Python + Ollama)
```bash
pip install -e .
ollama pull qwen2.5:3b
streamlit run app/streamlit_app.py --server.port 8501
```

> Panduan rinci untuk tim (termasuk upgrade model `qwen2.5:7b` dan evaluasi embedding `BAAI/bge-m3` di laptop GPU) tersedia di **[docs/guides/PANDUAN_DOCKER_DAN_TIM.md](docs/guides/PANDUAN_DOCKER_DAN_TIM.md)** dan **[docs/guides/PANDUAN_UPGRADE_LAPTOP_GPU.md](docs/guides/PANDUAN_UPGRADE_LAPTOP_GPU.md)**.

---

## 4. Alur Riset Hybrid (Google Colab T4 + Ollama Lokal)

```mermaid
flowchart LR
    L1["Laptop (Lokal)<br/>Korpus, Index FAISS/BM25,<br/>Benchmark 200 Query"] --> GH["GitHub Repo"]
    GH --> CB["Google Colab T4 GPU<br/>colab_stage4_runner.ipynb &<br/>colab_stage6_final_test.ipynb"]
    CB --> ZIP["Unduh output (.zip)<br/>Ekstrak ke experiments/runs/"]
    ZIP --> L2["Laptop / Docker + Ollama<br/>Aplikasi Streamlit & UAT"]
```

---

## 5. Struktur Repositori & Dokumentasi

```text
pkb-jatim-rag-benchmark/
├── README.md                 # Overview proyek, kesimpulan, peta hasil, & panduan cepat
├── Dockerfile                # Image Streamlit + index produksi
├── docker-compose.yml        # Orkestrasi App + Ollama (CPU)
├── docker-compose.gpu.yml    # Override GPU NVIDIA untuk Ollama
├── pyproject.toml
├── configs/                  # Konfigurasi YAML (base_model, chunking, retrieval, B0-B6, produksi)
├── prompts/                  # Prompt registry terversi
├── data/                     # Register korpus, benchmark 200 query, & index produksi heading_aware
├── src/                      # Kode inti: ingestion, retrieval, rag, training, evaluation, observability
├── experiments/              # Runner Colab (.ipynb), skrip evaluasi, & hasil JSON/JSONL (runs/)
├── app/                      # Aplikasi Web Streamlit, backend FastAPI, & trace log
├── docs/                     # Indeks & seluruh dokumen Markdown (laporan, hasil, audit, panduan, slide, ADR)
└── tests/                    # Unit test otomatis (pytest)
```

Seluruh dokumentasi lengkap terindeks di **[docs/README.md](docs/README.md)**, dikelompokkan dalam 5 folder (`adr/`, `final_report/`, `guides/`, `audit/`, `presentation/`):
- **[docs/final_report/LAPORAN_AKHIR.md](docs/final_report/LAPORAN_AKHIR.md)** & **[RINGKASAN_HASIL.md](docs/final_report/RINGKASAN_HASIL.md)** — Laporan BAB 1–6 & tabel angka benchmark
- **[docs/audit/LOG_REVISI_DAN_PERUBAHAN.md](docs/audit/LOG_REVISI_DAN_PERUBAHAN.md)** — Kronologi revisi & audit Tahap 7
- **[docs/guides/PANDUAN_DOCKER_DAN_TIM.md](docs/guides/PANDUAN_DOCKER_DAN_TIM.md)** — Panduan clone, Docker, & upgrade GPU
- **[docs/presentation/MATERI_SLIDE_PRESENTASI.md](docs/presentation/MATERI_SLIDE_PRESENTASI.md)** & **[PANDUAN_TANYA_JAWAB_DOSEN.md](docs/presentation/PANDUAN_TANYA_JAWAB_DOSEN.md)** — Slide presentasi & Q&A dosen

---

## 6. Lisensi & Etika

Seluruh dokumen regulasi dalam korpus merupakan dokumen publik resmi Pemerintah RI / Pemerintah Provinsi Jawa Timur (Pasal 43 UU No. 28/2014 tentang Hak Cipta & UU No. 14/2008 tentang KIP) untuk keperluan riset akademik. Detail lengkap pada [docs/ethics_and_licensing.md](docs/ethics_and_licensing.md).
