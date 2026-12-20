# RAG PKB Jawa Timur — Benchmark & Aplikasi Layanan

Sistem **Retrieval-Augmented Generation (RAG)** dan benchmark penelitian untuk regulasi serta layanan **Pajak Kendaraan Bermotor (PKB), BBNKB, dan Opsen Provinsi Jawa Timur**.

Proyek ini mencakup:
- **Pipeline RAG & Benchmark (B0–B6, A1–A7):** Korpus 308 dokumen regulasi/layanan resmi, chunking *heading-aware*, Hybrid Retrieval (FAISS `intfloat/multilingual-e5-small` + BM25 + Cross-Encoder), Verifier, Guardrails, & Tool Calling (kalkulator PKB/BBNKB/Opsen & cek status regulasi).
- **Aplikasi Web Siap Pakai (FastAPI + UI + Ollama):** Antarmuka tanya-jawab untuk masyarakat dan mode riset yang dapat dijalankan secara offline melalui **Docker Compose** (CPU maupun GPU NVIDIA) atau **Python lokal**.

---

## 1. Cara Clone & Menjalankan Aplikasi (Docker — Direkomendasikan)

Index produksi (`data/indexes/heading_aware/`) sudah tersedia di repository, sehingga aplikasi siap dijalankan langsung setelah `git clone`.

### A. Clone Repository
```bash
git clone https://github.com/lilyypages/pkb-jatim-rag-benchmark.git
cd pkb-jatim-rag-benchmark
```

### B. Jalankan dengan Docker Compose
- **Laptop CPU (tanpa GPU NVIDIA):**
  ```bash
  docker compose up --build
  ```
- **Laptop dengan GPU NVIDIA** *(Ollama berjalan di GPU)*:
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
  ```

Setelah container berjalan (`ollama` + `ollama-init` mengunduh `qwen2.5:1.5b` otomatis pada run pertama), buka browser di:
**`http://localhost:8501`**

> Panduan lengkap tim (edit kode, ganti model Qwen, menjalankan tanpa Docker, atau pakai API eksternal seperti Groq) tersedia di **[PANDUAN_DOCKER_DAN_TIM.md](PANDUAN_DOCKER_DAN_TIM.md)**.

---

## 2. Alur Eksekusi Riset Hybrid (Colab T4 + Ollama Lokal)

Untuk reproduksi eksperimen berat (**B0–B6**, **A3–A7**, & **QLoRA**) secara gratis tanpa GPU lokal:

```mermaid
flowchart LR
    L1["Laptop (Lokal)<br/>Korpus, Index FAISS/BM25,<br/>Benchmark 200 Query"] --> GH["GitHub Repo"]
    GH --> CB["Google Colab T4 GPU<br/>colab_stage4_runner.ipynb<br/>Training QLoRA + B0-B6 + A3-A7"]
    CB --> ZIP["Unduh output (.zip)<br/>Ekstrak ke folder laptop"]
    ZIP --> L2["Laptop / Docker + Ollama<br/>Demo Aplikasi & UAT"]
```

- Notebook Colab Tahap 4: [experiments/colab_stage4_runner.ipynb](experiments/colab_stage4_runner.ipynb)
- Panduan eksekusi Colab & Ollama: [docs/final_report/tahap_4_panduan_eksekusi_colab_ollama.md](docs/final_report/tahap_4_panduan_eksekusi_colab_ollama.md)

---

## 3. Perintah Cepat Reproduksi Lokal (Python)

```bash
# Install dependensi & jalankan unit test
pip install -e ".[dev]"
pytest -v

# Jalankan aplikasi Web UI Streamlit (memerlukan Ollama atau API key di .env)
streamlit run app/streamlit_app.py --server.port 8501

# Atau jalankan backend FastAPI
uvicorn app.api.main:app --reload --port 8000

# Uji cepat pipeline B0–B6 via Ollama
python -m experiments.run_b0_to_b6 --backend ollama --split dev --systems b3,b4,b6 --limit 10
```

---

## 4. Struktur Repositori

```text
pkb-jatim-rag-benchmark/
├── README.md                    # Overview proyek & panduan cepat
├── PANDUAN_DOCKER_DAN_TIM.md    # Panduan clone, Docker (CPU/GPU), & setup tim
├── RINGKASAN_HASIL.md           # Status 7 tahap & tabel hasil benchmark B0-B6, A1-A2
├── LAPORAN_AKHIR.md             # Laporan akhir lengkap (BAB 1 - BAB 6)
├── AUDIT_DAN_CATATAN_REVISI.md  # Catatan evaluasi uji coba, embedding, retrieval, & Qwen
├── Dockerfile                   # Image FastAPI + index produksi
├── docker-compose.yml           # Orkestrasi App + Ollama (CPU)
├── docker-compose.gpu.yml       # Override GPU NVIDIA untuk Ollama
├── pyproject.toml
├── configs/                     # Konfigurasi YAML (base_model, chunking, retrieval, B0-B6, produksi)
├── prompts/                     # Prompt registry terversi
├── data/                        # Korpus, benchmark 200 query, & index produksi heading_aware
├── src/                         # Kode inti: ingestion, retrieval, rag, training, evaluation, observability
├── experiments/                 # Notebook Colab, runner B0-B6 & ablasi, serta hasil runs
├── app/                         # Backend FastAPI & frontend Web UI
├── docs/                        # ADR & laporan rinci per tahap (docs/final_report/)
└── tests/                       # Unit test otomatis (pytest)
```

---

## 5. Dokumentasi & Laporan

- **Ringkasan Hasil & Status Tahap 1–7:** [RINGKASAN_HASIL.md](RINGKASAN_HASIL.md)
- **Laporan Akhir Lengkap (BAB 1–6):** [LAPORAN_AKHIR.md](LAPORAN_AKHIR.md)
- **Laporan Rinci per Tahap & ADR:** [docs/final_report/README.md](docs/final_report/README.md) · [docs/adr/](docs/adr/)
- **Audit Sistem & Rencana Revisi (Embedding, Retrieval, Qwen):** [AUDIT_DAN_CATATAN_REVISI.md](AUDIT_DAN_CATATAN_REVISI.md)

---

## 6. Lisensi & Etika

Seluruh dokumen regulasi dalam korpus merupakan dokumen publik resmi Pemerintah RI / Pemerintah Provinsi Jawa Timur (Pasal 43 UU No. 28/2014 tentang Hak Cipta & UU No. 14/2008 tentang KIP) untuk keperluan riset akademik. Detail lengkap pada [docs/ethics_and_licensing.md](docs/ethics_and_licensing.md).
