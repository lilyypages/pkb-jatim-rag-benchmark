# Panduan Clone, Edit, dan Menjalankan Proyek (Docker & Lokal)

Panduan ini ditujukan untuk anggota tim atau pengembang lain yang ingin mengambil (*clone*), mengedit, dan menjalankan aplikasi **RAG Regulasi & Layanan PKB Jawa Timur** di laptop masing-masing.

---

## 1. Clone Repository dari GitHub

```bash
git clone https://github.com/lilyypages/pkb-jatim-rag-benchmark.git
cd pkb-jatim-rag-benchmark
```

> **Catatan Data Index:**
> Index produksi (`data/indexes/heading_aware/`) sudah ikut tersimpan di repository sehingga aplikasi siap langsung dijalankan setelah `git clone` tanpa perlu proses indexing ulang.

---

## 2. Menjalankan dengan Docker Compose (Direkomendasikan)

Dengan Docker Compose, **Ollama + Model `qwen2.5:1.5b` + FastAPI + Web UI** berjalan otomatis dalam container terisolasi tanpa perlu instal Python atau Ollama secara manual di laptop.

**Prasyarat:**
- Sudah terinstal **Docker Desktop** (Windows/macOS) atau Docker Engine + Compose (Linux).

### A. Untuk Laptop CPU (Tanpa GPU NVIDIA)
```bash
docker compose up --build
```

### B. Untuk Laptop dengan GPU NVIDIA
Jika laptop memiliki GPU NVIDIA (dan Docker Desktop WSL2 / NVIDIA Container Toolkit aktif), gunakan file override `docker-compose.gpu.yml` agar Ollama berjalan jauh lebih cepat di GPU:
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

### Mengakses Aplikasi
- Saat pertama kali dijalankan, service `ollama-init` akan otomatis mengunduh model `qwen2.5:1.5b`, dan `pkb-app` akan mengunduh model embedding `intfloat/multilingual-e5-small` (disimpan di Docker volume agar tidak perlu download ulang).
- Buka browser dan akses: **`http://localhost:8501`**
- Untuk menghentikan container:
  ```bash
  docker compose down
  ```

---

## 3. Mengedit Kode & Menguji Perubahan

- **Jika pakai Docker:** setelah mengedit file di folder `app/`, `src/`, atau `configs/`, jalankan ulang:
  ```bash
  docker compose up --build
  ```
- **Jika ingin ganti model LLM Ollama** (misalnya dari `qwen2.5:1.5b` ke `qwen2.5:3b` atau `qwen2.5:7b` di laptop GPU):
  1. Ubah `ollama_model` di [`configs/production_selected.yaml`](configs/production_selected.yaml).
  2. Ubah model pada bagian `ollama-init` di [`docker-compose.yml`](docker-compose.yml).
  3. Jalankan ulang `docker compose up --build`.

---

## 4. Alternatif: Menjalankan Tanpa Docker (Python Lokal)

Jika ingin menjalankan langsung di Python lokal (misalnya untuk debugging cepat):
```bash
pip install -e .
ollama pull qwen2.5:1.5b
streamlit run app/streamlit_app.py --server.port 8501
```

Atau jika ingin menggunakan **API eksternal** (seperti Groq / OpenAI-compatible) agar respons cepat di laptop CPU, buat file `.env` di root proyek:
```env
PKB_APP_BACKEND=openai_compatible
LLM_BASE_URL=https://api.groq.com/openai/v1
OPENAI_API_KEY=isi_api_key_anda
```
Lalu jalankan `uvicorn app.api.main:app --reload --port 8000`.
