# Log Revisi & Perubahan (Tahap 7 — 20–21 Desember)

Dokumen ini mencatat seluruh perbaikan, audit, migrasi antarmuka, dan penyiapan deployment yang dilakukan sebagai tindak lanjut hasil uji coba (UAT) dan masukan dosen.

---

## 1. Penyiapan Deployment Portabel (Docker CPU & GPU + Index Produksi)
- **Masalah:** Anggota tim kesulitan menjalankan proyek secara lokal karena instalasi Python/Ollama manual dan folder index FAISS tidak tersedia setelah `git clone`.
- **Perbaikan:**
  - Memperbarui [`.gitignore`](../.gitignore) agar index produksi `data/indexes/heading_aware/` (`bm25.pkl`, `faiss.index`, `metadata.jsonl`) ikut dilacak di Git (semua file < 100 MB).
  - Menambahkan [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore), [`docker-compose.yml`](../docker-compose.yml) (versi CPU: `ollama` + `ollama-init` + `pkb-app`), dan [`docker-compose.gpu.yml`](../docker-compose.gpu.yml) (override GPU NVIDIA).
  - Menyusun panduan tim: [`docs/PANDUAN_DOCKER_DAN_TIM.md`](PANDUAN_DOCKER_DAN_TIM.md) dan [`docs/PANDUAN_UPGRADE_LAPTOP_GPU.md`](PANDUAN_UPGRADE_LAPTOP_GPU.md).

---

## 2. Migrasi Antarmuka ke Streamlit Bergaya ChatGPT (Minimalis, Tanpa Emot)
- **Masalah:** Kebutuhan antarmuka yang lebih bersih, mudah diedit tim Python/NLP, bebas emotikon, dan menyembunyikan informasi teknis (*trace/latensi*) dari masyarakat awam.
- **Perbaikan:**
  - Membuat [`app/streamlit_app.py`](../app/streamlit_app.py) dengan layout terpusat ala ChatGPT, 4 kartu saran awal, tampilan **Sumber Regulasi** yang rapi, menu **Kalkulator PKB & BBNKB**, tampilan durasi proses per pertanyaan (detik), serta toggle **Mode Pengembang** (nonaktif secara default).
  - Menambahkan `streamlit>=1.35` ke [`pyproject.toml`](../pyproject.toml) dan mengarahkan Docker ke port **`8501`**.
  - Memperbaiki kecocokan parameter kalkulator di `app/streamlit_app.py` (`vehicle_category`, `dasar_pengenaan_rp`, `penyerahan_ke`) agar tab PKB & BBNKB berjalan tanpa `TypeError`.

---

## 3. Audit & Perbaikan Akurasi Pipeline RAG (Anti-Halusinasi & Retrieval)
- **Bug 1 — Jawaban tampil mentah sebagai kode/JSON (`{ "answer": "..." }`):**
  - *Perbaikan:* Menambahkan `_strip_json_wrapper()` di [`src/rag/pipelines.py`](../src/rag/pipelines.py) agar pagar ```` ```json ```` dan field `"answer"` selalu diekstrak bersih di semua mode.
- **Bug 2 — Artikel berita pemutihan (`berlaku_periodik`) & halaman PPID menggeser panduan layanan Samsat:**
  - *Perbaikan:* Menambahkan filter pengecualian `berlaku_periodik` pada query non-pemutihan di [`src/rag/query_planner.py`](../src/rag/query_planner.py), memperkaya kamus ekspansi bahasa awam (termasuk syarat balik nama & typo `tengat`/`tenggat`), serta menurunkan prioritas berita & PPID di [`src/rag/pipelines.py`](../src/rag/pipelines.py).
- **Bug 3 — Celah Guardrail PII plat nomor & halusinasi nominal pajak per merek kendaraan:**
  - *Perbaikan:* Memperketat regex PII di [`src/rag/tools.py`](../src/rag/tools.py) agar variasi seperti `"plat saya L 5235 DE"` maupun `"plat saya L 4758"` (tanpa huruf belakang) langsung diblokir. Menambahkan `check_missing_njkb_for_model()` agar pertanyaan seperti *"pajak motor Vario berapa"* tanpa NJKB tidak memicu LLM mengarang nominal.
- **Bug 4 — Halusinasi pada prosedur Bapenda, kontradiksi hasil kalkulator, & bukti tidak mencukupi:**
  - *Perbaikan:* Menambahkan 3 jalur pengaman di [`src/rag/pipelines.py`](../src/rag/pipelines.py):
    1. **Jalur langsung Panduan Resmi Bapenda** (`bapenda_guide_*`) agar syarat resmi (*BBN, bayar 1/5 tahun, STNK hilang, mutasi*) tampil utuh sesuai dokumen tanpa dikarang ulang.
    2. **Jalur deterministik narasi Kalkulator PKB/BBNKB** agar teks jawaban 100% sinkron dengan hasil tool (`Rp 0` untuk BBNKB II bekas, tarif progresif ke-2 = `1,7%`, dll.) tanpa kontradiksi LLM.
    3. **Pengaman Pra-LLM (`pre_suff < 0,30`)** agar jika bukti dokumen sangat tidak cocok, sistem langsung menjawab jujur *"belum ditemukan"* tanpa membiarkan LLM mengarang.

---

## 4. Optimasi Konfigurasi CPU & Upgrade Model Lokal ke `qwen2.5:3b`
- **Perbaikan:**
  - Memperbarui [`configs/production_selected.yaml`](../configs/production_selected.yaml) ke **`retrieval_method: hybrid_rerank`**, **`top_k: 2`**, **`context_budget_tokens: 700`**, dan **`ollama_model: qwen2.5:3b`** (berhasil diunduh di Ollama lokal).
  - Memperbarui [`app/api/main.py`](../app/api/main.py) agar `ollama_model` dari `production_selected.yaml` otomatis dipakai (dengan fallback sementara ke `qwen2.5:1.5b` jika model target belum terpasang).

---

## 5. Perapian Struktur Dokumentasi & Materi Presentasi
- Merestrukturisasi [`README.md`](../README.md) menjadi overview ringkas, memindahkan tabel hasil ke [`docs/RINGKASAN_HASIL.md`](RINGKASAN_HASIL.md), serta memindahkan seluruh dokumen `.md` pendukung lainnya ke folder `docs/` agar root proyek tetap bersih.
- Menyusun draf 11 slide presentasi + daftar skenario demo di [`docs/MATERI_SLIDE_PRESENTASI.md`](MATERI_SLIDE_PRESENTASI.md).
