# Audit Sistem & Catatan Revisi (Tahap 7)

Dokumen ini merangkum hasil uji coba langsung ([`hasil_ujicoba.md`](hasil_ujicoba.md)) serta masukan evaluasi dari dosen terkait latensi, akurasi retrieval, pemilihan embedding, dan model LLM (`Qwen`).

---

## 1. Ringkasan Masalah yang Ditemukan

Dari hasil uji coba pada aplikasi lokal ([`configs/production_selected.yaml`](configs/production_selected.yaml)):
1. **Latensi query sangat lama di CPU:** Satu pertanyaan membutuhkan waktu hingga `~51 detik` (`51327 ms` pada `hasil_ujicoba.md`).
2. **Output LLM mengalami repetisi / loop:** Pada beberapa pertanyaan, model mengulang kalimat/poin bernomor yang sama secara berulang-ulang (misalnya mengulang *"Kantor Pemerintah Daerah (KPD)..."* atau *"Surat Keterangan Jasa Pemakaian Kendaraan Berat..."*).
3. **Output masih sering meleset / halusinasi:** Contohnya menyebut istilah yang salah (*"Kartu Tanda Lahir (KTP)"*, *"Kantor Pajak Daerah (KPD)"*) atau mengambil sumber berita pemutihan saat ditanya lokasi pembayaran pajak.
4. **Jawaban kadang tampil mentah sebagai kode / JSON (`{ "answer": "..." }` atau ```` ```json ````):** Pada mode produksi (`use_structured_schema: false`), jika model `qwen2.5:1.5b` tetap mengeluarkan format JSON atau terpotong sebelum tutup kurung `}`, teks JSON mentah ikut tampil ke pengguna.

---

## 2. Audit Akar Masalah per Komponen

### A. Embedding (`intfloat/multilingual-e5-small`)
- **Kondisi saat ini:** Menggunakan `intfloat/multilingual-e5-small` (dimensi 384, `max_seq=512`, prefix `query: ` & `passage: `) di [`src/retrieval/embedder.py`](src/retrieval/embedder.py).
- **Analisis masalah (masukan dosen):**
  - Model `small` (384 dimensi) memiliki kapasitas representasi semantik yang terbatas untuk teks hukum/regulasi Indonesia yang panjang dan padat istilah spesifik (*PKB, BBNKB, Opsen, NJKB, Samsat, Perda vs Pergub*).
  - Pada uji coba, query prosedural (*"dimana saya bisa bayar pajak di jawa timur"*) justru menarik dokumen berita Bapenda berstatus `berlaku_periodik` karena kemiripan kata kunci permukaan.
- **Rekomendasi revisi:**
  1. Uji peningkatan model embedding ke **`BAAI/bge-m3`** (1024 dimensi, dukungan multibahasa & teks panjang lebih kuat) atau **`intfloat/multilingual-e5-large`**.
  2. Setelah mengganti model embedding, **wajib membangun ulang (*rebuild*) index FAISS** pada `data/indexes/`.

### B. Retrieval (`hybrid` RRF & `top_k: 3`)
- **Kondisi saat ini:** Konfigurasi produksi di [`configs/production_selected.yaml`](configs/production_selected.yaml) memakai `retrieval_method: hybrid`, `top_k: 3`, `context_budget_tokens: 900`, dan `fast_mode: true` secara default di [`app/api/main.py`](app/api/main.py) (melewati cross-encoder reranker agar cepat di CPU).
- **Analisis masalah:**
  - Ketika `top_k: 3` terisi oleh potongan berita atau chunk yang kurang relevan, LLM tidak memiliki konteks jawaban yang valid sehingga cenderung mengarang (*hallucination*).
  - Tanpa reranker (`fast_mode=True`), skor gabungan RRF (FAISS + BM25) belum menyaring dokumen berita periodik dari dokumen prosedur/regulasi utama.
- **Rekomendasi revisi:**
  1. Tambahkan **penalti/filtering metadata** untuk dokumen `berlaku_periodik` (berita pemutihan) ketika pertanyaan pengguna bukan tentang program pemutihan/pembebasan denda.
  2. Naikkan `top_k` dari `3` menjadi `5`–`6` dengan `context_budget_tokens` sekitar `1500`–`2000` (terutama jika dijalankan di GPU/API).
  3. Aktifkan cross-encoder reranker (`hybrid_rerank`) pada mesin dengan GPU agar konteks yang masuk ke LLM jauh lebih presisi.

### C. Generator LLM (`qwen2.5:1.5b` di Ollama)
- **Kondisi saat ini:** Menggunakan `qwen2.5:1.5b` lokal via Ollama dengan `repeat_penalty: 1.28`, `repeat_last_n: 128`, `num_predict: 260`, dan `num_ctx: 2560` di [`src/rag/llm_client.py`](src/rag/llm_client.py).
- **Analisis masalah:**
  - **Kecepatan:** Inferensi LLM lokal di CPU-only memakan waktu puluhan detik per query.
  - **Kualitas & Loop:** Parameter `1.5B` tergolong sangat kecil untuk instruksi RAG Bahasa Indonesia yang ketat; saat konteks retrieval kurang tepat atau panjang, model mudah mengalami *degeneration loop* (pengulangan baris) dan salah menguraikan singkatan lokal.
- **Note — Update Model Qwen:**
  - Model Qwen di Ollama **dapat di-update kapan saja** tanpa mengubah arsitektur pipeline:
    1. Ganti nilai `ollama_model` di [`configs/production_selected.yaml`](configs/production_selected.yaml) (misalnya ke **`qwen2.5:3b`** atau **`qwen2.5:7b`**, atau seri lebih baru seperti **`qwen3:4b`** / **`qwen3:8b`** di mesin ber-GPU/RAM cukup).
    2. Jalankan `ollama pull <nama_model>` (atau update `docker-compose.yml` pada `ollama-init`).
  - Jika membutuhkan respons cepat (`~1–2 detik`) dan akurasi tinggi tanpa bergantung pada GPU lokal, backend dapat dialihkan ke API eksternal (`PKB_APP_BACKEND=openai_compatible`).

### D. Parser Output & Tampilan UI (Bug Jawaban Muncul sebagai Kode/JSON)
- **Akar bug yang ditemukan di kode:** Di [`src/rag/pipelines.py`](src/rag/pipelines.py#L191-L193), ketika `use_structured_schema: false` (setting produksi di `configs/production_selected.yaml`), fungsi hanya memanggil `_dedup_lines(raw_text)` **tanpa** mengekstrak isi `"answer"` maupun menghapus pagar ```` ```json ... ``` ````. Akibatnya, jika `qwen2.5:1.5b` mengeluarkan JSON mentah atau terpotong, seluruh string kode JSON langsung tampil di UI.
- **Status UI (`app/ui/app.js`):** Toggle *Mode Riset* (`dev-only`) untuk menyembunyikan trace & latensi dari masyarakat sudah ada, namun rendering jawaban masih menampilkan `escHtml(resp.answer)` mentah sehingga sisa escape `\n` atau markdown/JSON dari LLM belum dibersihkan.
- **Rekomendasi revisi:**
  1. Terapkan pembersih JSON/code-fence + ekstraktor `"answer"` pada **semua** mode (baik `use_structured_schema: true` maupun `false`) di [`src/rag/pipelines.py`](src/rag/pipelines.py).
  2. Pastikan sisa karakter escape (`\n`, `\"`) dan fence ```` ``` ```` selalu dibersihkan sebelum dikirim ke frontend.

---

## 3. Ringkasan Rencana Perbaikan Prioritas

| Prioritas | Komponen | Target Perbaikan | Status |
| :--- | :--- | :--- | :---: |
| **1 (Kritis)** | **Parser Output (`pipelines.py`)** | Bersihkan fence ```` ```json ```` & ekstrak teks `"answer"` meski `use_structured_schema: false`, agar UI tidak pernah menampilkan kode/JSON mentah. | ✅ Selesai |
| **2 (Tinggi)** | **Retrieval & Metadata (`query_planner.py`, `pipelines.py`, `production_selected.yaml`)** | Kecualikan & turunkan prioritas dokumen berita (`berlaku_periodik`) untuk query non-pemutihan; naikkan `top_k: 3 → 5` dan `context_budget_tokens: 900 → 1500`. | ✅ Selesai |
| **3 (Sedang)** | **UI / UX (`app/streamlit_app.py`)** | Migrasi ke tampilan Streamlit minimalis bergaya ChatGPT (tanpa emot, trace/latensi disembunyikan di balik *Mode Pengembang*). | ✅ Selesai |
| **4 (GPU Teman)** | **Embedding (`configs/retrieval_a2.yaml`)** | Uji upgrade dari `intfloat/multilingual-e5-small` ke `BAAI/bge-m3` atau `intfloat/multilingual-e5-large`, lalu rebuild index FAISS di GPU (`python -m src.retrieval.retriever_pipeline --variants heading_aware`). | ⏳ Menunggu GPU |
| **5 (GPU Teman)** | **LLM (Update Qwen)** | Upgrade dari `qwen2.5:1.5b` ke `qwen2.5:3b` / `qwen2.5:7b` di GPU (`configs/production_selected.yaml` + `docker-compose.gpu.yml`) agar respons jauh lebih cepat & bebas repetisi. | ⏳ Menunggu GPU |
