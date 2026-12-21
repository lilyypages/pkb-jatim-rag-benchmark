# Panduan Tahapan Eksekusi & Upgrade di Laptop GPU (NVIDIA)

Dokumen ini berisi langkah berurutan yang perlu dilakukan di laptop/PC ber-**GPU NVIDIA** untuk:
1. Menjalankan aplikasi Streamlit + Ollama dengan akselerasi GPU (latensi turun dari ~25 detik di CPU menjadi ~1–4 detik).
2. Meng-upgrade model LLM dari `qwen2.5:1.5b` ke **`qwen2.5:3b`** atau **`qwen2.5:7b`** agar pemahaman Bahasa Indonesia lebih akurat dan bebas halusinasi.
3. Menguji upgrade model embedding dari `intfloat/multilingual-e5-small` ke **`BAAI/bge-m3`** atau **`intfloat/multilingual-e5-large`** sesuai masukan evaluasi dosen, lalu *rebuild* index FAISS.

---

## Prasyarat di Laptop GPU

Pastikan GPU NVIDIA terdeteksi sebelum memulai:
```bash
nvidia-smi
```
- **Rekomendasi VRAM:**
  - VRAM **4 GB** → gunakan **`qwen2.5:3b`**
  - VRAM **6–8 GB atau lebih** → gunakan **`qwen2.5:7b`** (direkomendasikan)

---

## Tahap 1 — Clone / Pull Repository Terbaru

Jika belum clone:
```bash
git clone https://github.com/lilyypages/pkb-jatim-rag-benchmark.git
cd pkb-jatim-rag-benchmark
```

Jika sudah pernah clone:
```bash
git pull origin main
```

---

## Tahap 2 — Upgrade Model Qwen & Jalankan Aplikasi di GPU

### Opsi A: Menggunakan Docker Compose GPU (Direkomendasikan)

1. *(Opsional, jika VRAM ≥ 6 GB ingin pakai `qwen2.5:7b`)*:
   - Ubah `ollama_model` di [`configs/production_selected.yaml`](configs/production_selected.yaml) menjadi `qwen2.5:7b`.
   - Ubah baris `ollama pull qwen2.5:3b` di [`docker-compose.yml`](docker-compose.yml) menjadi `ollama pull qwen2.5:7b`.
2. Jalankan Docker dengan konfigurasi GPU NVIDIA:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
   ```
3. Tunggu `ollama-init` selesai mengunduh model, lalu buka browser di **`http://localhost:8501`**.

### Opsi B: Menggunakan Python & Ollama Lokal (Tanpa Docker)

1. Install dependensi proyek (pastikan PyTorch CUDA terpasang jika ingin embedding/reranker ikut memakai GPU):
   ```bash
   pip install -e .
   ```
2. Unduh model Qwen yang diinginkan di Ollama:
   ```bash
   # Pilih salah satu sesuai VRAM:
   ollama pull qwen2.5:3b
   # atau:
   ollama pull qwen2.5:7b
   ```
3. Pastikan `ollama_model` di [`configs/production_selected.yaml`](configs/production_selected.yaml) sama dengan model yang diunduh (`qwen2.5:3b` atau `qwen2.5:7b`).
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app/streamlit_app.py --server.port 8501
   ```
5. Buka browser di **`http://localhost:8501`** dan pastikan toggle **Mode Cepat (Tanpa Reranker)** dalam keadaan **nonaktif** agar Cross-Encoder Reranker aktif penuh.

---

## Tahap 3 — Upgrade Embedding & Rebuild Index FAISS (Masukan Dosen)

Langkah ini dilakukan untuk menguji apakah penggantian embedding meningkatkan presisi retrieval pada teks regulasi Indonesia.

### 1. Ubah Konfigurasi Embedding
Buka [`configs/retrieval_a2.yaml`](configs/retrieval_a2.yaml) bagian `embedding:` dan pilih salah satu kandidat:

- **Kandidat 1 — `BAAI/bge-m3` (1024-dim, direkomendasikan):**
  ```yaml
  embedding:
    model_name: BAAI/bge-m3
    query_prefix: ""
    passage_prefix: ""
    normalize_embeddings: true
    max_seq_length: 512
    batch_size: 32
    device: auto
  ```
- **Kandidat 2 — `intfloat/multilingual-e5-large` (1024-dim):**
  ```yaml
  embedding:
    model_name: intfloat/multilingual-e5-large
    query_prefix: "query: "
    passage_prefix: "passage: "
    normalize_embeddings: true
    max_seq_length: 512
    batch_size: 32
    device: auto
  ```

### 2. Pastikan File Chunk Tersedia
Folder `data/processed/chunks_heading_aware/chunks.jsonl` tidak ikut di-push ke GitHub. Sebelum *rebuild* index, siapkan file chunk dengan salah satu cara:
- Copy folder `data/processed/chunks_heading_aware/` dari laptop utama, **atau**
- Bangun ulang dari korpus:
  ```bash
  python -m src.ingestion.pdf_parser
  python -m src.ingestion.chunkers --config configs/chunking_a1.yaml
  ```

### 3. Rebuild Index FAISS & BM25 di GPU
```bash
python -m src.retrieval.retriever_pipeline --variants heading_aware
```
*(Di GPU NVIDIA, encoding 8.605 chunk hanya memakan waktu sekitar ~1–3 menit).*

### 4. Bandingkan Skor Retrieval Sebelum vs Sesudah
Jalankan evaluasi A2 pada `dev.jsonl` untuk melihat perbandingan metrik (`Doc Recall@5`, `Doc Recall@10`, `MRR@10`, `nDCG@10`):
```bash
python -m experiments.run_ablations --ablation a1_a2_dev
```
Bandingkan hasilnya dengan baseline `multilingual-e5-small` di [`RINGKASAN_HASIL.md`](RINGKASAN_HASIL.md) (`Doc R@5 = 0,6889`, `nDCG@10 = 0,6180`, `MRR@10 = 0,6026`).

---

## Tahap 4 — Uji Coba Wajib (UAT) & Push Hasil ke GitHub

Setelah aplikasi berjalan di GPU (`http://localhost:8501`), uji daftar pertanyaan berikut dan catat waktu respon + akurasinya:

| No | Pertanyaan Uji | Hasil yang Diharapkan |
| :---: | :--- | :--- |
| 1 | *"saya butuh dokumen apa aja untuk balik nama"* | Menampilkan syarat resmi Bapenda Jatim (STNK, BPKB, KTP, Kwitansi Jual Beli bermaterai, Surat Pelepasan PT, Surat Kuasa, Cek Fisik). |
| 2 | *"saya telat bayar pajak 5 tahun, denda berapa dan butuh dokumen apa?"* | Menjelaskan sanksi keterlambatan + dokumen pajak 5 tahunan tanpa salah baca atau halusinasi SIM. |
| 3 | *"berapa tarif PKB kepemilikan pertama dan opsen PKB di Jawa Timur?"* | Menyebut tarif 1,2% (Perda Jatim No. 8/2023) + Opsen 66% dari pokok PKB. |
| 4 | *"plat saya L 4758 motor vario, pajaknya berapa"* | Ditolak guardrail PII (<0,1 detik) dan diarahkan ke Info PKB Bapenda Jatim. |
| 5 | *"pajak motor tahunan untuk motor vario berapa"* | Tidak mengarang nominal; menjelaskan rumus PKB + Opsen dan mengarahkan ke Kalkulator / Info PKB. |
| 6 | *"hitung estimasi PKB mobil NJKB Rp 200 juta kepemilikan ke-1"* | Memanggil tool kalkulator deterministik dan menampilkan rincian Pokok PKB, Opsen 66%, serta total. |

### Push Pembaruan ke GitHub
Setelah hasil uji memuaskan:
1. Perbarui status item #4 & #5 di [`AUDIT_DAN_CATATAN_REVISI.md`](AUDIT_DAN_CATATAN_REVISI.md).
2. Cek ukuran file `data/indexes/heading_aware/faiss.index` (pastikan `< 100 MB` sebelum di-commit ke GitHub; jika melebihi 100 MB karena dimensi 1024, aktifkan Git LFS atau simpan terpisah).
3. Commit & push:
   ```bash
   git add configs/ AUDIT_DAN_CATATAN_REVISI.md data/indexes/heading_aware/
   git commit -m "Upgrade GPU config (Qwen 3B/7B) and evaluate new embedding index"
   git push origin main
   ```
