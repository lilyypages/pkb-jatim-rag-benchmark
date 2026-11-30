# ADR 001: Pemilihan Embedding Model, Vector Database, Keyword Index, dan Reranker

## Status
Accepted (30 November 2026)

## Konteks
Tahap 3 penelitian **RAG PKB Jawa Timur** mengharuskan pembangunan infrastruktur pencarian semantik dan leksikal untuk 3 varian dataset chunking dari Eksperimen A1 (`fixed`: 6.531 chunks; `heading_aware`: 8.605 chunks; `hierarchical`: 14.711 child chunks + 3.858 parent chunks — total **29.847 unit terindeks**), serta empat metode retrieval untuk Eksperimen A2:
1. Dense Retrieval
2. BM25 (Keyword Search)
3. Hybrid Retrieval (Dense + BM25 via Reciprocal Rank Fusion)
4. Hybrid Retrieval + Multilingual Cross-Encoder Reranking

Lingkungan eksekusi lokal penelitian adalah **CPU 12-core, 15,69 GB RAM, tanpa GPU CUDA (`torch 2.13.0+cpu`)**. Keputusan arsitektur harus menyeimbangkan kualitas retrieval Bahasa Indonesia (teks hukum & layanan publik), reproduksibilitas eksak, ukuran index, dan kelayakan waktu komputasi lokal.

---

## Keputusan

### 1. Model Embedding: `intfloat/multilingual-e5-small` (Alternatif Setara: `BAAI/bge-m3`, `intfloat/multilingual-e5-base`)
- **Alasan Pemilihan:**
  - Termasuk dalam keluarga **multilingual-e5** yang mendukung 100+ bahasa termasuk Bahasa Indonesia dengan protokol asimetris `query: ` / `passage: `.
  - Berukuran ringkas (**118M parameter, dimensi 384**), ~5–8× lebih cepat pada CPU 12-core dibanding `BAAI/bge-m3` (568M parameter, 1024-dim) dan menghasilkan ukuran index vektor ~2,67× lebih hemat ruang.
  - Wrapper `src/retrieval/embedder.py` bersifat *config-driven* (`configs/retrieval_a2.yaml`), sehingga perpindahan ke `BAAI/bge-m3` atau `intfloat/multilingual-e5-base` pada lingkungan GPU tidak memerlukan perubahan kode.

### 2. Vector Database: `FAISS` (`faiss-cpu`, `IndexFlatIP` dengan L2-normalized embeddings) (Alternatif Setara: `ChromaDB`, `Qdrant`)
- **Alasan Pemilihan:**
  - `IndexFlatIP` atas vektor ter-normalisasi L2 menghasilkan **exact cosine similarity** (*zero approximation variance*), krusial untuk eksperimen ablasi A1–A2 dan pengujian *repeatability* yang deterministik.
  - Tidak memerlukan proses server/daemon terpisah, mudah direproduksi via file lokal (`faiss.index` + `metadata.jsonl`), dan sangat cepat untuk skala ~6.500–15.000 vektor per varian (<5 ms per kueri).
  - Mendukung *metadata filtering* terstruktur (`doc_type`, `year`, `validity_status`, `jurisdiction`) serta ekspansi konteks *parent-child* untuk A1-3 (`hierarchical`).

### 3. Keyword Search: `BM25` (`rank-bm25`, `BM25Okapi`)
- **Alasan Pemilihan:**
  - Sangat kuat untuk pencocokan istilah hukum eksak seperti nomor peraturan (`Perda 8 Tahun 2023`, `UU 1 Tahun 2022`, `Pasal 5`, `Permendagri 11 Tahun 2026`, `BBNKB`, `Opsen PKB`, `STNK`).
  - Sudah dibangun dan diverifikasi untuk seluruh 3 varian A1 pada Tahap 2 (`data/indexes/{fixed,heading_aware,hierarchical}/bm25.pkl`).

### 4. Hybrid Fusion: Reciprocal Rank Fusion (`RRF`, `k=60`)
- **Alasan Pemilihan:**
  - Menggabungkan peringkat Dense (skala cosine `[-1, 1]`) dan BM25 (skala tak terbatas `[0, ∞)`) secara *scale-invariant* tanpa kalibrasi bobot sensitif domain, sekaligus tetap mendukung bobot konfigura (`dense_weight`, `bm25_weight`).

### 5. Multilingual Cross-Encoder Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Alternatif Setara: `BAAI/bge-reranker-v2-m3`)
- **Alasan Pemilihan:**
  - Model *cross-encoder* multilingual yang dilatih khusus pada **mMARCO** (mencakup Bahasa Indonesia) untuk *passage reranking*.
  - Berukuran ringan (118M parameter), mampu melakukan reranking top-25 kandidat pada CPU dalam <1 detik per kueri, dengan arsitektur *pluggable* di `src/retrieval/reranker.py` jika ingin beralih ke `BAAI/bge-reranker-v2-m3` di GPU.

---

## Konsekuensi
- **Positif:** Seluruh 3 index vektor (FAISS) dan 3 index BM25 dapat dibangun dan diuji 100% lokal, cepat, deterministik, dengan jejak disk & RAM rendah.
- **Trade-off:** Panjang konteks encoder `multilingual-e5-small` adalah 512 token (cukup untuk chunk rata-rata 239–488 token; bagian yang melebihi 512 token pada potongan panjang akan ter-truncate saat encoding, yang justru menjadi sinyal menarik dalam perbandingan A1-1 vs A1-2 vs A1-3).
- **Mitigasi:** Seluruh versi model, dimensi, dan ukuran index dicatat eksplisit pada `data/indexes/index_manifest.json` untuk audit reproduksibilitas.
