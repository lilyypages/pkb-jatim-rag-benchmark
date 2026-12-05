# Laporan Tahap 3 — Embedding & Vector Database (Persiapan A2 Retrieval)

**Proyek:** Benchmark & Sistem RAG Regulasi Pajak Kendaraan Bermotor (PKB) Jawa Timur  
**Tanggal Pelaksanaan:** 30 November 2026  
**Status:** Selesai & Terverifikasi (seluruh 3 index Vector DB + 3 index BM25 + 4 metode retrieval A2 aktif dan teruji)

---

## 1. Tujuan Tahap 3

Membangun representasi vektor semantik dan infrastruktur pencarian dokumen terpadu yang melayani ketiga varian dataset chunking dari Tahap 2 (`fixed`, `heading_aware`, `hierarchical`) serta menyediakan **empat metode pencarian** untuk Eksperimen A2:
1. **Dense Retrieval** (pencarian kemiripan semantik berbasis FAISS)
2. **BM25** (pencarian kata kunci eksak berbasis `BM25Okapi`)
3. **Hybrid Retrieval** (gabungan Dense + BM25 via *Weighted Reciprocal Rank Fusion*)
4. **Hybrid Retrieval + Reranking** (Hybrid RRF dilanjutkan *Cross-Encoder Multilingual Reranking*)

---

## 2. Keputusan Arsitektur (ADR 001) & Implementasi

Keputusan pemilihan komponen teknologi setara didokumentasikan secara resmi pada `docs/adr/001-embedding-and-vectordb.md`:

| Komponen | Teknologi Terpilih | Spesifikasi / Alasan | File Implementasi |
| :--- | :--- | :--- | :--- |
| **Embedding Model** | `intfloat/multilingual-e5-small` | Keluarga *multilingual-e5* (118M param, **384 dimensi**, `max_seq_length=512`, prefix `query: ` / `passage: `, L2-normalized), efisien pada CPU 12-core & *config-driven* untuk swap ke `BAAI/bge-m3` di GPU | `src/retrieval/embedder.py` |
| **Vector Database** | **FAISS (`faiss-cpu`)** | `IndexFlatIP` atas vektor ter-normalisasi L2 (*exact cosine similarity*, deterministik untuk *repeatability*), menyimpan metadata JSONL + lookup parent-child + metadata filtering (`doc_type`, `year`, `validity_status`, `jurisdiction`, `exclude_statuses`) | `src/retrieval/vector_store.py` |
| **Keyword Search** | **BM25 (`rank-bm25`)** | `BM25Okapi` untuk akurasi tinggi pada nomor pasal, nomor perda/pergub/UU, dan istilah hukum spesifik | `src/retrieval/bm25_store.py` |
| **Reranker** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Cross-encoder multilingual (dilatih mMARCO termasuk Bahasa Indonesia, `max_length=512`), pluggable untuk `BAAI/bge-reranker-v2-m3` | `src/retrieval/reranker.py` |
| **Retrieval Pipeline** | `RetrieverPipeline` | Antarmuka terpadu 4 metode A2 (`dense`, `bm25`, `hybrid`, `hybrid_rerank`), *Weighted RRF* (`k=60`, bobot Dense 0,55 / BM25 0,45), filter metadata, & ekspansi parent | `src/retrieval/retriever_pipeline.py` |
| **Metrik Retrieval** | `retrieval_metrics.py` | Implementasi `passage_recall_at_k`, `hit_rate_at_k`, `ndcg_at_k`, dan `mrr_at_k` | `src/evaluation/retrieval_metrics.py` |

---

## 3. Hasil Pembangunan Vector DB & Keyword Index (`data/indexes/`)

Seluruh **29.847 chunk** lintas tiga varian A1 telah di-encode dan disimpan permanen beserta `data/indexes/index_manifest.json`:

| Varian A1 | Jumlah Vektor (384-dim) | Parent Blocks | Ukuran `faiss.index` | Ukuran `metadata.jsonl` | Ukuran `parents.jsonl` | Ukuran `bm25.pkl` | **Total Ukuran Index** | Waktu Encode CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fixed`** (`data/indexes/fixed/`) | 6.531 | 0 | 9,57 MB | 22,95 MB | 0,00 MB | 34,49 MB | **67,00 MB** | 1.147,1 dtk |
| **`heading_aware`** (`data/indexes/heading_aware/`) | 8.605 | 0 | 12,61 MB | 25,36 MB | 0,00 MB | 36,10 MB | **74,06 MB** | 1.227,1 dtk |
| **`hierarchical`** (`data/indexes/hierarchical/`) | 14.711 | 3.858 | 21,55 MB | 33,44 MB | 21,46 MB | 68,09 MB | **144,55 MB** | 2.676,7 dtk |

---

## 4. Hasil Verifikasi Awal 4 Metode Retrieval A2

Verifikasi dilakukan menggunakan `experiments/run_ablations.py --ablation a2_stage3_prelim --variant heading_aware` pada 15 *probe query* PKB Jatim yang sama (`experiments/runs/dev/a2_stage3_preliminary_heading_aware.json`):

| Metode Retrieval (A2) | Passage Recall@5 | Passage Recall@10 | nDCG@10 | MRR@10 | Rata-rata Latensi / Query (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A2-1: `dense`** (`multilingual-e5-small` + FAISS) | 0,8000 | 0,8667 | 0,7245 | 0,7289 | **36,83 ms** |
| **A2-2: `bm25`** (`BM25Okapi`) | 0,8667 | 0,9333 | 0,8340 | 0,8429 | 94,22 ms |
| **A2-3: `hybrid`** (Weighted RRF Dense + BM25) | **0,9333** | **0,9333** | **0,8613** | **0,8556** | **110,46 ms** |
| **A2-4: `hybrid_rerank`** (Hybrid + `mmarco-mMiniLMv2`) | 0,8667 | 0,8667 | 0,8010 | 0,7800 | 4.175,76 ms |

### Pengujian Fungsional Tambahan
- **Metadata Filtering (`exclude_statuses=["dicabut"]`, `doc_type="perda_provinsi_jatim"`):** Terverifikasi lulus — seluruh hasil top-5 mematuhi filter tanpa mengembalikan regulasi berstatus `dicabut`.
- **Hierarchical Parent Expansion (`variant="hierarchical"`, `expand_parent=True`):** Terverifikasi lulus — pencarian presisi pada *child* chunk otomatis mengembalikan blok *parent* terdeduplikasi (~728 token pada sampel uji).

### Temuan Awal Tahap 3 (Untuk Diuji Penuh pada Benchmark Resmi Tahap 5–6)
1. **Sinergi Hybrid RRF:** Menggabungkan pencarian semantik (`dense`) dan leksikal (`bm25`) menghasilkan lonjakan tertinggi pada seluruh metrik (`Recall@5` naik ke **0,9333**, `nDCG@10` **0,8613**, `MRR@10` **0,8556**) dengan overhead latensi sangat rendah (**110,46 ms**).
2. **Keunggulan BM25 atas Pure Dense pada Kueri Nomor Regulasi:** Pada domain hukum PKB (yang sering menyebut nomor peraturan spesifik seperti *Perda 8 Tahun 2023* atau *Permendagri 11 Tahun 2026*), BM25 sangat membantu mengunci dokumen sasaran.
3. **Trade-off Reranker pada CPU & Domain Hukum:** Cross-encoder multilingual generik (`mmarco-mMiniLMv2`) menambah latensi ~4,06 detik/kueri di CPU dan pada *probe* awal sedikit menurunkan skor kueri berbasis nomor regulasi eksak. Pengujian lengkap pada benchmark 100+ query (`dev.jsonl` / `test_locked.jsonl`) di Tahap 5–6 (termasuk kueri parafrase/awam & *multi-hop*) akan menentukan posisi Pareto optimal antara `hybrid` dan `hybrid_rerank`.

---

## 5. Peta Lokasi File & Artefak Tahap 3

| Kategori | Path File / Folder | Isi / Fungsi |
| :--- | :--- | :--- |
| **ADR Arsitektur** | `docs/adr/001-embedding-and-vectordb.md` | Justifikasi pemilihan `multilingual-e5-small`, FAISS, BM25, RRF, dan `mmarco-mMiniLMv2` |
| **Konfigurasi A2** | `configs/retrieval_a2.yaml` & `configs/ablations/a2_retrieval.yaml` | Parameter embedding, FAISS, reranker, bobot RRF, dan spesifikasi eksperimen A2 |
| **Vector DB & Keyword Index** | `data/indexes/{fixed,heading_aware,hierarchical}/` | Berisi `faiss.index`, `metadata.jsonl`, `vector_store_info.json`, `bm25.pkl`, serta `parents.jsonl` (untuk `hierarchical`) |
| **Manifest Index** | `data/indexes/index_manifest.json` | Versi model embedding/reranker, dimensi (384), jumlah vektor, dan ukuran seluruh index |
| **Kode Retrieval** | `src/retrieval/{embedder,vector_store,bm25_store,reranker,retriever_pipeline}.py` | Implementasi lengkap 4 metode A2 + metadata filter + parent expansion |
| **Metrik Retrieval** | `src/evaluation/retrieval_metrics.py` | Recall@K, Hit@K, nDCG@K, MRR@K |
| **Log Verifikasi Awal A2** | `experiments/runs/dev/a2_stage3_preliminary_heading_aware.json` | Hasil awal perbandingan 4 metode A2 pada 15 probe query |
| **Laporan Tahap 3** | `docs/final_report/tahap_3_embedding_and_vectordb.md` | Dokumen laporan ini |

---

## 6. Kesimpulan & Keputusan yang Diambil

- **Keputusan Infrastruktur (ADR 001):** Stack retrieval resmi menggunakan `intfloat/multilingual-e5-small` (384-dim) + **FAISS (`IndexFlatIP` cosine eksak)** + **BM25 (`BM25Okapi`)** + **Weighted RRF** + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Seluruh **29.847 vektor** untuk 3 varian A1 tersimpan lokal (tanpa Docker) dan tercatat pada `data/indexes/index_manifest.json`.
- **Keputusan Metode Retrieval A2 (pasca uji `dev.jsonl` Tahap 5):**
  - **`hybrid_rerank` (A2-4) ditetapkan sebagai metode retrieval utama untuk B3–B6** karena mencetak skor tertinggi pada seluruh 6 metrik kualitas di `dev.jsonl` (`Doc R@5 = 0,6889`, `Doc R@10 = 0,7222`, `Passage R@10 = 0,6333`, `nDCG@10 = 0,6180`, `MRR@10 = 0,6026`), termasuk melipatgandakan recall pertanyaan awam/tidak detail dibanding BM25.
  - **`hybrid` tanpa rerank (A2-3)** ditetapkan sebagai **fallback latensi rendah (~92 ms)** untuk mekanisme `app/api/fallback.py` di Tahap 7 apabila reranker mengalami timeout atau beban tinggi di CPU.
  - **`dense` (A2-1)** tetap digunakan pada baseline **B2 (Naive RAG)**.

