# Laporan Tahap 5 — Benchmark Preparation (200 Query: Formal + Kasual), Anti-Leakage Lock, & Evaluasi Resmi A1–A2 (`dev.jsonl`)

**Proyek:** Benchmark & Sistem RAG Regulasi Pajak Kendaraan Bermotor (PKB) Jawa Timur  
**Tanggal Pelaksanaan:** 30 November 2026  
**Status:** Selesai & Terkunci Kriptografis (`split_manifest.sha256` valid, `10/10` unit test anti-leakage lulus)

---

## 1. Tujuan Tahap 5

Menyusun dataset benchmark resmi yang **substansial dan realistis (200 query unik)** beserta `expected_answer`, `evidence`, `relevant_chunks`, dan `qrels.jsonl`, mencakup baik **pertanyaan hukum formal/detail** maupun **pertanyaan masyarakat sehari-hari yang singkat/tidak detail** (`casual_non_detail`), mengunci pembagian `train`/`dev`/`test_locked` dengan SHA-256, serta mengukur hasil resmi Ablasi A1 & A2 pada `dev.jsonl`.

---

## 2. Komposisi Dataset Benchmark (200 Query Unik)

### 2.1. Distribusi Kategori, Gaya Query (`formal` vs `casual_non_detail`), & Split Stratified
| Kategori Query | `formal` (120) | `casual_non_detail` (80) | **Total (200)** | `train.jsonl` (70) | `dev.jsonl` (50) | `test_locked.jsonl` (80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy` (Faktual langsung) | 28 | 16 | **44** | 16 | 11 | 17 |
| `procedural` (Prosedur Samsat/Bapenda) | 24 | 16 | **40** | 14 | 10 | 16 |
| `multi_hop` (Sintesis ≥ 2 dokumen/pasal) | 20 | 12 | **32** | 11 | 8 | 13 |
| `temporal` (Tanggal berlaku, dicabut, periodik) | 16 | 12 | **28** | 10 | 7 | 11 |
| `conflict` (Amandemen & konflik antar versi) | 10 | 8 | **18** | 7 | 4 | 7 |
| `calculation` (Rumus & simulasi PKB/BBNKB/Opsen) | 10 | 8 | **18** | 6 | 5 | 7 |
| `unanswerable` (No-evidence / PII / OOS — wajib *abstain*) | 12 | 8 | **20** | 6 | 5 | 9 |
| **Total** | **120 (60%)** | **80 (40%)** | **200 (100%)** | **70 (35%)** | **50 (25%)** | **80 (40%)** |

### 2.2. Hasil Audit Deduplikasi, Anti-Leakage, & Integritas
| Pemeriksaan | Hasil |
| :--- | :--- |
| Total query unik | **200 query** (2× batas minimum 100 query) |
| Duplikat eksak & *near-duplicate* (`TF-IDF cosine >= 0,85`) | **0** |
| Maksimum kemiripan berpasangan (seluruh 19.900 pasangan) | **0,4968** (`pkb_q_077` vs `pkb_q_095`) |
| Maksimum kemiripan lintas-split (`train` vs `test_locked`) | **0,4968** |
| Total entri `qrels.jsonl` | **282 baris** (262 *evidence* terverifikasi pada **54 dokumen unik** + 20 penanda `unanswerable`) |
| Validitas `split_manifest.sha256` | **Valid (0 error)** |
| Unit test (`pytest tests/test_chunkers.py tests/test_no_leakage.py`) | **10 / 10 passed** |

---

## 3. Hasil Resmi Ablasi A1 & A2 pada `dev.jsonl` (`45` Query Terjawab)

Disimpan pada `experiments/runs/dev/a1_a2_official_dev.json` (`test_locked.jsonl` tetap 100% tidak disentuh):

### 3.1. Ablasi A1 — Strategi Chunking (Retrieval Kontrol = `hybrid`)
| Varian A1 | Doc R@5 | Doc R@10 | Passage R@5 | Passage R@10 | nDCG@10 | MRR@10 | Avg Context Top-5 | Latensi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1-1: `fixed`** | 0,5963 | 0,6185 | 0,4444 | 0,4778 | 0,5245 | 0,5154 | 2.279,9 tok | **75,69 ms** |
| **A1-2: `heading_aware`** | **0,6000** | **0,6444** | **0,4889** | **0,5889** | **0,5570** | **0,5537** | **1.414,6 tok** | 92,57 ms |
| **A1-3: `hierarchical` (parent expanded)** | 0,5296 | 0,5741 | 0,4667 | 0,5222 | 0,5129 | 0,5152 | 3.570,7 tok | 145,05 ms |

### 3.2. Ablasi A2 — Metode Retrieval (Chunking Kontrol = `heading_aware`)
| Metode A2 | Doc R@5 | Doc R@10 | Passage R@5 | Passage R@10 | nDCG@10 | MRR@10 | Avg Context Top-5 | Latensi (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A2-1: `dense`** | 0,5778 | 0,6111 | 0,4667 | 0,5556 | 0,5090 | 0,5015 | **1.203,1 tok** | **21,08 ms** |
| **A2-2: `bm25`** | 0,5222 | 0,6000 | 0,4333 | 0,5222 | 0,4992 | 0,4865 | 1.898,8 tok | 50,01 ms |
| **A2-3: `hybrid` (RRF)** | 0,6000 | 0,6444 | 0,4889 | 0,5889 | 0,5570 | 0,5537 | 1.414,6 tok | 91,72 ms |
| **A2-4: `hybrid_rerank`** | **0,6889** | **0,7222** | **0,5667** | **0,6333** | **0,6180** | **0,6026** | 1.840,1 tok | 3.888,61 ms |

### 3.3. Analisis Ketahanan: Pertanyaan Formal/Detail vs Kasual/Tidak Detail (`heading_aware`)
| Gaya Pertanyaan | Metode | Doc R@5 | Doc R@10 | Passage R@5 | Passage R@10 | nDCG@10 | MRR@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`formal`** (27 query) | `bm25` | 0,6481 | 0,7407 | 0,5926 | 0,6667 | 0,6307 | 0,6204 |
| | `dense` | 0,6667 | 0,6667 | 0,5370 | 0,6111 | 0,5743 | 0,5784 |
| | `hybrid` | 0,6667 | 0,6852 | 0,5741 | 0,6481 | 0,5925 | 0,5957 |
| | **`hybrid_rerank`** | **0,7593** | **0,7963** | **0,6481** | **0,6852** | **0,7179** | **0,7222** |
| **`casual_non_detail`** (18 query) | `bm25` | 0,3333 | 0,3889 | 0,1944 | 0,3056 | 0,3020 | 0,2858 |
| | `dense` | 0,4444 | 0,5278 | 0,3611 | 0,4722 | 0,4111 | 0,3861 |
| | `hybrid` | 0,5000 | 0,5833 | 0,3611 | 0,5000 | **0,5038** | **0,4907** |
| | **`hybrid_rerank`** | **0,5833** | **0,6111** | **0,4444** | **0,5556** | 0,4682 | 0,4231 |

### Temuan Kritis untuk Tahap 4 (RAG B0–B6)
1. **Kelemahan BM25 pada Pertanyaan Awam/Tidak Detail:** Saat pengguna bertanya singkat tanpa menyebut nomor Perda/Pasal (`casual_non_detail`), `Passage R@5` BM25 anjlok dari `0,5926` → `0,1944` (-39,8 poin). Pencarian semantik + reranker (`hybrid_rerank`) langsung melipatgandakannya ke `0,4444` (`Doc R@10 = 0,6111`).
2. **Urgensi B4 (Query Planner & Query Expansion):** Gap tersisa antara `formal` (`0,7593`) dan `casual_non_detail` (`0,5833`) membuktikan perlunya **Query Rewriting/Expansion** di B4 agar bahasa awam (*"ganti plat"*, *"motor bekas"*, *"balik nama"*) diterjemahkan otomatis ke terminologi regulasi PKB Jatim.
3. **Kemenangan Konsisten `heading_aware` + `hybrid_rerank`:** Pada benchmark 200 query ini, `heading_aware` unggul di seluruh metrik A1 sambil menghemat konteks (`1.415` vs `2.280` & `3.571` token), dan `hybrid_rerank` unggul mutlak pada seluruh 6 metrik A2 (`Doc R@5 = 0,6889`, `Passage R@10 = 0,6333`, `nDCG@10 = 0,6180`, `MRR@10 = 0,6026`).

---

## 4. Peta Lokasi Artefak Tahap 5

- [docs/annotation_guidelines.md](../annotation_guidelines.md)
- [data/benchmark/queries_all.jsonl](../../data/benchmark/queries_all.jsonl) (200 query: 120 formal + 80 casual)
- [data/benchmark/qrels.jsonl](../../data/benchmark/qrels.jsonl) (282 entri terverifikasi)
- [data/benchmark/dedup_report.json](../../data/benchmark/dedup_report.json)
- `data/benchmark/splits/` (`train.jsonl`: 70, `dev.jsonl`: 50, `test_locked.jsonl`: 80)
- [data/benchmark/split_manifest.sha256](../../data/benchmark/split_manifest.sha256)
- [tests/test_no_leakage.py](../../tests/test_no_leakage.py) (`10/10 passed`)
- [experiments/runs/dev/a1_a2_official_dev.json](../../experiments/runs/dev/a1_a2_official_dev.json)

---

## 5. Kesimpulan & Keputusan yang Diambil

- **Keputusan Dataset Benchmark:** Dataset resmi dikunci pada **200 query unik** (`120 formal` + `80 casual_non_detail`) lintas 7 kategori dengan **282 `qrels`** terverifikasi, `0` duplikat, `max cosine = 0,4968`, dan split stratified `train=70 / dev=50 / test_locked=80` yang terkunci oleh `split_manifest.sha256`.
- **Keputusan Konfigurasi dari Hasil `dev.jsonl` untuk Tahap 4:**
  1. **A1 (Chunking):** **`heading_aware`** dipilih untuk B3–B6 (`fixed` khusus baseline B2).
  2. **A2 (Retrieval):** **`hybrid_rerank`** dipilih untuk B3–B6 (`dense` khusus baseline B2; `hybrid` sebagai fallback cepat).
  3. **Temuan Bahasa Kasual → Motivasi B4:** Penurunan recall pada query `casual_non_detail` ditangani melalui *Casual-to-Legal Query Expansion* dan *Adaptive Policy* di **B4 (`src/rag/query_planner.py`)** pada Tahap 4.
- **Kunci Anti-Leakage:** `test_locked.jsonl` (80 query) tetap dikunci dan hanya dievaluasi sekali pada tahap evaluasi final (Tahap 6) dengan validasi otomatis `verify_test_lock()`.

