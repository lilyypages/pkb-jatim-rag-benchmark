# Laporan Tahap 2 — Document Processing & Eksperimen A1 (Chunking)

**Proyek:** Benchmark & Sistem RAG Regulasi Pajak Kendaraan Bermotor (PKB) Jawa Timur  
**Tanggal Pelaksanaan:** 30 November 2026  
**Status:** Selesai & Terverifikasi (hasil awal A1 tercatat; pemenang final menunggu evaluasi pipeline RAG penuh di Tahap 4–6)

---

## 1. Tujuan Tahap 2

Mengubah seluruh 308 dokumen mentah hasil Tahap 1 (152 PDF dan 156 HTML) menjadi korpus teks bersih yang mempertahankan struktur peraturan perundang-undangan (`BAB`, `Bagian`, `Paragraf`, `Pasal`, `Ayat`, serta heading dokumen panduan/berita Bapenda), lalu membentuk **tiga versi dataset chunking** (Eksperimen A1) beserta index awal dan pengukuran metrik perbandingan terkontrol.

---

## 2. Apa yang Dilakukan

### 2.1. Ekstraksi Teks, Pembersihan, Sanitasi PII, & Deteksi Struktur (`src/ingestion/pdf_parser.py`)
1. **Ekstraksi Multi-Format:**
   - **PDF (152 file):** Diekstrak halaman demi halaman menggunakan **PyMuPDF (`pymupdf`)** dengan *fallback* otomatis ke `pypdf`, sambil menyisipkan penanda halaman (`[[PAGE:N]]`) agar setiap section dan chunk memiliki metadata `page_start` dan `page_end`.
   - **HTML (156 file):** Diekstrak adaptif per portal menggunakan **BeautifulSoup4** (menghapus `<nav>`, `<footer>`, `<script>`, `<style>`, mempertahankan heading `#–####`, list, dan tabel), serta parser khusus **Inertia JSON** untuk portal `jdih.dprd.jatimprov.go.id` (sehingga metadata & uraian Perda Jatim No. 3/2026 terekstrak rapi).
2. **Pembersihan Teks & Sanitasi PII:**
   - Normalisasi Unicode (`NFKC`), perbaikan kata terpotong tanda hubung lintas baris, penghapusan *header/footer* berulang (`- 12 -`, `Halaman X dari Y`, watermark `SALINAN`, URL berulang).
   - Sanitasi pola PII tidak disengaja (`NIK`/nomor HP pribadi) dengan *whitelist* eksplisit untuk kontak layanan resmi Bapenda Jatim (`081130557070`, `(031) 2957070`, `cs@bapenda.jatimprov.go.id`).
3. **Deteksi Struktur Hukum Otomatis:**
   - Mengidentifikasi hierarki `BAB` → `Bagian` → `Paragraf` → `Pasal` → `Ayat` pada dokumen regulasi serta heading Markdown/HTML pada panduan & pengumuman Bapenda.
   - Setiap dokumen disimpan dalam format JSON terstruktur di `data/processed/extracted_text/<doc_id>.json` beserta ringkasan global `extraction_summary.json`.

### 2.2. Implementasi 3 Metode Chunking Eksperimen A1 (`src/ingestion/chunkers.py` & `configs/chunking_a1.yaml`)
Ketiga metode dijalankan pada **korpus dokumen terekstrak yang sama persis**:
- **A1-1 (`fixed`)**: Memotong `clean_text` menggunakan jendela tetap **500 token** dengan *overlap* **64 token** (`data/processed/chunks_fixed/`).
- **A1-2 (`heading_aware`)**: Memotong mengikuti batas struktur dokumen (`BAB` / `Bagian` / `Paragraf` / `Pasal` / `Ayat` atau heading HTML), target **450 token** (maks. **650 token**), menggabungkan judul `BAB` pendek ke pasal pertama, memecah pasal panjang di batas `Ayat`, serta menambahkan *context header* `[Judul | Heading Path]` (`data/processed/chunks_heading_aware/`).
- **A1-3 (`hierarchical`)**: Membangun pohon 2 level **Parent–Child** (`data/processed/chunks_hierarchical/`):
  - **Parent (`parents.jsonl`)**: Blok konteks luas (~1.100 token maks.) mengelompokkan pasal-pasal dalam satu `BAB` yang sama.
  - **Child (`chunks.jsonl`)**: Potongan presisi tinggi (~250 token target, *overlap* 40 token) yang terhubung ke parent melalui `parent_id` dan `child_ids`.

### 2.3. Pengujian Unit & Evaluasi Awal A1
- Menulis 5 pengujian unit di `tests/test_chunkers.py` (sanitasi PII, deteksi BAB/Pasal/Ayat, metadata A1-1, preservasi Pasal A1-2, dan integritas relasi parent-child A1-3) — seluruh **5/5 test lulus (`pytest`)**.
- Mengimplementasikan `src/retrieval/bm25_store.py` dan membangun **3 index BM25** pada `data/indexes/{fixed,heading_aware,hierarchical}/bm25.pkl`.
- Menjalankan evaluasi awal A1 melalui `experiments/run_ablations.py --ablation a1_stage2_prelim` menggunakan **15 probe query representatif PKB Jawa Timur** dengan kriteria *evidence* yang sama pada ketiga versi chunking.

---

## 3. Hasil Tahap 2

### 3.1. Hasil Ekstraksi & Preprocessing Korpus
| Metrik Ekstraksi | Hasil |
| :--- | :--- |
| Dokumen terdaftar / berhasil diproses | **308 / 308** (`0 error`) |
| Distribusi extractor | `pymupdf` (152), `html_bs4` (154), `html_inertia_dprd` (2) |
| Total halaman diproses | **9.770 halaman** |
| Total teks bersih | **15.950.103 karakter** / **2.148.728 kata** |
| Dokumen berstruktur hukum terdeteksi | **102 dokumen** |
| Total elemen struktur terdeteksi | **951 BAB**, **8.465 Pasal**, **7.509 Ayat**, **11.023 section** |
| Indikasi PDF hasil scan (*image-only / low text*) | **10 PDF** (8 di antaranya menghasilkan 0 token tanpa OCR, sehingga **300 dokumen unik** aktif masuk ke seluruh 3 dataset chunking A1) |

### 3.2. Hasil Awal Eksperimen A1 (Perbandingan 3 Metode Chunking)
Diukur menggunakan korpus yang sama (300 dokumen aktif), index BM25 per varian, dan 15 *probe query* PKB Jatim yang sama (`experiments/runs/dev/a1_stage2_preliminary.json`):

| Varian A1 | Jumlah Chunk | Ukuran JSONL | Ukuran Index BM25 | Rata-rata Token / Chunk | Cakupan Metadata BAB/Pasal | Passage Recall@5 | Passage Recall@10 | MRR@10 | Avg Context Length (Top-5) | Latensi BM25 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1-1 (`fixed`)** | 6.531 | 22,95 MB | 34,49 MB | 488,0 | 38,91% | 0,8667 | 0,9333 | 0,7874 | 1.937,9 tok | 35,27 ms |
| **A1-2 (`heading_aware`)** | 8.605 | 25,36 MB | 36,10 MB | 363,0 | **92,97%** | 0,8667 | 0,9333 | 0,8429 | **1.288,1 tok** | 54,68 ms |
| **A1-3 (`hierarchical` — child)** | 14.711 child (+3.858 parent) | 54,91 MB | 68,09 MB | 239,3 | 92,54% | **0,9333** | 0,9333 | 0,8800 | **974,6 tok** | 84,95 ms |
| **A1-3 (`hierarchical` — parent expanded)** | 14.711 child (+3.858 parent) | 54,91 MB | 68,09 MB | 769,5 (parent) | 92,54% | **0,9333** | 0,9333 | **0,8833** | 2.562,0 tok | 85,85 ms |

### 3.3. Analisis Temuan Awal A1 (Belum Penetapan Pemenang Final)
1. **Preservasi Struktur & Sitasi (`BAB`/`Pasal`):** `heading_aware` (**92,97%**) dan `hierarchical` (**92,54%**) jauh mengungguli `fixed` (**38,91%**) dalam menjaga metadata pasal/bab untuk keperluan sitasi hukum yang presisi.
2. **Passage Recall & Ranking (MRR@10):** `hierarchical` mencapai **Passage Recall@5 tertinggi (0,9333)** dan **MRR@10 tertinggi (0,8800–0,8833)** karena potongan *child* (~239 token) lebih fokus pada frasa spesifik, diikuti `heading_aware` (`0,8429`) dan `fixed` (`0,7874`).
3. **Trade-off Index Size & Context Length:**
   - `heading_aware` menawarkan keseimbangan efisiensi paling baik: ukuran index hanya +4,7% dibanding `fixed` (36,10 MB vs 34,49 MB), namun konteks Top-5 jauh lebih ringkas (`1.288,1` vs `1.937,9` token).
   - `hierarchical` memiliki ukuran penyimpanan & index hampir **2× lebih besar** (`68,09 MB`), dan mode *parent-expanded* memperluas konteks Top-5 menjadi `2.562,0` token (berpotensi menguatkan *Groundedness* tetapi perlu diuji terhadap *context budget* A7).
4. **Groundedness:** Metrik *Groundedness* berbasis LLM akan diukur secara resmi setelah ketiga versi chunking diindeks ke Vector DB (Tahap 3) dan dievaluasi bersama pipeline RAG B2–B6 pada benchmark 100+ query (Tahap 4–6).

---

## 4. Peta Lokasi File & Artefak Tahap 2

| Kategori | Path File / Folder | Isi / Fungsi |
| :--- | :--- | :--- |
| **Teks Hasil Ekstraksi** | `data/processed/extracted_text/` | 308 file JSON teks bersih & struktur `BAB`/`Pasal`/`Ayat` + `extraction_summary.json` |
| **Dataset A1-1 (Fixed)** | `data/processed/chunks_fixed/` | `chunks.jsonl` (6.531 chunks, 22,95 MB) + `stats.json` |
| **Dataset A1-2 (Heading-Aware)** | `data/processed/chunks_heading_aware/` | `chunks.jsonl` (8.605 chunks, 25,36 MB) + `stats.json` |
| **Dataset A1-3 (Hierarchical)** | `data/processed/chunks_hierarchical/` | `chunks.jsonl` (14.711 children) + `parents.jsonl` (3.858 parents) + `stats.json` |
| **Index BM25 Awal (3 Varian)** | `data/indexes/{fixed,heading_aware,hierarchical}/bm25.pkl` | Index leksikal BM25 untuk masing-masing strategi A1 |
| **Hasil Awal Eksperimen A1** | `experiments/runs/dev/a1_stage2_preliminary.json` | Log metrik awal Passage Recall, MRR, Index Size, dan Context Length |
| **Konfigurasi A1** | `configs/chunking_a1.yaml` & `configs/ablations/a1_chunking.yaml` | Parameter terkontrol 3 metode chunking |
| **Kode Sumber Tahap 2** | `src/ingestion/pdf_parser.py`, `src/ingestion/chunkers.py`, `src/retrieval/bm25_store.py`, `experiments/run_ablations.py` | Pipeline parsing, chunking A1, BM25 store, dan runner ablasi |
| **Pengujian Otomatis** | `tests/test_chunkers.py` | 5 unit test (seluruhnya lulus via `pytest`) |
| **Laporan Tahap 2** | `docs/final_report/tahap_2_document_processing_a1.md` | Dokumen laporan ini |

---

## 5. Kesimpulan & Keputusan yang Diambil

- **Hasil Preprocessing:** Seluruh **308/308 dokumen** berhasil diekstrak (`0 error`) dengan preservasi struktur hukum (`951 BAB`, `8.465 Pasal`, `7.509 Ayat`) dan sanitasi PII otomatis; tepat **300 dokumen** berisi teks aktif yang masuk ke ketiga varian A1 (8 PDF scan non-teks dicatat transparan).
- **Keputusan Tahap 2 → Tahap 3:** Sesuai prinsip eksperimen terkontrol, ketiga versi chunking (`fixed`, `heading_aware`, `hierarchical`) **semuanya dibawa ke Tahap 3** untuk diindeks ke Vector DB (FAISS) dan BM25.
- **Konfirmasi Pemenang A1 (pasca uji `dev.jsonl` Tahap 5):** Pada evaluasi resmi 45 query terjawab `dev.jsonl` (`experiments/runs/dev/a1_a2_official_dev.json`), **`heading_aware` (A1-2) ditetapkan sebagai strategi chunking terpilih untuk B3–B6** karena unggul di seluruh metrik retrieval (`Doc R@10 = 0,6444`, `Passage R@10 = 0,5889`, `nDCG@10 = 0,5570`, `MRR@10 = 0,5537`), menjaga **92,97%** metadata `BAB`/`Pasal`, dan menghemat ~38% panjang konteks dibanding `fixed` (`1.414,6` vs `2.279,9` token). Sementara `fixed` tetap dipertahankan khusus untuk baseline **B2 (Naive RAG)**.

