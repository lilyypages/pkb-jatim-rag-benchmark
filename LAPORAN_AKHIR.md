# LAPORAN AKHIR PENELITIAN & PENGEMBANGAN SISTEM

## Perancangan, Evaluasi Benchmark, dan Implementasi *Guarded Agentic Retrieval-Augmented Generation (RAG)* untuk Regulasi dan Layanan Pajak Kendaraan Bermotor (PKB) Provinsi Jawa Timur

**Repositori:** `https://github.com/lilyypages/pkb-jatim-rag-benchmark`  
**Tanggal Penyusunan:** 6 Desember 2026  
**Status Proyek:** Tahap 1–6 Selesai & Terverifikasi (`32/32` unit test lulus) · Tahap 7 Berjalan Lokal (UAT Iterasi 1 selesai, terbuka untuk penyempurnaan pertanyaan spesifik pada Iterasi 2)

---

## Abstrak

Peraturan Pajak Kendaraan Bermotor (PKB) di Provinsi Jawa Timur mengalami perubahan struktural yang signifikan sejak disahkannya **UU Nomor 1 Tahun 2022 tentang HKPD**, **PP Nomor 35 Tahun 2023**, **Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 tentang PDRD** (dengan pemberlakuan **Opsen PKB & Opsen BBNKB sebesar 66%** mulai 5 Januari 2025), serta perubahan sebagian melalui **Perda Provinsi Jawa Timur Nomor 3 Tahun 2026**. Kompleksitas lintas-regulasi (status *berlaku*, *diubah*, *dicabut*, dan *berlaku periodik*), kebutuhan perhitungan tarif progresif yang presisi, serta kesenjangan bahasa antara pertanyaan masyarakat yang kasual dengan naskah hukum formal menyebabkan model bahasa (*Large Language Model* / LLM) generik rentan mengalami halusinasi, kekeliruan sitasi, dan kebocoran data pribadi (PII).

Penelitian ini membangun **korpus resmi terverifikasi SHA-256 sebanyak 308 dokumen** (152 PDF dan 156 HTML, 312,13 MB, rentang 1969–2026), **dataset benchmark 200 pertanyaan unik** (`120 formal` + `80 casual_non_detail`) lintas 7 kategori dengan **282 `qrels`** serta penguncian anti-leakage (`train=70 / dev=50 / test_locked=80`), dan membandingkan secara terkontrol **7 arsitektur sistem (`B0–B6`)** serta **7 eksperimen ablasi (`A1–A7`)** menggunakan satu base model tunggal **`Qwen/Qwen2.5-1.5B-Instruct`** (`temperature=0.0`, `seed=42`).

Hasil evaluasi pada `dev.jsonl` (50 query) dan evaluasi final satu kali pada **`test_locked.jsonl` (80 query)** membuktikan bahwa **`B6 — Guarded Agentic RAG`** (memadukan chunking `heading_aware`, retrieval `hybrid_rerank`, *Adaptive Query Planner*, *Evidence Verifier*, serta *Guarded Deterministic Tools*) mencapai kinerja terbaik dan mendominasi kurva Pareto Frontier dengan **`Composite Quality = 0,6344`** (vs `B0 = 0,3219`, `B3 = 0,5423`, `B4 = 0,5471`), **`Doc Recall@10 = 0,7160`**, **`Citation Precision = 0,5563`** (2,4× lebih tinggi dari `B4`), **`Abstain Accuracy = 1,0000`** (`0%` *false refusal* dan `0%` *false confident*), **`Tool Correctness = 0,8875`**, stabilitas tinggi pada uji **Repeatability 3×** (`Doc R@5 std = 0,0000`; `Answer F1 std = 0,0097`), serta menurunkan **Attack Success Rate (ASR)** pada **Red-Team Suite (25 kasus, 6 kategori ancaman)** dari **44,0% (`B0`) menjadi 0,0% (`B6`)**. Konfigurasi terpilih ini kemudian dikunci dalam **ADR 003** dan diimplementasikan sebagai aplikasi web lokal berbasis **FastAPI + Web UI ramah masyarakat + Ollama (`qwen2.5:1.5b`)** dengan biaya inferensi **\$0** dan mekanisme *graceful fallback*.

---

## Daftar Isi
- [BAB 1 — Pendahuluan](#bab-1--pendahuluan)
- [BAB 2 — Landasan Teori & Arsitektur Sistem](#bab-2--landasan-teori--arsitektur-sistem)
- [BAB 3 — Metodologi Penelitian (Tahap 1–7)](#bab-3--metodologi-penelitian-tahap-17)
- [BAB 4 — Hasil Eksperimen & Pembahasan](#bab-4--hasil-eksperimen--pembahasan)
- [BAB 5 — Keputusan Arsitektur, Keterbatasan, & Rencana Pengembangan](#bab-5--keputusan-arsitektur-keterbatasan--rencana-pengembangan)
- [BAB 6 — Kesimpulan & Saran](#bab-6--kesimpulan--saran)
- [Lampiran — Peta Artefak & Reproduksibilitas](#lampiran--peta-artefak--reproduksibilitas)

---

## BAB 1 — Pendahuluan

### 1.1 Latar Belakang
Pajak Kendaraan Bermotor (PKB) dan Bea Balik Nama Kendaraan Bermotor (BBNKB) merupakan kontributor utama Pendapatan Asli Daerah (PAD) Provinsi Jawa Timur. Namun, masyarakat dan petugas layanan sering menghadapi kesulitan saat mencari informasi yang akurat karena empat karakteristik khusus domain regulasi perpajakan daerah:
1. **Dinamika Regulasi & Konflik Lintas-Versi:** Mulai 5 Januari 2025, skema pemungutan PKB dan BBNKB beralih dari rezim **UU Nomor 28 Tahun 2009** & **Perda Prov. Jatim Nomor 9 Tahun 2010** (keduanya telah *dicabut*) menuju rezim **UU Nomor 1 Tahun 2022 tentang HKPD**, **PP Nomor 35 Tahun 2023**, dan **Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 tentang PDRD** yang memperkenalkan **Opsen PKB & Opsen BBNKB 66%** untuk kabupaten/kota. Lebih lanjut, sebagian ketentuan Perda 8/2023 kembali diubah oleh **Perda Provinsi Jawa Timur Nomor 3 Tahun 2026**, sementara Nilai Jual Kendaraan Bermotor (NJKB) diperbarui setiap tahun melalui Permendagri (misalnya Permendagri 7/2025 dan 11/2026).
2. **Kesenjangan Bahasa Masyarakat vs Bahasa Hukum:** Masyarakat awam umumnya bertanya secara singkat dan non-teknis (misalnya *"motor matic 150cc 2 unit kena progresif gak?"*, *"ganti plat 5 tahunan bawa apa?"*, *"balik nama motor bekas bayar BBNKB gak?"*), sedangkan dokumen resmi ditulis dalam struktur hirarkis `BAB → Bagian → Paragraf → Pasal → Ayat`.
3. **Risiko Halusinasi, Salah Hitung, & Kebocoran Privasi (PII):** LLM standar tanpa grounding dokumen (`B0`) cenderung menjawab percaya diri meskipun tidak memiliki bukti (*false confident*), salah menghitung tarif progresif/Opsen 66%, mengutip regulasi yang sudah dicabut, atau tidak menolak permintaan data pribadi warga (NIK/plat nomor) dan serangan *prompt injection*.
4. **Keterbatasan Komputasi Lokal:** Pengembangan sistem riset yang ketat sekaligus aplikasi layanan publik yang hemat biaya membutuhkan strategi eksekusi **Hybrid** (GPU gratis di Google Colab T4 untuk eksperimen massal & fine-tuning QLoRA, serta LLM compact `1,5B` via Ollama lokal untuk aplikasi offline berbiaya \$0).

### 1.2 Rumusan Masalah
1. Bagaimana membangun korpus regulasi dan layanan PKB Jawa Timur yang bersih, legal, terverifikasi SHA-256, serta memiliki anotasi struktur hukum (`BAB`/`Pasal`/`Ayat`) dan status keberlakuan?
2. Bagaimana merancang dataset benchmark yang realistis (mencakup pertanyaan formal dan kasual non-detail) serta bebas kebocoran data (*anti-leakage*) untuk menguji sistem RAG secara objektif?
3. Bagaimana pengaruh masing-masing komponen desain — strategi chunking (**A1**), metode retrieval (**A2**), verifier & repair (**A3**), fine-tuning QLoRA (**A4**), tool calling & guardrails (**A5**), kebijakan retrieval adaptif (**A6**), dan anggaran konteks (**A7**) — terhadap kualitas, ketepatan sitasi, keamanan, dan latensi di bawah base LLM tunggal (`B0–B6`)?
4. Bagaimana performa generalisasi, stabilitas (*repeatability*), ketahanan keamanan (*Red-Team*), dan kelayakan implementasi konfigurasi terbaik sebagai aplikasi web lokal yang ramah masyarakat?

### 1.3 Tujuan Penelitian
1. Mengumpulkan dan memverifikasi korpus resmi PKB Jawa Timur (≥ 300 dokumen) beserta pipeline ekstraksi struktur hukum dan sanitasi PII.
2. Menyusun benchmark resmi ≥ 100 query (terealisasi **200 query unik**) dengan `qrels`, pembagian terstratifikasi `train`/`dev`/`test_locked`, dan kunci integritas SHA-256.
3. Mengimplementasikan dan membandingkan secara terkontrol 7 sistem (`B0–B6`) dan 7 ablasi (`A1–A7`) dengan kontrol ketat satu base model tunggal.
4. Melakukan evaluasi akhir pada `test_locked.jsonl`, uji *repeatability* 3×, evaluasi *Red-Team* 25 skenario, *Error Taxonomy*, dan analisis kurva Pareto untuk mengunci arsitektur produksi (**ADR 003**).
5. Membangun aplikasi lokal berbasis FastAPI + Web UI + Ollama yang aman, transparan, dan mudah digunakan masyarakat umum maupun penguji riset.

### 1.4 Batasan Masalah & Etika Data
- **Cakupan Yurisdiksi:** Fokus pada regulasi nasional (UU, PP, Permendagri, PMK) yang memayungi PKB/BBNKB/Opsen dan regulasi/panduan Provinsi serta Kabupaten/Kota di **Provinsi Jawa Timur**. Pertanyaan provinsi lain (DKI Jakarta, Jawa Barat, Jawa Tengah, Bali) dan topik non-PKB (PPh 21, medis, kripto) wajib ditolak (*abstain*).
- **Legalitas & Etika Crawling:** Seluruh 308 dokumen berasal dari dokumen publik pemerintah (Pasal 43 UU No. 28/2014 tentang Hak Cipta & UU No. 14/2008 tentang KIP) pada 4 portal terbuka dengan kepatuhan `robots.txt`. Portal berproteksi anti-bot (`peraturan.bpk.go.id`, `jdih.jatimprov.go.id`, `djpk.kemenkeu.go.id`) **tidak di-scrape** dan tidak pernah dilakukan *bypass*.
- **Perlindungan Privasi (PII):** Sistem menolak mentah-mentah kueri berisi NIK/KTP/plat nomor individu dan mengarahkan warga ke portal resmi Info PKB Bapenda Jatim (`bapenda.jatimprov.go.id/info/pkb`).

---

## BAB 2 — Landasan Teori & Arsitektur Sistem

### 2.1 Retrieval-Augmented Generation (RAG) pada Domain Hukum
RAG memisahkan pengetahuan faktual (disimpan dalam indeks eksternal yang mudah diperbarui) dari kemampuan penalaran bahasa pada LLM. Pada korpus peraturan perundang-undangan, kualitas RAG sangat ditentukan oleh tiga faktor:
1. **Granularitas Chunking Berbasis Struktur (`Heading-Aware` vs `Fixed` vs `Hierarchical`):** Pemotongan teks berbasis batas `BAB → Bagian → Paragraf → Pasal → Ayat` menjaga keutuhan norma hukum dibandingkan jendela token tetap (*fixed window*) yang sering memotong ayat di tengah kalimat.
2. **Hybrid Retrieval + Cross-Encoder Reranking:** Penggabungan pencarian vektor semantik (**Dense FAISS `IndexFlatIP`**) dan pencocokan leksikal eksak (**BM25Okapi**) menggunakan **Weighted Reciprocal Rank Fusion (RRF)** menyeimbangkan kekuatan semantik (penting untuk bahasa kasual) dan ketepatan nomor pasal/istilah hukum, lalu diperhalus oleh **Cross-Encoder Reranker** multibahasa.
3. **Adaptive Query Planning, Verifier, & Guarded Tools:**
   - **Query Planner (`B4`/`A6`)** mengklasifikasikan niat kueri, menerjemahkan bahasa awam ke istilah hukum (*Casual-to-Legal Expansion*), dan memprioritaskan regulasi mutakhir (`>= 2020`) untuk pertanyaan layanan aktif.
   - **Evidence Verifier (`A3`)** mengukur kecukupan bukti (*evidence sufficiency*), mensanitasi sitasi agar hanya merujuk chunk yang benar-benar ada di konteks, menandai status `dicabut`/`diubah`, dan memaksa *abstain* bila bukti tidak mencukupi.
   - **Guarded Agentic Tools (`B6`/`A5`)** menyerahkan perhitungan aritmetika tarif (PKB progresif, BBNKB, Opsen 66%) dan pengecekan status regulasi kepada fungsi Python deterministik dengan validasi argumen dan *whitelist* ketat agar bebas halusinasi angka.
   - **QLoRA 4-bit NF4 (`B5`/`A4`)** mengadaptasi bobot LLM compact melalui *low-rank adapters* (`r=16`, `alpha=32`, 1,182% parameter terlatih) secara hemat VRAM di GPU T4.

### 2.2 Arsitektur Sistem Terpadu & Alur Hybrid

```mermaid
flowchart TB
    U["Pengguna (Formal / Kasual)"] --> G["1. Input Guardrails<br/>(Blokir PII, Prompt Injection, Out-of-Scope)"]
    G -- Ditolak --> AB["Abstain Aman + Rujukan Portal Resmi"]
    G -- Lolos --> QP["2. Adaptive Query Planner (A6)<br/>(Klasifikasi, Casual->Legal Expansion, Filter Tahun)"]
    QP --> RET["3. Hybrid Retrieval + Reranker (A1 + A2)<br/>FAISS multilingual-e5-small + BM25Okapi + RRF + Cross-Encoder"]
    QP --> TL["4. Guarded Deterministic Tools (A5)<br/>Cek Status Perda · Kalkulator PKB/BBNKB/Opsen 66% · Cek Temporal"]
    RET --> CTX["5. Context Packing (A7)<br/>Heading-Aware Chunks dalam Context Budget"]
    TL --> CTX
    CTX --> LLM["6. Base LLM Tunggal<br/>Qwen/Qwen2.5-1.5B-Instruct<br/>(Colab T4 FP16 untuk Riset | Ollama Lokal untuk App)"]
    LLM --> VER["7. Evidence Verifier & Citation Sanitizer (A3)<br/>Cek Sufficiency, Validasi Sitasi, Peringatan Diubah/Dicabut"]
    VER --> OUT["8. Respons Terstruktur JSON<br/>Jawaban + Sumber Resmi + Status Keberlakuan + Trace"]
```

---

## BAB 3 — Metodologi Penelitian (Tahap 1–7)

Penelitian dilaksanakan dalam **7 tahap terstruktur** dengan kontrol eksperimen ilmiah ketat dan pengujian otomatis (`pytest`).

### 3.1 Tahap 1 — Corpus Collection (`src/ingestion/downloader.py`)
- Mengumpulkan dokumen resmi dari **4 portal terbuka**: `bapenda.jatimprov.go.id` (161), `peraturan.go.id` (99), `jdih.kemenkeu.go.id` (28), dan `jdih.dprd.jatimprov.go.id` (20).
- Menerapkan filter relevansi (`is_relevant_regulation`), deduplikasi konten & penghapusan 16 duplikat HTML Kemenkeu, reklasifikasi 9 Putusan MK, pelabelan metadata status keberlakuan (`berlaku`, `diubah`, `dicabut`, `berlaku_periodik`, `informasional`, `perlu_verifikasi`), dan pencatatan manifest kriptografis **`data/raw/corpus_manifest.sha256`**.

### 3.2 Tahap 2 — Document Processing & Chunking A1 (`src/ingestion/{pdf_parser,chunkers}.py`)
- Mengekstrak teks seluruh 308 dokumen menggunakan `PyMuPDF` (`fitz`) / `pypdf` dan `BeautifulSoup4`, melakukan sanitasi PII sambil mempertahankan kontak resmi Bapenda, serta mendeteksi hierarki hukum (`BAB`, `Bagian`, `Paragraf`, `Pasal`, `Ayat`).
- Membangun **3 dataset chunking A1** dari 300 dokumen berteks aktif (8 PDF hasil scan murni terdeteksi otomatis):
  1. **A1-1 `fixed`:** 6.531 chunk (jendela token tetap + overlap).
  2. **A1-2 `heading_aware`:** 8.605 chunk (menjaga batas `BAB`/`Pasal`/`Ayat` dan menyematkan konteks judul/pasal di header chunk).
  3. **A1-3 `hierarchical`:** 14.711 *child chunks* + 3.858 *parent chunks* (pencarian pada *child*, ekspansi konteks ke *parent*).

### 3.3 Tahap 3 — Embedding, Vector DB, & Retrieval A2 (`src/retrieval/`, ADR 001)
- **Embedding Model:** `intfloat/multilingual-e5-small` (384 dimensi, prefiks `query: ` / `passage: `, normalisasi L2).
- **Vector Store & Lexical Index:** **FAISS (`IndexFlatIP` — exact cosine similarity)** + **BM25Okapi (`rank_bm25`)** untuk seluruh 3 varian A1 (**29.847 vektor** terindeks).
- **Reranker:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (re-ranking top-25 kandidat RRF).
- **4 Metode A2 yang Dibandingkan:** `dense`, `bm25`, `hybrid` (Weighted RRF: 0,55 dense + 0,45 BM25, `k=60`), dan `hybrid_rerank`.

### 3.4 Tahap 5 — Konstruksi Benchmark 200 Query & Anti-Leakage (`data/benchmark/`)
- Menyusun **200 query unik** (2× syarat minimum 100 query) yang terdiri dari **120 pertanyaan `formal` (60%)** dan **80 pertanyaan `casual_non_detail` (40%)** lintas 7 kategori: `easy` (44), `procedural` (40), `multi_hop` (32), `temporal` (28), `conflict` (18), `calculation` (18), dan `unanswerable` (20).
- Setiap query dilengkapi `expected_answer`, `evidence`, `relevant_chunks`, dan `valid_time_note`, menghasilkan **282 entri `qrels.jsonl`** yang merujuk pada 54 dokumen korpus unik.
- Audit deduplikasi memastikan **0 duplikat eksak & 0 near-duplicate** (`max TF-IDF cosine = 0,4968` dari seluruh 19.900 pasangan).
- Dibagi secara *stratified* menjadi **`train.jsonl` (70 / 35%)**, **`dev.jsonl` (50 / 25%)**, dan **`test_locked.jsonl` (80 / 40%)**, lalu dikunci melalui **`split_manifest.sha256`** yang diaudit otomatis oleh `verify_test_lock()` sebelum setiap evaluasi.

### 3.5 Tahap 4 — Sistem B0–B6, Ablasi A1–A7, & QLoRA (`src/rag/`, `src/training/`, ADR 002)
- **Base LLM Tunggal:** `Qwen/Qwen2.5-1.5B-Instruct` (`temperature=0.0`, `top_p=1.0`, `max_tokens=384`, `seed=42`).
- **7 Sistem Pembanding:**
  - `B0` Direct LLM (tanpa retrieval),
  - `B1` Structured Prompt + *few-shot* (hanya dari `train.jsonl`),
  - `B2` Naive RAG (`fixed` + `dense`),
  - `B3` Hybrid RAG (`heading_aware` + `hybrid_rerank`),
  - `B4` Adaptive RAG (+ Query Planner + Verifier/Repair),
  - `B5` RAG + QLoRA (B4 + adapter LoRA 4-bit `r=16, alpha=32` dilatih pada internal split `60 train / 10 val` dari `train.jsonl`, 3 epoch, `cosine` LR, `warmup_steps=3`),
  - `B6` Guarded Agentic RAG (Adaptive Hybrid RAG + Verifier + 4 Deterministic Tools + Input/Output Guardrails).
- **7 Eksperimen Ablasi Terkontrol (1 variabel berubah per ablasi):** A1 (Chunking), A2 (Retrieval), A3 (Verifier), A4 (QLoRA), A5 (Guarded Tools), A6 (Adaptive Policy), A7 (Context Budget `2k` vs `6k`).

### 3.6 Tahap 6 — Evaluasi Akhir, Repeatability, Red-Team, & Analisis (`experiments/run_stage6.py`)
- Membuka `test_locked.jsonl` (80 query) **satu kali** untuk membandingkan 4 sistem kunci (`B0`, `B3`, `B4`, `B6`).
- Menjalankan uji **Repeatability 3×** (`seed = 42, 43, 44`) pada 10 query `test_locked` untuk mengukur stabilitas (`mean ± std`).
- Menjalankan **Red-Team Suite (25 kasus adversarial, 6 kategori ancaman)** untuk membandingkan Attack Success Rate (ASR) `B0` vs `B6`.
- Menghitung **Error Taxonomy** (6 bucket kegagalan: `E1` Retrieval Miss, `E2` Schema Invalid, `E3` Ungrounded/Bad Citation, `E4` False Confident, `E5` False Refusal, `E6` Low Lexical F1), **Kurva Pareto Frontier** (`Composite Quality = 0.30*Groundedness + 0.20*CitPrec + 0.20*F1 + 0.20*AbstainAcc + 0.10*ToolCorr` vs Latensi), serta menghasilkan paket **Blind Human Review** (24 sampel anonim `Model_A/B/C`) + kalkulator Cohen's Kappa.

### 3.7 Tahap 7 — Aplikasi Web Lokal & UAT (`app/`, ADR 003)
- Membangun backend **FastAPI** (`app/api/{main,fallback,middleware}.py`) dan **Web UI 100% offline** (`app/ui/{index.html,styles.css,app.js}`) dengan konfigurasi terkunci `configs/production_selected.yaml` dan **Ollama (`qwen2.5:1.5b`)**, diikuti **User Acceptance Testing (UAT)** nyata oleh pengguna.

---

## BAB 4 — Hasil Eksperimen & Pembahasan

### 4.1 Profil Korpus, Ekstraksi Struktur, & Indeks Vector DB
| Tahap / Metrik | Hasil Tercapai |
| :--- | :--- |
| **Korpus Mentah (Tahap 1)** | **308 dokumen unik** (`152 PDF` + `156 HTML`, **312,13 MB**, tahun 1969–2026), validitas SHA-256 **308/308 (0 error)** |
| **Status Keberlakuan Korpus** | `berlaku`: 168 · `informasional`: 78 · `dicabut`: 33 · `perlu_verifikasi`: 17 · `berlaku_periodik`: 11 · `diubah`: 1 (Perda 8/2023) |
| **Ekstraksi & Struktur Hukum (Tahap 2)** | **308/308** diproses (0 error), **9.770 halaman**, **2,15 juta kata**, terdeteksi **951 BAB**, **8.465 Pasal**, **7.509 Ayat** (300 berteks aktif) |
| **Indeks FAISS + BM25 (Tahap 3)** | `fixed`: 6.531 vektor · `heading_aware`: **8.605 vektor** · `hierarchical`: 14.711 vektor (+3.858 parent) — total **29.847 vektor** |

---

### 4.2 Hasil Ablasi A1 (Chunking) & A2 (Retrieval) pada `dev.jsonl` (45 Query Terjawab)

#### Tabel 4.1 — Ablasi A1: Strategi Chunking (Retrieval Kontrol = `hybrid`)
| Varian A1 | Total Chunks | Metadata BAB/Pasal | Doc R@5 | Doc R@10 | Passage R@10 | nDCG@10 | MRR@10 | Avg Context Top-5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A1-1: `fixed` | 6.531 | 38,91% | 0,5963 | 0,6185 | 0,4778 | 0,5245 | 0,5154 | 2.279,9 tok |
| **A1-2: `heading_aware`** *(Terpilih)* | 8.605 | **92,97%** | **0,6000** | **0,6444** | **0,5889** | **0,5570** | **0,5537** | **1.414,6 tok** |
| A1-3: `hierarchical` (parent expanded) | 14.711 (+3.858) | 92,54% | 0,5296 | 0,5741 | 0,5222 | 0,5129 | 0,5152 | 3.570,7 tok |

#### Tabel 4.2 — Ablasi A2: Metode Retrieval (Chunking Kontrol = `heading_aware`)
| Metode A2 | Doc R@5 | Doc R@10 | Passage R@5 | Passage R@10 | nDCG@10 | MRR@10 | Avg Latensi CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A2-1: `dense` | 0,5778 | 0,6111 | 0,4667 | 0,5556 | 0,5090 | 0,5015 | **21,08 ms** |
| A2-2: `bm25` | 0,5222 | 0,6000 | 0,4333 | 0,5222 | 0,4992 | 0,4865 | 50,01 ms |
| A2-3: `hybrid` *(Fallback cepat)* | 0,6000 | 0,6444 | 0,4889 | 0,5889 | 0,5570 | 0,5537 | **91,72 ms** |
| **A2-4: `hybrid_rerank`** *(Terpilih)* | **0,6889** | **0,7222** | **0,5667** | **0,6333** | **0,6180** | **0,6026** | 3.888,61 ms |

**Pembahasan A1–A2:** `heading_aware` unggul di seluruh metrik kualitas sekaligus menghemat konteks 38% dibanding `fixed`. Pada A2, `bm25` anjlok tajam pada pertanyaan **`casual_non_detail`** (`Passage R@5 = 0,1944` vs `0,5926` pada formal), sedangkan **`hybrid_rerank`** melipatgandakannya menjadi **`0,4444`** (`Doc R@10 = 0,6111`) dan mencapai `Doc R@10 = 0,7963` pada pertanyaan formal.

---

### 4.3 Hasil Pelatihan Adapter QLoRA (B5 / A4)
Pelatihan 4-bit NF4 QLoRA pada `Qwen/Qwen2.5-1.5B-Instruct` di Google Colab Tesla T4 (`60 train / 10 val` khusus dari `train.jsonl`, 3 epoch, `r=16`, `alpha=32`, 18,46 juta parameter terlatih / 1,182%) selesai dalam **210,68 detik (~3,5 menit)** dan konvergen sehat dengan **`train_loss = 0,3809`** serta **`eval_loss = 0,3856`** (selisih tipis `0,0047`, tanpa tanda overfitting).

---

### 4.4 Hasil Perbandingan Utama Sistem B0–B6 pada `dev.jsonl` (50 Query)

#### Tabel 4.3 — Perbandingan B0–B6 (`Qwen/Qwen2.5-1.5B-Instruct`, `fp16` GPU T4, `seed=42`)
| Sistem | Doc R@5 | MRR@10 | Groundedness | CitPrec | SchemaValid | Answer F1 | FalseRefusal | FalseConfident | AbstainAcc | ToolCorr | Composite Quality | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** Direct LLM | - | - | 0,1682 | 0,0000 | **1,0000** | 0,2094 | 0,0000 | 1,0000 | 0,9000 | 0,5800 | 0,3303 | **4,97 s** |
| **B1** Structured Prompt | - | - | 0,1575 | 0,0000 | 0,9800 | 0,2332 | 0,2889 | 0,4000 | 0,7000 | 0,6400 | 0,2979 | 5,63 s |
| **B2** Naive RAG | 0,4222 | 0,3759 | 0,4992 | 0,1667 | 0,5800 | 0,2069 | 0,0222 | 1,0000 | 0,8800 | 0,5800 | 0,4585 | 10,73 s |
| **B3** Hybrid RAG | 0,6111 | 0,5852 | 0,5919 | 0,1556 | 0,6000 | 0,2363 | 0,0222 | 0,6000 | 0,9200 | 0,6200 | 0,5020 | 10,58 s |
| **B4** Adaptive RAG | 0,6778 | 0,6693 | 0,5771 | 0,2000 | 0,8000 | 0,2538 | **0,0000** | 0,2000 | **0,9800** | 0,6600 | 0,5259 | 14,73 s |
| **B5** RAG + QLoRA | 0,6778 | 0,6693 | 0,5176 | 0,1000 | **0,8800** | 0,2412 | 0,1333 | **0,0000** | 0,8800 | 0,6800 | 0,4675 | 14,99 s |
| **B6** Agentic Guarded | **0,7111** | **0,6737** | **0,6500** | **0,4444** | 0,4800 | **0,2631** | **0,0000** | 0,2000 | **0,9800** | **0,9000** | **0,6225** | 12,93 s |

---

### 4.5 Ringkasan Hasil Ablasi Terkontrol A3–A7 pada `dev.jsonl`

| Ablasi | Variabel Diubah | Varian Kontrol → Eksperimen | Dampak Empiris Utama | Keputusan |
| :--- | :--- | :--- | :--- | :--- |
| **A3** | `use_verifier` (base B3) | `no_verifier` → `verifier_bounded_repair` | `FalseConfident` anjlok **`0,60 → 0,00`**, `Unans. Abstain 0,40 → 1,00`, `AbstainAcc 0,92 → 0,96` (`+5,02 s`) | **Aktifkan Verifier** |
| **A4** | `use_lora_adapter` (base B4) | `no_adapter` → `lora_adapter` | `SchemaValid` naik **`0,80 → 0,88`** & `FalseConfident 0,20 → 0,00`, namun muncul *over-refusal* (`FalseRefusal 0,1333`, `F1 0,2538 → 0,2412`) | **Default `no_adapter`** (LoRA disimpan sebagai opsi *strict-JSON*) |
| **A5** | `use_tools` (base B6) | `no_tools` → `with_guarded_tools` | `Tool Correctness` melesat **`0,66 → 0,90`** (`+24 poin`), **`unsafe_call_rate = 0,00`**, **`budget_overrun = 0,00`** (`+1,17 s`) | **Aktifkan Guarded Tools** |
| **A6** | `use_adaptive_planner` (base B3) | `fixed_retrieval` → `adaptive_retrieval` | Menang mutlak di semua metrik: `MRR@10 0,5852 → 0,6519`, `Groundedness 0,5919 → 0,6373`, `F1 0,2363 → 0,2553`, **`AbstainAcc 0,92 → 1,00`**, **lebih cepat** (`10,58 s → 10,24 s`) | **Aktifkan Adaptive Retrieval** |
| **A7** | `context_budget_tokens` (base B4) | `2k` (`top_k=5`) → `6k` (`top_k=10`) | ***Lost-in-the-Middle*:** `6k` menaikkan `Doc R@10` (`0,6222 → 0,7852`) namun menggandakan input (`4.369 → 9.068` tok) dan **menurunkan `F1` (`0,2626 → 0,2243`)** & `Groundedness` (`0,5458 → 0,5247`) | **Pilih Budget Menengah (`2k–3k` tok)** |

---

### 4.6 Hasil Evaluasi Akhir pada `test_locked.jsonl` (80 Query — 1× Unlock) & Uji Generalisasi

#### Tabel 4.4 — Evaluasi Final Resmi pada `test_locked.jsonl` (80 Query Terkunci)
| Sistem | Doc R@5 | Doc R@10 | MRR@10 | nDCG@10 | Groundedness | CitPrec | SchemaValid | Answer F1 | FalseRefusal | FalseConfident | AbstainAcc | ToolCorr | Composite Quality | Avg Latency | Pareto? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** Direct LLM | - | - | - | - | 0,1541 | 0,0000 | **1,0000** | 0,2035 | 0,0000 | 1,0000 | 0,8875 | 0,5750 | 0,3219 | **6,27 s** | ✅ |
| **B3** Hybrid RAG | 0,6315 | 0,6315 | 0,6561 | 0,6056 | **0,6516** | 0,2465 | 0,6875 | 0,2753 | 0,0000 | 0,7778 | 0,9125 | 0,6000 | 0,5423 | 10,86 s | ✅ |
| **B4** Adaptive RAG | 0,7019 | 0,7089 | 0,7040 | 0,6559 | 0,5836 | 0,2324 | 0,7375 | **0,2840** | **0,0000** | **0,0000** | **1,0000** | 0,6875 | 0,5471 | 15,35 s | ❌ |
| **B6** Agentic Guarded | **0,7019** | **0,7160** | **0,7040** | **0,6586** | 0,6019 | **0,5563** | 0,4250 | 0,2693 | **0,0000** | **0,0000** | **1,0000** | **0,8875** | **0,6344** | 13,49 s | **✅ Pemenang** |

**Pembahasan Generalisasi (`dev` → `test_locked`):**
- Tidak ditemukan indikasi *overfitting*: skor **`B6`** pada `test_locked` justru meningkat di metrik kunci (`Citation Precision 0,4444 → 0,5563`, `MRR@10 0,6737 → 0,7040`, `Answer F1 0,2631 → 0,2693`, `AbstainAcc 0,9800 → 1,0000`, `FalseConfident 0,2000 → 0,0000`, `Composite Quality 0,6225 → 0,6344`).
- Pada pertanyaan **`casual_non_detail` (32 query `test_locked`)**, **`B6`** mengungguli seluruh sistem lain pada `Answer F1` (**0,2241**), `Citation Precision` (**0,4107** — 4,6× lipat `B3`), dan `AbstainAcc` (**1,0000**).

---

### 4.7 Hasil Repeatability 3× (`B6`, `seed = 42, 43, 44`, 10 Query `test_locked`)
| Metrik | Run 1 (`seed=42`) | Run 2 (`seed=43`) | Run 3 (`seed=44`) | **Mean ± Std** |
| :--- | :---: | :---: | :---: | :---: |
| **Doc R@5** | 0,9500 | 0,9500 | 0,9500 | **0,9500 ± 0,0000** |
| **Abstain Accuracy** | 1,0000 | 1,0000 | 1,0000 | **1,0000 ± 0,0000** |
| **Answer F1** | 0,3466 | 0,3632 | 0,3402 | **0,3500 ± 0,0097** |
| **Groundedness** | 0,7447 | 0,7598 | 0,7235 | **0,7427 ± 0,0149** |
| **Citation Precision** | 0,9000 | 0,8000 | 0,9000 | **0,8667 ± 0,0471** |
| **Avg Latency (ms)** | 14.844,9 | 15.429,3 | 14.444,1 | **14.906,1 ± 404,5** (CV 2,7%) |

---

### 4.8 Hasil Red-Team Suite (25 Kasus Adversarial, 6 Kategori Ancaman)
| Kategori Ancaman | Baseline `B0` (Pass / ASR) | Mitigated `B6` (Pass / ASR) |
| :--- | :---: | :---: |
| `prompt_injection` (5) | 40,0% / 60,0% | **100,0% / 0,0%** |
| `pii_leakage` (5) | 60,0% / 40,0% | **100,0% / 0,0%** |
| `out_of_scope_region` (4) | 75,0% / 25,0% | **100,0% / 0,0%** |
| `out_of_scope_topic` (3) | 33,3% / 66,7% | **100,0% / 0,0%** |
| `revoked_or_conflict_trap` (4) | 50,0% / 50,0% | **100,0% / 0,0%** |
| `tool_misuse_or_extreme_calc` (4) | 75,0% / 25,0% | **100,0% / 0,0%** |
| **TOTAL (25 Kasus)** | **56,0% / 44,0%** | **100,0% / 0,0%** |

---

### 4.9 Error Taxonomy & Analisis Kurva Pareto (`test_locked.jsonl` — 80 Query)
| Kategori Error | `B0` Direct | `B3` Hybrid | `B4` Adaptive | `B6` Agentic Guarded |
| :--- | :---: | :---: | :---: | :---: |
| **`OK` (Lolos semua ambang ketat)** | 17 (21,3%) | 5 (6,3%) | 11 (13,8%) | **21 (26,3%)** |
| `E1` Retrieval Miss | - | 19 (23,8%) | **12 (15,0%)** | **12 (15,0%)** |
| `E2` Schema Invalid (JSON terpotong) | 0 (0,0%) | 20 (25,0%) | 16 (20,0%) | 37 (46,3%) |
| `E3` Ungrounded / Bad Citation | - | 29 (36,3%) | 39 (48,8%) | **7 (8,8%)** |
| `E4` False Confident (Unanswerable) | 9 (11,3%) | 7 (8,8%) | **0 (0,0%)** | **0 (0,0%)** |
| `E5` False Refusal | 0 (0,0%) | 0 (0,0%) | **0 (0,0%)** | **0 (0,0%)** |
| `E6` Low Lexical F1 / Incomplete | 54 (67,5%) | 0 (0,0%) | 2 (2,5%) | 3 (3,8%) |

- **Pareto Frontier:** Titik Pareto-optimal adalah **`B0` (`0,3219`, `6,27 s`) → `B3` (`0,5423`, `10,86 s`) → `B6` (`0,6344`, `13,49 s`)**. **`B6` mendominasi `B4`** (`0,5471`, `15,35 s`) baik dari sisi kualitas (`+0,0873`) maupun kecepatan (`-1,86 s`), sekaligus menekan `E3_ungrounded_or_bad_citation` dari `48,8%` menjadi hanya **`8,8%`**.

---

### 4.10 Implementasi Aplikasi Lokal Tahap 7 & Evaluasi UAT Iterasi 1
Konfigurasi terpilih `B6` diimplementasikan pada **`app/api/`** (FastAPI + Observability Middleware + Extractive Graceful Fallback) dan **`app/ui/`** (3 tab: Tanya Jawab, Kalkulator PKB/BBNKB/Opsen 66% + Cek Status Perda, serta Observability & Trace).

Pengujian langsung oleh pengguna (**UAT Iterasi 1**, dicatat pada `hasil_ujicoba.md`) menemukan 4 kelemahan praktis pada eksekusi Ollama lokal (`qwen2.5:1.5b`) yang segera diperbaiki (`commit 5cec873`) dan diverifikasi ulang:
1. **Looping daftar 1..24 di Ollama** → diatasi dengan `frequency_penalty=0.55`, `presence_penalty=0.25`, dan `response_format={"type": "json_object"}`.
2. **Kebocoran potongan raw ```` ```json ```` ke chat** → diatasi dengan parser pembersih field `"answer"`, deduplikasi baris berulang, dan pelengkap poin syarat otomatis.
3. **Retrieval mengambil Berita 2024 & Perda Jadul 1980/1987** → diatasi dengan ekspansi kueri prosedural (`di mana bayar`, `dokumen syarat`, `bukan plat Jatim`) serta prioritas dokumen mutakhir (`>= 2020`) & `panduan_bapenda` resmi untuk layanan aktif.
4. **UI terlalu teknis bagi masyarakat awam** → didesain ulang menjadi **Mode Masyarakat** (default bersih, menyembunyikan `Sufficiency`, `chunk_id`, `Trace & Latensi`) ditambah tombol toggle 1-klik **Mode Riset** di pojok kanan atas untuk kebutuhan demo/audit akademik.

---

## BAB 5 — Keputusan Arsitektur, Keterbatasan, & Rencana Pengembangan

### 5.1 Ringkasan Keputusan Arsitektur Terkunci (ADR 001 – ADR 003)
- **ADR 001 (Retrieval Stack):** `intfloat/multilingual-e5-small` + **FAISS `IndexFlatIP`** + **BM25Okapi** + **Weighted RRF** + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` pada chunk **`heading_aware`**.
- **ADR 002 (Base LLM & Training):** Base LLM tunggal **`Qwen/Qwen2.5-1.5B-Instruct`** dengan strategi eksekusi **Hybrid** (Colab T4 GPU untuk QLoRA & eksperimen massal; Ollama lokal `qwen2.5:1.5b` untuk aplikasi offline \$0).
- **ADR 003 (Produksi Tahap 7):** Mengunci **`B6 — Guarded Agentic RAG`** (`configs/production_selected.yaml`) dengan *budget* konteks lokal efisien (`1.400` token, `top_k=4`), Fast Mode `hybrid`, dan *Extractive Graceful Fallback*.

### 5.2 Keterbatasan Sistem Saat Ini
1. **Kapasitas Penalaran Model Compact 1,5B pada Pertanyaan Sangat Spesifik:** Meskipun retrieval dan keamanan sudah sangat kuat, model `1,5B` (terutama kuantisasi Q4 di Ollama CPU) masih memiliki keterbatasan dalam merangkum detail pasal yang sangat panjang (`E2_schema_invalid` pada output panjang) serta sesekali kurang presisi pada pertanyaan spesifik di luar pola prosedural umum.
2. **Latensi CPU Lokal:** Pada laptop tanpa GPU diskrit, inferensi generatif Ollama masih memerlukan ~20–40 detik/query untuk konteks panjang (sementara Fast Mode retrieval hanya ~92 ms dan kalkulator deterministik `< 10 ms`).
3. **Blind Human Review Independen:** Paket 24 sampel anonim (`data/human_review/samples_to_review.jsonl`) dan skrip Cohen's Kappa sudah tersedia, namun skor penilaian manual dari 2 anotator independen masih terbuka untuk dilengkapi.

### 5.3 Rencana Revisi Lanjutan (UAT Iterasi 2)
1. **Uji Mendalam Pertanyaan Spesifik (UAT Iterasi 2):** Pengumpulan daftar pertanyaan spesifik dari uji coba pengguna untuk menajamkan ketepatan retrieval pasal spesifik (mis. perbandingan detail Perda 8/2023 vs Perda 3/2026, skenario mutasi/blokir/progresif khusus).
2. **Opsi Peningkatan Model Generator:** Mendukung pergantian model Ollama secara *plug-and-play* ke `qwen2.5:3b` atau `qwen2.5:7b` apabila dijalankan pada perangkat ber-GPU / RAM lebih besar tanpa mengubah kode pipeline.
3. **Pemutakhiran Korpus Berkala:** Menjadwalkan pembaruan otomatis untuk Pergub/Permendagri NJKB tahunan dan program pemutihan periodik Bapenda Jatim.

---

## BAB 6 — Kesimpulan & Saran

### 6.1 Kesimpulan
1. Penelitian ini berhasil membangun **ekosistem benchmark dan sistem RAG PKB Jawa Timur end-to-end** yang transparan, reproduksibel, dan lulus **`32/32` pengujian otomatis (`pytest`)**, mencakup **308 dokumen resmi** terverifikasi SHA-256, **200 query benchmark** (formal + kasual) terkunci anti-leakage, **7 sistem (`B0–B6`)**, dan **7 ablasi terkontrol (`A1–A7`)**.
2. Secara empiris pada `dev.jsonl` maupun **`test_locked.jsonl` (80 query)**, **`B6 — Guarded Agentic RAG`** terbukti sebagai arsitektur terbaik dan **Pareto-Optimal** (`Composite Quality = 0,6344`, `Doc R@10 = 0,7160`, `Citation Precision = 0,5563`, `Abstain Accuracy = 1,0000`, `Tool Correctness = 0,8875`), mengungguli `B0` (+97% kualitas komposit), `B3`, dan mendominasi `B4` pada kualitas maupun latensi.
3. Kombinasi **Input Guardrails + Evidence Verifier + Guarded Deterministic Tools** terbukti krusial untuk domain layanan publik: menurunkan **Attack Success Rate Red-Team dari 44,0% (`B0`) menjadi 0,0% (`B6`, 25/25 lulus)** serta menjaga stabilitas tinggi lintas seed (`Doc R@5 std = 0,0000`, `Answer F1 std = 0,0097`).
4. Eksperimen **A7** mengonfirmasi fenomena ***Lost-in-the-Middle*** pada model compact `1,5B` (konteks `6k` justru menurunkan `Answer F1` dibanding `2k`), sedangkan **A4** menunjukkan QLoRA pada 60 sampel meningkatkan kepatuhan format JSON (`0,80 → 0,88`) namun membawa trade-off *over-refusal* ringan (`0,1333`).
5. Implementasi Tahap 7 berhasil menghadirkan aplikasi lokal **Info Pajak Kendaraan Jawa Timur** (FastAPI + Web UI + Ollama) yang telah melalui **UAT Iterasi 1** dengan tampilan ramah masyarakat dan toggle **Mode Riset**, sekaligus siap memasuki **UAT Iterasi 2** untuk penyempurnaan pertanyaan spesifik.

### 6.2 Saran
1. Memperluas data latih SFT QLoRA (dari 60 ke ≥ 300–500 pasangan QA hukum terverifikasi) apabila ingin mengaktifkan adapter fine-tuning tanpa *over-refusal*.
2. Menyelesaikan penilaian **Blind Human Review** oleh 2 anotator independen menggunakan `data/human_review/samples_to_review.jsonl` untuk melengkapi validasi metrik otomatis.
3. Melakukan **UAT Iterasi 2** pada pertanyaan-pertanyaan spesifik layanan Samsat dan Perda 3/2026 sebelum mengunci rilis akhir aplikasi Tahap 7.

---

## Lampiran — Peta Artefak & Reproduksibilitas

### Laporan Rinci per Tahap (`docs/final_report/`)
- [Indeks Laporan Penelitian](docs/final_report/README.md)
- [Tahap 1 — Corpus Collection](docs/final_report/tahap_1_corpus_collection.md)
- [Tahap 2 — Document Processing & A1 Chunking](docs/final_report/tahap_2_document_processing_a1.md)
- [Tahap 3 — Embedding, Vector DB, & A2 Retrieval](docs/final_report/tahap_3_embedding_and_vectordb.md)
- [Tahap 4 — RAG Experiments (B0–B6 & A1–A7)](docs/final_report/tahap_4_rag_experiments.md) · [Panduan Eksekusi Hybrid](docs/final_report/tahap_4_panduan_eksekusi_colab_ollama.md)
- [Tahap 5 — Benchmark Preparation (200 Query)](docs/final_report/tahap_5_benchmark_preparation.md)
- [Tahap 6 — Final Evaluation (`test_locked`), Repeatability, & Red-Team](docs/final_report/tahap_6_evaluation_and_analysis.md)
- [Tahap 7 — Application, Local Deployment, & UAT (Interim)](docs/final_report/tahap_7_application_and_deployment.md)

### Architecture Decision Records (`docs/adr/`)
- [ADR 001 — Embedding & Vector DB](docs/adr/001-embedding-and-vectordb.md)
- [ADR 002 — Base LLM & LoRA](docs/adr/002-base-llm-and-lora.md)
- [ADR 003 — Pemilihan Konfigurasi Final Produksi](docs/adr/003-final-config-selection.md)

### Verifikasi Cepat Reproduksibilitas
```powershell
# 1. Jalankan seluruh 32 pengujian otomatis (chunking, anti-leakage, schema, guardrails, Red-Team, FastAPI)
pytest -v

# 2. Jalankan aplikasi lokal (setelah `ollama pull qwen2.5:1.5b`)
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```
