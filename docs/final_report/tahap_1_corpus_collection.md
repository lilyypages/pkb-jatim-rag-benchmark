# Laporan Tahap 1 — Corpus Collection (Pengumpulan Dokumen)

**Proyek:** Benchmark & Sistem RAG Regulasi Pajak Kendaraan Bermotor (PKB) Jawa Timur  
**Tanggal Pelaksanaan:** 30 November 2026  
**Status:** Selesai & Terverifikasi (memenuhi syarat minimal ≥ 300 dokumen resmi)

---

## 1. Tujuan Tahap 1

Mengumpulkan korpus dokumen resmi yang menjadi sumber pengetahuan (*knowledge base*) bagi sistem RAG PKB Jawa Timur (B0–B6 dan ablasi A1–A7), lengkap dengan:
1. Dokumen mentah resmi (PDF dan HTML) yang dikelompokkan berdasarkan jenis dan tahun.
2. Pencatatan metadata sumber, URL, tanggal pengambilan, lisensi, topik, yurisdiksi, dan **status keberlakuan** (*berlaku*, *diubah*, *dicabut*, *berlaku periodik*, *informasional*).
3. Verifikasi keutuhan dan reproduksibilitas berkas melalui manifest kriptografis **SHA-256**.
4. Dokumentasi etika pengumpulan data, legalitas dokumen publik, dan kebijakan PII.

---

## 2. Langkah-Langkah yang Dilakukan

### 2.1. Audit Aksesibilitas & Kepatuhan Etis Portal Sumber
Sebelum melakukan pengumpulan otomatis, dilakukan inspeksi `robots.txt`, struktur endpoint, dan kebijakan akses pada portal resmi pemerintah:

| Portal | Hasil Inspeksi | Keputusan |
| :--- | :--- | :--- |
| `bapenda.jatimprov.go.id` | HTTP 200, `robots.txt` mengizinkan crawling (`Disallow:` kosong) | **Digunakan** (arsip peraturan, panduan Samsat, SOP, berita/pengumuman kebijakan, Renstra, Majalah Artha Praja, Laporan Keuangan) |
| `peraturan.go.id` (Ditjen PP Kemenkumham RI) | HTTP 200, `robots.txt` mengizinkan crawling (`Disallow:` kosong), memiliki filter pencarian nasional (`/cariglobal`) dan Perda per daerah (`/cariperda`) | **Digunakan** (UU, PP, Permendagri Dasar Pengenaan PKB/BBNKB, PMK, Perpres, Perda Provinsi & 35 Kab/Kota di Jawa Timur) |
| `jdih.kemenkeu.go.id` (JDIH Kemenkeu RI) | HTTP 200, menyediakan endpoint pencarian dan unduhan PDF resmi (`/api/download/...`) | **Digunakan** (UU HKPD 1/2022, UU PDRD 28/2009, PP, PMK pajak daerah & dana bagi hasil, Putusan MK terkait PDRD) |
| `jdih.dprd.jatimprov.go.id` (JDIH DPRD Prov. Jatim) | HTTP 200, `robots.txt` mengizinkan crawling, menyediakan metadata JSON terstruktur & tautan PDF resmi | **Digunakan** (Perda Jatim No. 3/2026 perubahan Perda 8/2023, Perda Jatim No. 8/2023 PDRD, serta Perda pajak daerah & BBNKB historis Jatim) |
| `peraturan.bpk.go.id` | HTTP 403 (*Cloudflare anti-bot challenge*) | **Tidak di-scrape** (sesuai etika, tanpa bypass anti-bot; dokumen regulasi yang sama diambil dari portal terbuka di atas) |
| `jdih.jatimprov.go.id` | HTTP 403 (*Cloudflare anti-bot challenge*) | **Tidak di-scrape** (jika diperlukan Pergub 2024–2025 spesifik yang hanya ada di sini, dilakukan unduhan manual terkurasi) |
| `djpk.kemenkeu.go.id` | HTTP 500 (*WAF block*) | **Tidak di-scrape** (regulasi HKPD/Opsen diambil via JDIH Kemenkeu & `peraturan.go.id`) |

### 2.2. Implementasi Pipeline Pengumpulan & Integritas Data
1. **Utilitas Hashing SHA-256 (`src/observability/hashing.py`)**
   - Mengimplementasikan `sha256_bytes`, `sha256_file`, `write_sha256_manifest`, dan `verify_sha256_manifest` untuk menghasilkan dan memverifikasi manifest integritas korpus.
2. **Multi-Source Polite Downloader (`src/ingestion/downloader.py`)**
   - Menggunakan *User-Agent* riset yang transparan (`RAG-PKB-Jatim-ResearchBot/0.1`), jeda antar-permintaan (*rate limiting*), *retry* otomatis, batas ukuran berkas (maks. 25 MB/PDF), dan *checkpoint* berkala ke CSV.
   - Menerapkan **filter relevansi (`is_relevant_regulation`)** untuk menyaring noise non-PKB/Pajak Daerah (misalnya Perda APBD/Pertanggungjawaban APBD, kode etik, kepabeanan/cukai non-daerah, dan PPh/PPN umum).
   - Menerapkan **normalisasi status keberlakuan (`normalize_status`)** termasuk pencatatan lintas-regulasi (*cross-reference*), misalnya:
     - UU No. 28 Tahun 2009 → `dicabut` (oleh UU No. 1 Tahun 2022 tentang HKPD).
     - Perda Prov. Jatim No. 9 Tahun 2010 → `dicabut` (oleh Perda Prov. Jatim No. 8 Tahun 2023).
     - Perda Prov. Jatim No. 8 Tahun 2023 → `diubah` (sebagian oleh Perda Prov. Jatim No. 3 Tahun 2026).
     - Perda Prov. Jatim No. 3 Tahun 2026 → `berlaku` (mengubah Perda Prov. Jatim No. 8 Tahun 2023).
     - Pengumuman pemutihan/pembebasan pajak Bapenda → `berlaku_periodik`.
   - Mengelompokkan file otomatis ke `data/raw/documents/<doc_type>/<year>/<doc_id>.<ext>`.
3. **Deduplikasi, Audit Taksonomi, & Verifikasi Integritas**
   - Menghapus **16 duplikat HTML** dari `jdih.kemenkeu.go.id` dengan mempertahankan versi PDF resminya.
   - Mengklasifikasi ulang 9 berkas pengujian undang-undang (PUU) dari kategori `uu` ke `putusan_mk` beserta pemindahan foldernya.
   - Membangun ulang `data/raw/source_register.csv` dan `data/raw/corpus_manifest.sha256`, lalu memverifikasi seluruh 308 berkas terhadap hash SHA-256 (**0 error**).
4. **Dokumentasi Etika & Lisensi (`docs/ethics_and_licensing.md`)**
   - Mendokumentasikan dasar hukum penggunaan dokumen publik (Pasal 43 UU No. 28/2014 tentang Hak Cipta & UU No. 14/2008 tentang KIP), daftar sumber, catatan portal berproteksi anti-bot, dan kebijakan pencegahan PII.

---

## 3. Hasil Kuantitatif Tahap 1

### 3.1. Ringkasan Umum Korpus
| Metrik | Nilai |
| :--- | :--- |
| **Total Dokumen Unik** | **308 dokumen** (memenuhi target minimal ≥ 300 dokumen) |
| **Total Ukuran Korpus Mentah** | **312,13 MB** (PDF: 304,01 MB; HTML: 8,12 MB) |
| **Komposisi Format** | **152 PDF** (49,4%) dan **156 HTML** (50,6%) |
| **Rentang Tahun Dokumen** | **1969 – 2026** (1 dokumen tanpa tahun eksplisit) |
| **Integritas Manifest SHA-256** | **Valid (308/308 berkas cocok, 0 error, 0 duplikat)** |

### 3.2. Distribusi per Portal Sumber Resmi
| Portal Sumber | Jumlah Dokumen | Proporsi |
| :--- | :---: | :---: |
| `bapenda.jatimprov.go.id` | 161 | 52,3% |
| `peraturan.go.id` | 99 | 32,1% |
| `jdih.kemenkeu.go.id` | 28 | 9,1% |
| `jdih.dprd.jatimprov.go.id` | 20 | 6,5% |
| **Total** | **308** | **100%** |

### 3.3. Distribusi per Jenis Dokumen (`doc_type`)
| Jenis Dokumen | Jumlah | Keterangan Cakupan |
| :--- | :---: | :--- |
| `berita_kebijakan_bapenda` | 88 | Publikasi kebijakan, program pemutihan, opsen, dan inovasi layanan Samsat Jatim |
| `perda_kabkota_jatim` | 38 | Perda PDRD Kabupaten/Kota se-Jawa Timur (termasuk pengaturan Opsen PKB & BBNKB) |
| `perda_provinsi_jatim` | 27 | Perda Provinsi Jawa Timur tentang PDRD, Pajak Daerah, PKB, BBNKB, dan perubahannya |
| `panduan_bapenda` | 26 | Alur bayar pajak 1 tahun, 5 tahun, kendaraan baru, STNK hilang, BBN, mutasi, E-Samsat, alamat UPT |
| `permendagri` | 25 | Permendagri Penghitungan Dasar Pengenaan PKB & BBNKB (termasuk tahun 2021–2026) |
| `permen` | 17 | Peraturan Menteri (termasuk Permendagri dasar pengenaan PKB/BBNKB & pajak alat berat 2023–2026) |
| `pmk` | 17 | PMK pedoman pemeriksaan/penagihan pajak daerah, pengalihan pajak, & dana bagi hasil |
| `sop_bapenda` | 14 | SOP layanan informasi publik, maklumat pelayanan, & pedoman PPID Bapenda Jatim |
| `uu` | 13 | UU HKPD (No. 1/2022), UU PDRD lama (No. 28/2009, No. 34/2000, No. 18/1997), UU Pemda, UU Pelayanan Publik |
| `pergub_jatim` | 12 | Peraturan Gubernur Jatim (termasuk Pergub 71/2023, Pergub 13/2021 tentang PKB & BBNKB, Pergub 5/2016, dll.) |
| `putusan_mk` | 9 | Putusan Mahkamah Konstitusi terkait uji materi UU PDRD |
| `pp` | 8 | PP KUPDRD (PP 35/2023), PP 10/2021, PP 55/2016, PP 91/2010, PP 69/2010, PP 65/2001 |
| `laporan_bapenda` | 6 | Laporan Keuangan Audited, CALK, LRA Bapenda Jatim |
| `publikasi_bapenda` | 4 | Majalah Artha Praja Bapenda Jatim (2019–2023) |
| `renstra_bapenda` | 2 | Renstra Bapenda Jatim 2019–2024 dan 2025–2026 |
| `pengumuman_bapenda` | 1 | Pengumuman resmi Bapenda Jatim |
| `perpres` | 1 | Peraturan Presiden terkait pajak/kendaraan |

### 3.4. Distribusi Status Keberlakuan (`validity_status`)
| Status Keberlakuan | Jumlah | Peran dalam Evaluasi RAG |
| :--- | :---: | :--- |
| `berlaku` | 168 | Sumber utama jawaban regulasi aktif & prosedur layanan |
| `informasional` | 78 | Konteks berita kebijakan & layanan resmi Bapenda Jatim |
| `dicabut` | 33 | Uji *temporal reasoning* & pencegahan halusinasi aturan usang (mis. UU 28/2009, Perda Jatim 9/2010) |
| `perlu_verifikasi` | 17 | Perda historis tanpa label status eksplisit dari portal sumber (ditandai untuk verifikasi manual lanjutan) |
| `berlaku_periodik` | 11 | Uji kesadaran masa berlaku program insentif/pemutihan PKB |
| `diubah` | 1 | Uji konflik & pembaruan pasal (Perda Jatim No. 8/2023 yang diubah oleh Perda Jatim No. 3/2026) |

### 3.5. Distribusi Topik (Multi-Label)
`pkb` (106), `pajak_daerah` (101), `pajak_daerah_umum` (71), `bbnkb` (48), `prosedur_layanan` (44), `opsen` (33), `hkpd` (31), `insentif_pemutihan` (15).

### 3.6. Contoh Dokumen Regulasi Inti yang Berhasil Dikumpulkan
| Regulasi Inti | Tahun | Status | Lokasi File (relatif terhadap `data/raw/`) |
| :--- | :---: | :---: | :--- |
| UU No. 1 Tahun 2022 tentang HKPD | 2022 | `berlaku` | `documents/uu/2022/kemenkeu_2022_uu_1_tahun_2022_hubungan_keuangan_antara_pemerintah_pu.pdf` |
| UU No. 28 Tahun 2009 tentang PDRD | 2009 | `dicabut` | `documents/uu/2009/peraturan_go_2009_undang_undang_pemerintah_pusat_nomor_28_tahun_2009_ten.pdf` |
| PP No. 35 Tahun 2023 tentang KUPDRD | 2023 | `berlaku` | `documents/pp/2023/peraturan_go_2023_peraturan_pemerintah_pemerintah_pusat_nomor_35_tahun_2.pdf` |
| Perda Prov. Jatim No. 3 Tahun 2026 (Perubahan Perda 8/2023) | 2026 | `berlaku` | `documents/perda_provinsi_jatim/2026/dprd_jatim_2026_peraturan_daerah_provinsi_jawa_timur_nomor_3_tahun_202.html` |
| Perda Prov. Jatim No. 8 Tahun 2023 tentang PDRD | 2023 | `diubah` | `documents/perda_provinsi_jatim/2023/dprd_jatim_2023_peraturan_daerah_provinsi_jawa_timur_nomor_8_tahun_202.pdf` |
| Perda Prov. Jatim No. 9 Tahun 2010 tentang Pajak Daerah | 2010 | `dicabut` | `documents/perda_provinsi_jatim/2010/peraturan_go_2010_peraturan_daerah_provinsi_jawa_timur_nomor_9_tahun_201.html` |
| Pergub Jatim No. 71 Tahun 2023 | 2023 | `berlaku` | `documents/pergub_jatim/2023/bapenda_reg_2023_pergub_71_tahun_2023.pdf` |
| Pergub Jatim No. 13 Tahun 2021 tentang PKB dan BBNKB | 2021 | `berlaku` | `documents/pergub_jatim/2021/bapenda_reg_2021_pergub_no_13_tahun_2021_tentang_pkb_dan_bbnkb.pdf` |
| Permendagri No. 11 Tahun 2026 (Dasar Pengenaan PKB/BBNKB/PAB) | 2026 | `berlaku` | `documents/permen/2026/peraturan_go_2026_peraturan_menteri_kementerian_dalam_negeri_nomor_11_ta.pdf` |
| Permendagri No. 7 Tahun 2025 (Dasar Pengenaan PKB/BBNKB/PAB) | 2025 | `berlaku` | `documents/permen/2025/peraturan_go_2025_peraturan_menteri_kementerian_dalam_negeri_nomor_7_tah.pdf` |
| Perda Kab. Bangkalan / Lumajang / Banyuwangi / Sidoarjo No. 1/2024 & Kota Kediri No. 6/2023 | 2023–2024 | `berlaku` | `documents/perda_kabkota_jatim/<tahun>/...` |

---

## 4. Peta Lokasi File & Artefak Tahap 1

Seluruh keluaran Tahap 1 tersimpan di dalam workspace `d:/Semester 5/NLP/pkb-jatim-rag-benchmark/`:

| Kategori | Path File / Folder | Fungsi / Isi |
| :--- | :--- | :--- |
| **Korpus Mentah** | `data/raw/documents/` | 308 dokumen resmi (152 PDF + 156 HTML) terkelompok berdasarkan `<doc_type>/<year>/` |
| **Register Metadata** | `data/raw/source_register.csv` | Tabel metadata lengkap 308 dokumen (`doc_id`, `title`, `doc_type`, `year`, `source_url`, `fetched_at`, `license`, `validity_status`, `sha256`, `source_portal`, `jurisdiction`, `topic`, `file_path`, `content_type`, `status_notes`) |
| **Manifest Integritas** | `data/raw/corpus_manifest.sha256` | Daftar hash SHA-256 untuk seluruh 308 file mentah (terverifikasi 0 error) |
| **Kode Pengumpul** | `src/ingestion/downloader.py` | Skrip *polite multi-source crawler*, filter relevansi, normalisasi status, dan deduplikasi |
| **Utilitas Hashing** | `src/observability/hashing.py` | Pembuat dan verifikator manifest SHA-256 |
| **Dokumentasi Etika** | `docs/ethics_and_licensing.md` | Catatan legalitas dokumen, hak pakai/lisensi, akses portal, dan kebijakan PII |
| **Dependensi Proyek** | `pyproject.toml` | Penambahan dependensi `requests` dan `beautifulsoup4` |
| **Laporan Tahap 1** | `docs/final_report/tahap_1_corpus_collection.md` | Dokumen laporan ini |

---

## 5. Catatan & Rekomendasi Sebelum Tahap 2

1. **Penambahan Opsional (Manual Terkurasi)**: Jika penelitian membutuhkan teks lengkap PDF untuk Pergub Jatim terbaru yang saat ini hanya tersedia di portal berproteksi Cloudflare (`jdih.jatimprov.go.id` / `peraturan.bpk.go.id`)—seperti **Pergub Jatim No. 34/2024** (Juklak Pemungutan Pajak Daerah), **Pergub Jatim No. 40/2024**, dan **Pergub Jatim No. 12/2025** (Dasar Pengenaan PKB/BBNKB/PAB)—dokumen tersebut dapat diunduh manual melalui browser, diletakkan di `data/raw/documents/pergub_jatim/<tahun>/`, lalu didaftarkan ke `source_register.csv` dan di-rehash ke `corpus_manifest.sha256`.
2. **Verifikasi 17 Perda Historis**: 17 Perda lama yang berstatus `perlu_verifikasi` (sebagian besar Perda tahun 1980–2012) dapat ditinjau cepat saat Tahap 2/Tahap 5 agar klasifikasi status keberlakuannya 100% tuntas.
3. **Kesiapan Tahap 2**: Korpus mentah sudah siap diproses pada **Tahap 2 — Document Processing & Eksperimen A1 (Chunking)** melalui `src/ingestion/pdf_parser.py` dan `src/ingestion/chunkers.py`.

---

## 6. Kesimpulan & Keputusan yang Diambil

- **Keputusan Korpus:** Korpus resmi dikunci pada **308 dokumen unik** (`152 PDF` + `156 HTML`) dari 4 portal pemerintah terbuka yang mengizinkan crawling etis, sehingga target minimal ≥ 300 dokumen terpenuhi tanpa melanggar proteksi anti-bot.
- **Keputusan Integritas & Status Hukum:** Seluruh berkas tercatat lengkap pada `data/raw/source_register.csv` dan `data/raw/corpus_manifest.sha256` (`0 error`), serta mencakup variasi status (`berlaku`, `diubah`, `dicabut`, `berlaku_periodik`) agar sistem RAG dapat diuji terhadap perubahan regulasi (mis. UU 28/2009 → UU 1/2022; Perda Jatim 9/2010 → Perda 8/2023 → Perubahan Perda 3/2026).
- **Lanjut ke Tahap 2:** Seluruh 308 berkas diteruskan sebagai input tunggal untuk ekstraksi teks dan eksperimen chunking A1.

