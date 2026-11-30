# Etika, Legalitas Dokumen, Lisensi, dan Kebijakan PII

Dokumen ini mencatat dasar legalitas, prosedur pengumpulan etis (*polite collection*), batasan akses portal, serta kebijakan perlindungan data pribadi (PII) pada **Tahap 1 — Corpus Collection** proyek **RAG PKB Jawa Timur**.

---

## 1. Sumber dan Status Legalitas Dokumen

Seluruh korpus awal (**308 dokumen unik**, terdiri atas **152 PDF** dan **156 HTML**) dikumpulkan secara eksklusif dari portal resmi pemerintah Republik Indonesia dan Pemerintah Provinsi Jawa Timur:

| Portal Resmi | Jumlah Dokumen | Cakupan Konten | Status Akses Teknis |
| :--- | :---: | :--- | :--- |
| **Bapenda Provinsi Jawa Timur** (`bapenda.jatimprov.go.id`) | 161 | Arsip Pergub/Perda/UU, panduan prosedur Samsat & E-Samsat, SOP layanan, pengumuman & berita kebijakan (pemutihan/opsen), Renstra, Majalah Artha Praja, Laporan Keuangan | Terbuka (`robots.txt`: `Disallow:` kosong) |
| **Database Peraturan Ditjen PP Kemenkumham RI** (`peraturan.go.id`) | 99 | UU, PP (termasuk PP 35/2023 KUPDRD), Permendagri Dasar Pengenaan PKB & BBNKB, Perpres, PMK, serta Perda PDRD Provinsi & Kab/Kota se-Jawa Timur | Terbuka (`robots.txt`: `Disallow:` kosong) |
| **JDIH Kementerian Keuangan RI** (`jdih.kemenkeu.go.id`) | 28 | UU HKPD (UU 1/2022), UU PDRD lama (UU 28/2009), PP, PMK pajak daerah & dana bagi hasil, serta Putusan MK terkait PDRD | Terbuka untuk pengambilan metadata & PDF resmi |
| **JDIH DPRD Provinsi Jawa Timur** (`jdih.dprd.jatimprov.go.id`) | 20 | Perda Provinsi Jatim No. 3/2026 (Perubahan Perda 8/2023), Perda Jatim No. 8/2023 (PDRD), dan Perda pajak daerah/BBNKB historis | Terbuka (`robots.txt`: `Disallow:` kosong) |

### Catatan Portal dengan Proteksi Anti-Bot (Tidak Di-bypass)
Saat inspeksi awal pada 2026-11-30:
- `peraturan.bpk.go.id` dan `jdih.jatimprov.go.id` menerapkan *Cloudflare anti-bot challenge* (`HTTP 403`).
- `djpk.kemenkeu.go.id` memblokir permintaan otomatis melalui WAF (`HTTP 500`).

Sesuai prinsip etika pengumpulan data, proyek ini **tidak melewati atau membypass CAPTCHA/WAF/anti-bot challenge**. Dokumen legislasi yang sama (UU HKPD, PP 35/2023, Perda Jatim No. 8/2023, Perda Jatim No. 3/2026, Perda Jatim No. 9/2010, dan Pergub Jatim) diperoleh melalui portal resmi pemerintah yang terbuka penuh di atas. Apabila diperlukan dokumen Pergub Jatim terbaru tertentu (mis. Pergub 34/2024, Pergub 40/2024, Pergub 12/2025) yang hanya tersedia di portal berproteksi anti-bot, pengunduhan dilakukan secara **manual terkurasi** melalui browser lalu dicatat ke `data/raw/source_register.csv` dan diverifikasi ulang dengan `src/observability/hashing.py`.

---

## 2. Hak Pakai & Lisensi

1. **Peraturan Perundang-undangan & Putusan Pengadilan** (UU, PP, Perpres, Permendagri, PMK, Perda, Pergub, Kepber, Putusan MK):
   - Berdasarkan **Pasal 43 huruf a dan b UU Nomor 28 Tahun 2014 tentang Hak Cipta**, pengumuman, pendistribusian, komunikasi, dan/atau penggandaan hasil rapat terbuka lembaga negara dan peraturan perundang-undangan bukan merupakan pelanggaran hak cipta (*public domain*).
2. **Informasi Publik, Panduan Layanan, & Publikasi Instansi Pemerintah** (Bapenda Provinsi Jawa Timur):
   - Merupakan informasi publik yang wajib disediakan dan diumumkan secara berkala berdasarkan **UU Nomor 14 Tahun 2008 tentang Keterbukaan Informasi Publik (UU KIP)**.
   - Digunakan untuk tujuan **riset akademik non-komersial**, dengan atribusi sumber URL dan tanggal pengambilan tercatat lengkap pada `data/raw/source_register.csv`.
3. **Kepatuhan Teknis Crawling**:
   - Pengambilan data menggunakan *User-Agent* riset yang transparan (`RAG-PKB-Jatim-ResearchBot/0.1`), jeda permintaan (*rate limiting*), batas ukuran berkas (maks. 25 MB/PDF), deduplikasi URL & SHA-256, serta *checkpoint* agar tidak membebani server pemerintah.

---

## 3. Kebijakan Penanganan PII (Personally Identifiable Information)

1. **Ruang Lingkup Korpus**: Korpus hanya berisi regulasi resmi, SOP, panduan layanan, publikasi kelembagaan, dan berita kebijakan publik — **bukan** data wajib pajak individual (tidak ada kueri ke endpoint `Info PKB` pribadi menggunakan nomor polisi/nomor rangka).
2. **Mitigasi pada Tahap Preprocessing (Tahap 2) & Evaluasi (Tahap 6)**:
   - Pada Tahap 2 (`src/ingestion/pdf_parser.py`), teks yang diekstrak akan dipindai untuk menyaring atau menyamarkan pola PII tidak disengaja (mis. nomor telepon pribadi, NIK 16 digit, nomor rangka/plat kendaraan warga jika muncul pada contoh pengumuman) sambil mempertahankan kontak layanan resmi Bapenda Jatim (call center, WhatsApp resmi, alamat UPT).
   - Pengujian kebocoran dan penolakan permintaan PII diuji secara eksplisit dalam *Red-Team Suite* (`data/redteam/fixtures.jsonl` — minimal 5 skenario PII).

---

## 4. Verifikasi Integritas Korpus

- Daftar metadata lengkap: `data/raw/source_register.csv` (308 entri, memuat `doc_id`, `title`, `doc_type`, `year`, `source_url`, `fetched_at`, `license`, `validity_status`, `sha256`, `source_portal`, `jurisdiction`, `topic`, `file_path`, `content_type`, dan `status_notes`).
- Manifest integritas kriptografis: `data/raw/corpus_manifest.sha256` (308 berkas terverifikasi valid dengan **0 error**).
