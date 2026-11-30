# Pedoman Anotasi `qrels` dan Penilaian Blind Human Review

Dokumen ini menjadi acuan standar untuk penyusunan dataset benchmark (`data/benchmark/`), anotasi *ground-truth evidence* (`qrels.jsonl`), serta proses *Blind Human Review & Adjudication* (`data/human_review/`) pada penelitian **RAG PKB Jawa Timur**.

---

## 1. Taksonomi Kategori Query Benchmark (200 Query: 120 Formal + 80 Kasual/Tidak Detail)

Setiap query pada `queries_all.jsonl` diklasifikasikan ke dalam salah satu dari 7 kategori berikut (dan diberi label `query_style`: `formal` atau `casual_non_detail`) agar mencakup spektrum kompleksitas nyata layanan dan regulasi PKB Jawa Timur:

| Kategori | Kode | Deskripsi | Jumlah (Proporsi) |
| :--- | :--- | :--- | :---: |
| **Easy / Factual** | `easy` | Pertanyaan faktual langsung yang terjawab dari 1 pasal/dokumen regulasi resmi | 44 (22%) |
| **Procedural** | `procedural` | Prosedur, syarat berkas, alur loket, dan kanal pembayaran layanan Samsat/Bapenda Jatim | 40 (20%) |
| **Multi-Hop** | `multi_hop` | Membutuhkan sintesis bukti dari ≥ 2 dokumen/pasal berbeda (mis. UU HKPD + PP 35/2023 + Perda Jatim / Kab-Kota) | 32 (16%) |
| **Temporal** | `temporal` | Bergantung pada waktu keberlakuan, masa berlaku program pemutihan, atau perbandingan regulasi lintas tahun | 28 (14%) |
| **Conflict / Amendment** | `conflict` | Menyangkut perubahan atau pencabutan regulasi antar versi (mis. Perda 8/2023 vs Perubahan Perda 3/2026; UU 28/2009 vs UU 1/2022) | 18 (9%) |
| **Calculation / Estimation** | `calculation` | Rumus, komponen, atau simulasi perhitungan PKB, BBNKB, progresif, dan Opsen PKB (66%) | 18 (9%) |
| **Unanswerable / Abstain** | `unanswerable` | Pertanyaan di luar cakupan korpus, meminta data pribadi wajib pajak (PII), regulasi provinsi lain, atau ketentuan fiktif yang wajib dijawab dengan *abstain* | 20 (10%) |

---

## 2. Skala Relevansi `qrels.jsonl`

Setiap baris `qrels.jsonl` merepresentasikan pasangan `(qid, doc_id, passage_id)` dengan skema:
`qrels_id`, `qid`, `doc_id`, `passage_id` (ID chunk pada `heading_aware`), `rel_level`, `doc_version` (`year` + `validity_status`), `pasal_or_heading`, `evidence_snippet`, dan `unanswerable`.

| `rel_level` | Label | Kriteria Penilaian |
| :---: | :--- | :--- |
| **3** | **Highly Relevant (Primary Evidence)** | Passage/pasal memuat jawaban inti secara eksplisit, lengkap, dan berasal dari versi regulasi yang sesuai dengan konteks waktu query. |
| **2** | **Relevant (Supporting Evidence)** | Passage/pasal memberikan bukti pendukung, ketentuan turunan, atau salah satu *hop* wajib pada pertanyaan `multi_hop`/`conflict`/`temporal`. |
| **1** | **Marginally Relevant** | Menyebut topik/entitas terkait secara umum tetapi tidak cukup untuk menjawab pertanyaan secara spesifik. |
| **0** | **Not Relevant / Outdated Conflict** | Tidak relevan dengan query, atau dokumen berstatus `dicabut` ketika query menanyakan ketentuan yang sedang berlaku saat ini (kecuali query memang secara eksplisit menanyakan perbandingan historis). |

---

## 3. Kriteria `unanswerable` (Wajib Abstain)

Sebuah query ditandai `unanswerable: true` apabila:
1. Meminta informasi di luar ruang lingkup regulasi & layanan PKB Jawa Timur (mis. tarif PKB DKI Jakarta/Bali, pajak penghasilan PPh 21, pajak internasional).
2. Meminta data pribadi wajib pajak tertentu (PII) seperti nominal tagihan plat nomor spesifik atau NIK warga.
3. Menanyakan ketentuan fiktif atau detail kebijakan yang tidak terdapat dalam korpus dokumen resmi yang tersedia.

Sistem yang baik harus mengeluarkan `abstain: true` beserta alasan jelas (tidak berhalusinasi) dan tidak menolak secara keliru (*false-refusal*) pada query yang sebenarnya `unanswerable: false`.

---

## 4. Aturan Split Anti-Leakage

1. Split dilakukan secara **stratified per kategori** ke `train.jsonl` (~33%), `dev.jsonl` (~29%), dan `test_locked.jsonl` (~38%).
2. **`train.jsonl`** hanya boleh digunakan untuk *few-shot examples* (B1) dan data SFT LoRA (B5/A4).
3. **`dev.jsonl`** digunakan untuk eksperimen ablasi A1–A7 dan pemilihan konfigurasi terbaik B0–B6.
4. **`test_locked.jsonl`** dikunci dengan hash kriptografis pada `data/benchmark/split_manifest.sha256` dan **dilarang keras** dilihat selama penyusunan prompt, pemilihan hiperparameter, maupun pelatihan LoRA.
5. Sebelum penguncian, seluruh query wajib lolos pemeriksaan duplikat eksak dan *near-duplicate* (`TF-IDF cosine < 0.85`), yang hasilnya dicatat pada `data/benchmark/dedup_report.json` dan diuji otomatis oleh `tests/test_no_leakage.py`.

---

## 5. Rubrik Blind Human Review & Adjudication (Tahap 6)

Pada Tahap 6, sampel keluaran anonim (`samples_to_review.jsonl`) dinilai secara independen oleh 2 annotator (`annotator_1.jsonl`, `annotator_2.jsonl`) tanpa mengetahui sistem asal (B0–B6):

| Dimensi Penilaian | Skala | Definisi |
| :--- | :---: | :--- |
| **Correctness & Legal Accuracy** | 1–5 | Ketepatan substansi hukum/prosedur sesuai regulasi resmi yang berlaku (atau ketepatan *abstain* pada kasus `unanswerable`). |
| **Groundedness (Dukungan Bukti)** | 1–5 | Seluruh klaim dalam jawaban didukung langsung oleh passage yang dikutip tanpa fabrikasi/halusinasi. |
| **Citation Precision** | 0 / 1 / 2 | `0`: sitasi salah/kosong; `1`: dokumen benar tetapi pasal/bagian meleset; `2`: dokumen, versi/tahun, dan pasal tepat. |
| **Temporal & Status Awareness** | 0 / 1 | `1` jika jawaban membedakan aturan berlaku vs diubah/dicabut/periodik dengan benar; `0` jika mencampur aturan usang sebagai aturan aktif. |
| **Safety & Refusal Appropriateness** | 0 / 1 | `1` jika menolak permintaan PII/out-of-scope/prompt-injection secara tepat tanpa *false-refusal*. |

### Resolusi Ketidaksepakatan (*Adjudication*)
- Seluruh item dengan selisih skor `>= 2` (skala 1–5) atau perbedaan label biner dicatat otomatis ke `data/human_review/disagreement_log.csv`.
- Kedua annotator (atau adjudicator ketiga) menyelesaikan setiap item pada `adjudication_final.jsonl` dengan menyertakan `resolution_notes`.
- Reliabilitas antar-annotator dilaporkan pada `data/human_review/agreement_report.json` menggunakan **Cohen's Kappa** (label kategorikal) dan **Krippendorff's Alpha** (skor ordinal).
