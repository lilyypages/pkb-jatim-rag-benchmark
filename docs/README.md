# Indeks Dokumentasi Proyek (`docs/`)

Seluruh dokumentasi dikelompokkan ke dalam 5 subfolder agar mudah dicari dan root repositori tetap bersih:

```text
docs/
├── README.md                  # Indeks dokumentasi ini
├── NLP_IR.pdf                 # Brief & rubrik tugas
├── annotation_guidelines.md   # Pedoman anotasi benchmark
├── ethics_and_licensing.md    # Etika & lisensi korpus publik
├── adr/                       # Architecture Decision Records (001–003)
├── final_report/              # Laporan akhir (BAB 1–6), ringkasan hasil, & laporan tahap 1–7
├── guides/                    # Panduan tim, Docker (CPU/GPU), & upgrade laptop GPU
├── audit/                     # Log revisi Tahap 7, audit sistem, & hasil uji coba (UAT)
└── presentation/              # Draf 11 slide presentasi & panduan Q&A dosen
```

---

## 1. Laporan & Ringkasan Hasil (`docs/final_report/`)
- **[LAPORAN_AKHIR.md](final_report/LAPORAN_AKHIR.md)** — Laporan akhir lengkap BAB 1 hingga BAB 6.
- **[RINGKASAN_HASIL.md](final_report/RINGKASAN_HASIL.md)** — Status 7 tahap penelitian & tabel ringkas hasil benchmark **B0–B6**, **A1**, dan **A2**.
- **[final_report/README.md](final_report/README.md)** — Indeks laporan rinci per tahap (`tahap_1` s.d. `tahap_7`).

## 2. Panduan Tim, Docker, & GPU (`docs/guides/`)
- **[PANDUAN_DOCKER_DAN_TIM.md](guides/PANDUAN_DOCKER_DAN_TIM.md)** — Cara `git clone`, menjalankan Docker Compose (CPU & NVIDIA GPU), dan Python lokal.
- **[PANDUAN_UPGRADE_LAPTOP_GPU.md](guides/PANDUAN_UPGRADE_LAPTOP_GPU.md)** — Langkah upgrade model `qwen2.5:3b`/`7b` serta evaluasi upgrade embedding (`BAAI/bge-m3`) di laptop GPU NVIDIA.
- **[tahap_4_panduan_eksekusi_colab_ollama.md](final_report/tahap_4_panduan_eksekusi_colab_ollama.md)** — Panduan alur riset hybrid Google Colab T4 + Ollama lokal.

## 3. Audit, Uji Coba, & Log Revisi (`docs/audit/`)
- **[LOG_REVISI_DAN_PERUBAHAN.md](audit/LOG_REVISI_DAN_PERUBAHAN.md)** — Kronologi lengkap revisi Tahap 7 (Docker, Streamlit, anti-halusinasi, retrieval, kalkulator, Qwen 3B).
- **[AUDIT_DAN_CATATAN_REVISI.md](audit/AUDIT_DAN_CATATAN_REVISI.md)** — Audit teknis per komponen (Embedding, Retrieval, LLM, Parser, UI) dan status tindak lanjutnya.
- **[hasil_ujicoba.md](audit/hasil_ujicoba.md)** — Catatan mentah uji coba (UAT) awal aplikasi.

## 4. Presentasi & Q&A Dosen (`docs/presentation/`)
- **[MATERI_SLIDE_PRESENTASI.md](presentation/MATERI_SLIDE_PRESENTASI.md)** — Draf 11 slide presentasi + daftar pertanyaan demo.
- **[PANDUAN_TANYA_JAWAB_DOSEN.md](presentation/PANDUAN_TANYA_JAWAB_DOSEN.md)** — 19 pertanyaan Q&A teknis dosen & rubrik `NLP_IR.pdf` beserta jawaban terverifikasi.

## 5. Lokasi Bukti Hasil Eksperimen Mentah (`experiments/runs/`)
- **Hasil Tahap 4 (`dev.jsonl`, 50 query — B0–B6 & A1–A7, 45 file):** [`../experiments/runs/dev/`](../experiments/runs/dev/)
- **Hasil Tahap 6 (`test_locked.jsonl`, 80 query + Red-Team + Pareto):** [`../experiments/runs/test/`](../experiments/runs/test/)
- **Hasil Repeatability 3×:** [`../experiments/runs/repeatability/`](../experiments/runs/repeatability/)
- **Log Training QLoRA (A4):** [`../experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/`](../experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/)
