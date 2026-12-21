# Indeks Dokumentasi Proyek (`docs/`)

Seluruh dokumentasi dikelompokkan ke dalam 4 subfolder agar mudah dicari dan root repositori tetap bersih:

```text
docs/
├── README.md                  # Indeks dokumentasi ini
├── annotation_guidelines.md   # Pedoman anotasi benchmark
├── ethics_and_licensing.md    # Etika & lisensi korpus publik
├── adr/                       # Architecture Decision Records (001–003)
├── final_report/              # Ringkasan hasil & laporan rinci tahap 1–7
├── guides/                    # Panduan tim, Docker (CPU/GPU), & upgrade laptop GPU
└── audit/                     # Log revisi Tahap 7, audit sistem, & hasil uji coba (UAT)
```

---

## 1. Laporan & Ringkasan Hasil (`docs/final_report/`)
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

## 4. Lokasi Bukti Hasil Eksperimen Mentah (`experiments/runs/`)
- **Hasil Tahap 4 (`dev.jsonl`, 50 query — B0–B6 & A1–A7, 45 file):** [`../experiments/runs/dev/`](../experiments/runs/dev/)
- **Hasil Tahap 6 (`test_locked.jsonl`, 80 query + Red-Team + Pareto):** [`../experiments/runs/test/`](../experiments/runs/test/)
- **Hasil Repeatability 3×:** [`../experiments/runs/repeatability/`](../experiments/runs/repeatability/)
- **Log Training QLoRA (A4):** [`../experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/`](../experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/)
