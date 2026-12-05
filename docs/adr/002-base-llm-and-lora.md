# ADR 002: Pemilihan Base LLM Tunggal (B0–B5), Strategi Hybrid Ollama + Colab GPU, dan LoRA/QLoRA (A4)

## Status
Accepted (30 November 2026)

## Konteks
Tahap 4 penelitian **RAG PKB Jawa Timur** membandingkan tujuh sistem (**B0–B6**) dan tujuh eksperimen ablasi terkontrol (**A1–A7**), termasuk fine-tuning **LoRA/QLoRA** pada model *compact* (`0.5B–3B`) untuk **B5** dan **A4**.

Persyaratan metodologis dan teknis:
1. **Fairness B0–B5:** Sistem B0 sampai B5 wajib menggunakan **satu base LLM tunggal yang sama** dengan parameter sampling & seed terkontrol (`temperature=0.0`, `top_p=1.0`, `seed=42`) agar selisih kinerja murni disebabkan oleh arsitektur RAG/prompt/verifier/LoRA, bukan pergantian model dasar.
2. **Kendala Hardware Lokal:** Mesin pengembangan lokal menggunakan CPU 12-core, 15,69 GB RAM, tanpa GPU CUDA.
3. **Volume Eksperimen & Demo:** Eksperimen B0–B6, A3–A7, *repeatability* 3×, dan *Red-Team* memerlukan ~1.200–1.500 inferensi LLM + 1 sesi pelatihan LoRA, sedangkan Tahap 7 memerlukan demo aplikasi lokal yang responsif.

---

## Keputusan

### 1. Base LLM Tunggal (B0–B5 & Default B6): `Qwen/Qwen2.5-1.5B-Instruct`
- **Alasan Pemilihan:**
  - Berada tepat di rentang model *compact* (`0.5B–3B`) sesuai spesifikasi proyek, sehingga mendukung pelatihan LoRA/QLoRA secara langsung (B5/A4).
  - Performa Bahasa Indonesia, kepatuhan skema JSON terstruktur, dan kemampuan *instruction-following* jauh lebih stabil dibandingkan model 0.5B, namun tetap cukup ringan untuk berjalan di **Ollama CPU (GGUF Q4_K_M ~1,1 GB RAM)** maupun **Google Colab T4 GPU (15 GB VRAM gratis)**.
  - Lisensi *open-weights* (Apache 2.0), deterministik, biaya \$0, dan dapat direproduksi 100%.

### 2. Strategi Eksekusi Hybrid: **Ollama Lokal + Google Colab T4 GPU**
- **Lokal (Laptop CPU via Ollama `qwen2.5:1.5b`):** Pengembangan, uji cepat B0–B4 & B6, serta **Live Demo Aplikasi Tahap 7** (offline, ~2–4 detik/query, 0 rate limit).
- **Google Colab T4 GPU (Gratis, `transformers` + `peft` + `bitsandbytes`):** Pelatihan adapter **LoRA/QLoRA (A4/B5)** (~4 menit untuk 70 sampel `train.jsonl`), serta eksekusi massal benchmark **B0–B6**, **A3–A7**, dan ***repeatability* 3×** (~10–15 menit total).
- Seluruh backend (`ollama`, `huggingface`, `openai_compatible`, `mock`) diakses melalui satu antarmuka seragam di `src/rag/llm_client.py` dan dikontrol lewat `configs/base_model.yaml`.

### 3. Strategi Fine-Tuning LoRA/QLoRA (A4 & B5)
- **Data Latih:** Eksklusif dari `data/benchmark/splits/train.jsonl` (70 query) yang diformat oleh `src/training/prepare_sft_data.py` menjadi `data/benchmark/sft_train_only.jsonl` (dilengkapi *assertion* anti-leakage terhadap `dev.jsonl` dan `test_locked.jsonl`).
- **Konfigurasi LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, `epochs=3`, `lr=2e-4`, `seed=42`, menggunakan 4-bit NF4 QLoRA otomatis saat berjalan di CUDA GPU (`bitsandbytes`) dan fallback FP32 LoRA di CPU.
- **Artefak:** Bobot adapter disimpan di `experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/` beserta `training_logs.json`.

---

## Konsekuensi
- **Positif:** Perbandingan B0–B5 100% *apple-to-apple* pada base model tunggal; biaya riset \$0; eksperimen berat cepat di Colab T4; aplikasi produksi Tahap 7 jalan mulus offline di laptop via Ollama.
- **Trade-off:** Kuantisasi Ollama (`Q4_K_M`) sedikit berbeda numerik dengan FP16/4-bit NF4 `transformers`. Oleh karena itu, untuk **angka benchmark resmi laporan akhir**, seluruh sistem B0–B6 dan ablasi A3–A7 disarankan dijalankan pada **backend yang seragam** (mis. semua di Colab T4 `huggingface`, atau B0–B4 & B6 di Ollama dan B5 via adapter ter-merge GGUF di Ollama).
