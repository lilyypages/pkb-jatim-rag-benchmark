# Panduan Eksekusi Tahap 4 — Alur Hybrid (Google Colab T4 GPU + Ollama Lokal)

**Base LLM Tunggal (B0–B5 & Default B6):** `Qwen/Qwen2.5-1.5B-Instruct` ([ADR 002](../adr/002-base-llm-and-lora.md))  
**Notebook Siap-Klik Colab:** [experiments/colab_stage4_runner.ipynb](../../experiments/colab_stage4_runner.ipynb)

---

## 1. Gambaran Besar Alur Hybrid (Biar Tidak Bingung!)

Kenapa disebut **Hybrid**? Singkatnya **Cuma 2 Tempat & Tugasnya Jelas**:
- **Google Colab T4 GPU (Gratis)** = khusus untuk **kerja berat sekali jalan** (training QLoRA B5/A4 + menjalankan seluruh benchmark B0–B6 & ablasi A3–A7 dalam ~15 menit).
- **Laptop Lokal (Ollama)** = khusus untuk **kerja ringan & demo** (uji tanya-jawab 1–2 pertanyaan + menjalankan aplikasi FastAPI/UI di **Tahap 7** secara offline).

```mermaid
flowchart LR
    A["1. Laptop + GitHub<br/>(Kode B0-B6, Benchmark 200 query, Notebook Colab)"] --> B["2. Buka Notebook di Google Colab T4<br/>(Klik Run All ~15 menit)"]
    B --> C["3. Colab Hasilkan ZIP<br/>(experiments/runs/dev + lora_adapters)"]
    C --> D["4. Ekstrak ZIP ke Laptop<br/>(Hasil resmi masuk repo & analisis Tahap 6)"]
    D --> E["5. Laptop + Ollama (qwen2.5:1.5b)<br/>(Demo Aplikasi Tahap 7 offline 2-4 dtk/query)"]
```

---

## 2. Langkah Praktis di Google Colab T4 GPU (Cukup 4 Klik!)

Anda **TIDAK perlu copy-paste kode** — semuanya sudah dibungkus dalam 1 notebook siap jalan!

1. **Buka langsung notebook di Colab** lewat tautan ini (setelah commit Tahap 4 di-push ke GitHub):  
   `https://colab.research.google.com/github/lilyypages/pkb-jatim-rag-benchmark/blob/main/experiments/colab_stage4_runner.ipynb`
2. Ubah Runtime ke GPU: klik menu **Runtime → Change runtime type → T4 GPU → Save**.
3. Jalankan **Cell 1 s.d. Cell 6** secara berurutan (semua sel sudah **fail-fast**, akan langsung berhenti jika ada kendala sehingga tidak pernah men-zip folder kosong):
   - **Cell 1:** Cek GPU T4, `git clone` repo Anda, install library (`peft`, `bitsandbytes`, `faiss-cpu`, dll.).
   - **Cell 2:** Klik tombol **`Choose Files`** lalu upload **`colab_data_bundle.zip`** (27.9 MB, sudah disiapkan di folder root proyek laptop Anda). Colab otomatis mengekstrak index FAISS yang 100% identik dengan laptop + membangun ulang `bm25.pkl` dalam ~3 detik! *(Opsional: simpan `colab_data_bundle.zip` di Google Drive `MyDrive/` lalu ubah `USE_GOOGLE_DRIVE = True` jika tidak ingin upload ulang).*
   - **Cell 3:** Buat SFT data anti-leakage (`sft_qlora_train.jsonl` + `sft_qlora_val.jsonl`) lalu latih adapter **QLoRA 4-bit** (~3–4 menit).
   - **Cell 4:** Jalankan perbandingan utama **B0–B6** pada `dev.jsonl` (50 query, 100% seragam backend `huggingface`).
   - **Cell 5:** Jalankan ablasi terkontrol **A3, A6, A4, A5, A7** pada `dev.jsonl`.
   - **Cell 6:** Verifikasi semua file output lengkap, cetak tabel ringkasan Markdown di layar, + otomatis mengunduh file **`stage4_colab_outputs.zip`** ke laptop Anda!
4. **Pindahkan hasil ke laptop Anda:**
   - Ekstrak isi `stage4_colab_outputs.zip` langsung ke folder root `d:\Semester 5\NLP\pkb-jatim-rag-benchmark\` (pastikan folder `experiments/` di dalam ZIP menyatu ke `experiments/` di root, bukan membuat subfolder `stage4_colab_outputs/`).
   - Otomatis terisi:
     - `experiments/runs/dev/*_summary.json` & `*_comparison.json` (hasil resmi B0–B6 & A3–A7!)
     - `experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/` (bobot adapter LoRA + `training_logs.json`!)

---

## 3. Langkah Praktis di Laptop Lokal (Ollama — Untuk Uji Interaktif & Demo Tahap 7)

> **Catatan:** Ollama **TIDAK memerlukan login atau akun** untuk menjalankan model lokal! Jika aplikasi Ollama meminta sign-in di antarmuka/web, lewati/tutup saja — jalankan langsung lewat PowerShell.

1. Unduh & install Ollama untuk Windows di [https://ollama.com/download](https://ollama.com/download).
2. Buka **PowerShell baru** (agar PATH `ollama` terdeteksi) dan unduh model base tunggal kita (sekali saja, ~1 GB):
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
3. Coba 1 pertanyaan kasual langsung di laptop:
   ```powershell
   python -c "from src.rag.pipelines import build_pipeline_from_yaml; p=build_pipeline_from_yaml('configs/systems/b6_agentic_guarded.yaml', backend_override='ollama'); r,_=p.run('Saya punya 2 motor matic 150 cc di Jatim, kena pajak progresif gak?'); print(r.model_dump_json(indent=2))"
   ```
4. *(Opsional)* Uji cepat 10 query `dev` lokal:
   ```powershell
   python -m experiments.run_b0_to_b6 --backend ollama --split dev --systems b3,b4,b6 --limit 10
   ```

---

## 4. Ringkasan Peta Kode Tahap 4

| Komponen | Lokasi File | Fungsi |
| :--- | :--- | :--- |
| **Notebook 1-Klik Colab** | `experiments/colab_stage4_runner.ipynb` | Menjalankan seluruh QLoRA + B0–B6 + A3–A7 di Colab T4 |
| **ADR Base LLM & LoRA** | `docs/adr/002-base-llm-and-lora.md` | Justifikasi `Qwen2.5-1.5B-Instruct`, Hybrid, & QLoRA |
| **Konfigurasi** | `configs/base_model.yaml`, `configs/systems/b0..b6.yaml`, `configs/ablations/a3..a7.yaml` | Definisi base model tunggal, 7 sistem, & 5 ablasi RAG |
| **Prompt Registry (v1.0)** | `prompts/registry.json` & `prompts/*.txt` | 6 prompt terversi (anti-leakage, few-shot dari `train.jsonl`) |
| **Core RAG (`src/rag/`)** | `schemas.py`, `llm_client.py`, `query_planner.py`, `verifier.py`, `tools.py`, `pipelines.py` | Kontrak JSON, 4 backend LLM, query expansion kasual→hukum, verifier A3, tools & guardrails B6/A5, orkestrasi B0–B6 |
| **Training LoRA (`src/training/`)** | `prepare_sft_data.py`, `train_lora.py` | Split internal `sft_qlora_train` + `sft_qlora_val` (0 leakage) + QLoRA 4-bit |
| **Evaluasi & Runner** | `src/evaluation/{generation_metrics,agent_metrics,harness}.py`, `experiments/{run_b0_to_b6,run_ablations}.py` | Groundedness, CitPrec, False-Refusal, **False-Confident Rate**, `verify_test_lock()` |
| **Unit Tests** | `tests/{test_chunkers,test_no_leakage,test_schema_contract,test_tool_guardrails}.py` | 23 pengujian otomatis (`pytest`) |
