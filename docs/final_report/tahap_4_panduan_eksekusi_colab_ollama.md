# Panduan Eksekusi Tahap 4 — Hybrid (Ollama Lokal + Google Colab T4 GPU)

**Proyek:** Benchmark & Sistem RAG Regulasi Pajak Kendaraan Bermotor (PKB) Jawa Timur  
**Base LLM Tunggal (B0–B5 & Default B6):** `Qwen/Qwen2.5-1.5B-Instruct` ([ADR 002](../adr/002-base-llm-and-lora.md))  
**Status Infrastruktur Kode:** 100% siap jalan (`23/23` unit test lulus, seluruh sistem **B0–B6** dan ablasi **A1–A7** terverifikasi *end-to-end*).

---

## 1. Pembagian Tugas: Mana yang Lokal, Mana yang Ollama, Mana yang Google Colab?

Karena laptop Anda menggunakan **CPU 12-core, 15,69 GB RAM, tanpa GPU CUDA**, pembagian eksekusi terbaik adalah **Hybrid**:

| Komponen / Eksperimen | Jalankan di Mana? | Estimasi Waktu | Status |
| :--- | :--- | :---: | :---: |
| **A1 (Chunking) & A2 (Retrieval)** pada `dev.jsonl` | **Laptop Lokal (CPU)** — sudah dijalankan & tersimpan di `experiments/runs/dev/a1_a2_official_dev.json` | Selesai | ✅ Selesai |
| **Dataset SFT Anti-Leakage (`sft_train_only.jsonl`)** | **Laptop Lokal (CPU)** — sudah dibuat dari `train.jsonl` (70 sampel, 0 leakage) | Selesai | ✅ Selesai |
| **Uji Unit & Smoke Test B0–B6 (`--backend mock`)** | **Laptop Lokal (CPU)** | ~30 detik | ✅ Selesai |
| **Training LoRA/QLoRA (B5 & A4)** | **Google Colab T4 GPU (Gratis)** — 4-bit NF4 QLoRA `Qwen2.5-1.5B-Instruct` | **~3–5 menit** | ▶️ Siap dijalankan |
| **Eksperimen Penuh B0–B6 & Ablasi A3, A4, A5, A6, A7 pada `dev.jsonl`** | **Google Colab T4 GPU (Rekomendasi Utama untuk Laporan Resmi — 100% seragam backend `huggingface`)** *atau* **Ollama Lokal** untuk B0–B4 & B6 | Colab T4: **~10–15 menit** total<br>Ollama CPU: ~25–40 menit | ▶️ Siap dijalankan |
| **Uji Cepat Interaktif & Live Demo Aplikasi (Tahap 7)** | **Ollama Lokal di Laptop (`qwen2.5:1.5b`)** | **~2–4 detik/query** | ▶️ Siap dijalankan |

> **Tips Metodologi Penting (Fairness B0–B5):**  
> Untuk tabel angka resmi di laporan akhir, jalankan **seluruh B0–B6 dan A3–A7 pada satu backend yang sama** di **Google Colab T4 (`--backend huggingface`)** supaya B0–B4, B5 (LoRA), dan B6 menggunakan bobot base model & kuantisasi yang 100% identik. Gunakan **Ollama lokal** di laptop untuk uji interaktif harian dan Demo App Tahap 7!

---

## 2. Panduan Eksekusi di Google Colab T4 GPU (Gratis) — **Tinggal Copy-Paste per Cell**

Buka [Google Colab](https://colab.research.google.com/) → **Runtime → Change runtime type → T4 GPU**, lalu jalankan cell berikut secara berurutan:

### Cell 1 — Clone Repo & Install Dependensi GPU + LoRA
```bash
!git clone https://github.com/lilyypages/pkb-jatim-rag-benchmark.git
%cd pkb-jatim-rag-benchmark
!pip install -q sentence-transformers faiss-cpu rank-bm25 pymupdf pypdf pydantic pyyaml peft bitsandbytes accelerate datasets
```

### Cell 2 — Reproduksi Korpus & Index Lokal di Colab *(hanya jika belum meng-upload folder `data/indexes/` dari Google Drive)*
> **Cara Cepat (Rekomendasi):** Upload folder `data/indexes/` (285 MB) dan `data/processed/chunks_heading_aware/` (25 MB) dari laptop ke Google Drive Anda sekali saja, lalu mount Drive di Colab (`~10 detik` langsung siap tanpa menunggu encoding ulang!).
```python
# Opsi A (Cepat — mount dari Google Drive):
from google.colab import drive
drive.mount('/content/drive')
# Contoh salin index dari Drive ke repo Colab:
# !cp -r /content/drive/MyDrive/pkb-jatim-data/indexes/* data/indexes/
# !cp -r /content/drive/MyDrive/pkb-jatim-data/chunks_heading_aware/* data/processed/chunks_heading_aware/
```
*(Opsi B — jika ingin membangun ulang penuh di Colab T4 GPU: jalankan `!python -m src.ingestion.downloader --delay 0.25 --max-docs 350`, `!python -m src.ingestion.pdf_parser`, `!python -m src.ingestion.chunkers`, dan `!python -m src.retrieval.retriever_pipeline` — di GPU T4 encoding 29.847 chunk hanya butuh **~2 menit**!)*

### Cell 3 — Siapkan SFT Data (Anti-Leakage) & Latih Adapter LoRA/QLoRA (A4 / B5)
```bash
!python -m src.training.prepare_sft_data
!python -m src.training.train_lora --config configs/ablations/a4_lora.yaml --epochs 3
```
**Output yang dihasilkan:**
- `experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/` (bobot adapter LoRA + tokenizer)
- `experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/training_logs.json`

### Cell 4 — Jalankan Perbandingan Utama B0–B6 pada `dev.jsonl` (50 Query)
```bash
!python -m experiments.run_b0_to_b6 --backend huggingface --split dev --systems b0,b1,b2,b3,b4,b5,b6
```
**Output:**
- `experiments/runs/dev/b0_direct_huggingface_summary.json` s.d. `b6_agentic_guarded_huggingface_summary.json`
- `experiments/runs/dev/b0_to_b6_huggingface_comparison.json`

### Cell 5 — Jalankan Ablasi Terkontrol A3, A4, A5, A6, A7 pada `dev.jsonl` (Urutan Sesuai Metodologi)
```bash
# Eksperimen ke-2: Verifier (A3) & Adaptive Policy (A6)
!python -m experiments.run_ablations --ablation a3 --backend huggingface --split dev
!python -m experiments.run_ablations --ablation a6 --backend huggingface --split dev

# Eksperimen ke-3: LoRA (A4) & Guarded Tools (A5)
!python -m experiments.run_ablations --ablation a4 --backend huggingface --split dev
!python -m experiments.run_ablations --ablation a5 --backend huggingface --split dev

# Eksperimen ke-4: Context Budget 2k vs 6k (A7)
!python -m experiments.run_ablations --ablation a7 --backend huggingface --split dev
```

### Cell 6 — Unduh / Simpan Hasil Eksperimen & Adapter LoRA ke Laptop / Drive
```bash
!zip -r stage4_colab_outputs.zip experiments/runs/dev experiments/models/lora_adapters/qwen25_1_5b_pkb_lora
from google.colab import files
files.download('stage4_colab_outputs.zip')
```
Setelah diunduh, ekstrak `stage4_colab_outputs.zip` ke root folder laptop `d:\Semester 5\NLP\pkb-jatim-rag-benchmark\` sehingga seluruh hasil eksperimen resmi dan adapter LoRA masuk ke repositori Anda.

---

## 3. Panduan Eksekusi di Laptop Lokal (Ollama) — Untuk Uji Cepat & Live Demo Tahap 7

### Langkah 1 — Install Ollama di Windows
1. Unduh installer resmi Windows di [https://ollama.com/download](https://ollama.com/download) lalu install.
2. Buka PowerShell baru dan tarik model base tunggal kita:
```powershell
ollama pull qwen2.5:1.5b
```
3. Pastikan server Ollama aktif (otomatis berjalan di `http://localhost:11434`):
```powershell
ollama list
```

### Langkah 2 — Uji Cepat Sistem B0–B4 & B6 Secara Lokal di Laptop
Karena `configs/base_model.yaml` sudah default ke `backend: ollama` (`qwen2.5:1.5b`), Anda bisa langsung mencoba:
```powershell
# Uji cepat 10 query dev pada B3, B4, dan B6:
python -m experiments.run_b0_to_b6 --backend ollama --split dev --systems b3,b4,b6 --limit 10

# Atau jalankan ablasi A3 (No-Verifier vs Verifier+Repair) secara lokal:
python -m experiments.run_ablations --ablation a3 --backend ollama --split dev --limit 15
```

### Langkah 3 — Uji Interaktif 1 Pertanyaan (Contoh Bahasa Kasual / Tidak Detail)
```powershell
python -c "from src.rag.pipelines import build_pipeline_from_yaml; p=build_pipeline_from_yaml('configs/systems/b6_agentic_guarded.yaml', backend_override='ollama'); r, tr=p.run('Saya punya 2 motor matic 150 cc di Jatim, kena pajak progresif gak?'); print(r.model_dump_json(indent=2))"
```

---

## 4. Ringkasan Peta Kode Tahap 4

| Komponen | Lokasi File | Fungsi |
| :--- | :--- | :--- |
| **ADR Base LLM & LoRA** | `docs/adr/002-base-llm-and-lora.md` | Justifikasi `Qwen2.5-1.5B-Instruct`, Hybrid Ollama+Colab, & QLoRA A4 |
| **Konfigurasi Model & Sistem** | `configs/base_model.yaml`, `configs/systems/b0..b6.yaml` | Definisi base model tunggal & 7 sistem B0–B6 |
| **Konfigurasi Ablasi A3–A7** | `configs/ablations/a3..a7.yaml` | 1 variabel berubah per run |
| **Prompt Registry (v1.0)** | `prompts/registry.json` & `prompts/*.txt` | 6 prompt terversi (anti-leakage, few-shot dari `train.jsonl`) |
| **Pydantic Contracts** | `src/rag/schemas.py` | Kontrak JSON `RAGResponse`, `Citation`, `ToolCallTrace`, `VerifierResult` |
| **Unified LLM Client** | `src/rag/llm_client.py` | Multi-backend: `ollama`, `huggingface` (+PEFT LoRA), `openai_compatible`, `mock` |
| **Query Planner (B4/A6)** | `src/rag/query_planner.py` | Klasifikasi query, ekspansi bahasa awam→hukum, & filter adaptif |
| **Verifier & Repair (A3)** | `src/rag/verifier.py` | *Evidence sufficiency*, cek sitasi/status, & *bounded repair* (maks 1 langkah) |
| **Tools & Guardrails (B6/A5)** | `src/rag/tools.py` | Cek status Perda, kalkulator PKB/BBNKB/Opsen, cek temporal, & guardrail PII/injection |
| **Pipelines B0–B6** | `src/rag/pipelines.py` | Orkestrasi B0–B6 + *context budget* A7 (2k vs 6k) + tracing |
| **SFT & LoRA Training (B5/A4)** | `src/training/prepare_sft_data.py`, `src/training/train_lora.py` | Builder SFT anti-leakage (`sft_train_only.jsonl`) + trainer LoRA/QLoRA |
| **Metrik & Harness** | `src/evaluation/{generation_metrics,agent_metrics,harness}.py` | Groundedness, Citation Precision, Abstain/False-Refusal, Tool Correctness |
| **Runners** | `experiments/run_b0_to_b6.py`, `experiments/run_ablations.py` | Eksekusi B0–B6 dan seluruh ablasi A1–A7 |
| **Unit Tests** | `tests/{test_chunkers,test_no_leakage,test_schema_contract,test_tool_guardrails}.py` | 23 pengujian otomatis (`pytest`) |
