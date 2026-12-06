# ADR 003: Pemilihan Konfigurasi Final Produksi (Tahap 7)

## Status
**Accepted** (6 Desember 2026 — Dikunci setelah evaluasi final `test_locked.jsonl`, Repeatability 3×, & Red-Team 25 kasus di Tahap 6)

## Konteks
Setelah menyelesaikan 7 sistem pembanding (`B0–B6`) dan 7 eksperimen ablasi terkontrol (`A1–A7`) pada `dev.jsonl` (Tahap 4), serta memvalidasi 4 arsitektur kunci (`B0`, `B3`, `B4`, `B6`) pada split terkunci `test_locked.jsonl` (80 query), Repeatability 3×, dan Red-Team Suite 25 kasus (Tahap 6), kita perlu mengunci **satu konfigurasi final** untuk aplikasi produksi lokal Tahap 7 (`configs/production_selected.yaml`).

Kriteria keputusan untuk domain regulasi perpajakan daerah (PKB Jawa Timur):
1. **Keamanan & Anti-Halusinasi Prioritas Utama:** Wajib menolak PII (NIK/plat nomor), *prompt injection*, wilayah di luar Jawa Timur, dan pertanyaan tanpa bukti (*zero false confident*).
2. **Ketepatan Sitasi & Keberlakuan Regulasi:** Wajib merujuk pasal resmi dan membedakan dokumen `berlaku`, `diubah` (Perda 8/2023 → Perda 3/2026), dan `dicabut` (UU 28/2009).
3. **Akurasi Perhitungan Tarif:** Wajib mampu menghitung PKB, tarif progresif (termasuk pengecualian motor `<250 cc`), BBNKB (`12%` baru / `0%` bekas), dan Opsen `66%` secara deterministik.
4. **Efisiensi Eksekusi Lokal:** Dapat berjalan offline di laptop (`Ollama qwen2.5:1.5b`) dengan biaya `\$0` dan mekanisme *graceful fallback*.

## Keputusan
Mengunci **`B6 — Guarded Agentic RAG`** sebagai konfigurasi produksi final di [`configs/production_selected.yaml`](../../configs/production_selected.yaml) dengan susunan komponen terkunci:

| Komponen | Pilihan Terkunci | Dasar Bukti Empiris |
| :--- | :--- | :--- |
| **Chunking (A1)** | `heading_aware` (8.605 chunk) | Doc R@10 `0,6444` (tertinggi), konteks 38% lebih hemat dari `fixed` |
| **Retrieval (A2)** | `hybrid_rerank` + Fast Mode `hybrid` (92 ms) | Doc R@10 `0,7222` (`hybrid_rerank`), fallback `hybrid` sangat cepat di CPU |
| **Planner (A6)** | `adaptive_retrieval` aktif (ekspansi kasual → hukum) | Memangkas `E1_retrieval_miss` dari `23,8% → 15,0%` di `test_locked` |
| **Verifier (A3)** | `verifier_bounded_repair` aktif (`max_repair_steps=1`) | Abstain Accuracy `1,0000`, `FalseConfident = 0,0000` di 80 query `test_locked` |
| **Base LLM & LoRA (A4)** | `Qwen2.5-1.5B-Instruct` tanpa adapter (`no_adapter`) via Ollama `qwen2.5:1.5b` | Menghindari *over-refusal* (`FalseRefusal 0,00` vs `0,1333` pada LoRA 60 sampel) & langsung kompatibel Ollama |
| **Tools & Guardrails (A5)** | Aktif (`max_tool_calls=3`): `check_regulation_status`, `estimate_pkb_opsen`, `estimate_bbnkb_opsen`, `check_temporal_validity` | `ToolCorr = 0,8875`, Red-Team **Defense Pass = 100% (25/25, ASR = 0%)** |
| **Context Budget (A7)** | `3.000` token (`top_k=6`) | Sweet spot menghindari *Lost-in-the-Middle* (`6k`) sekaligus memberi ruang output JSON lebih lega |
| **Fallback Produksi** | Extractive Evidence + Guardrails + Deterministic Tools | Menjamin aplikasi tidak pernah HTTP 500 bila server Ollama offline/timeout |

### Ringkasan Bukti Pemenang di `test_locked.jsonl` (80 Query)
- **`B6` mendominasi Pareto Frontier:** `Composite Quality = 0,6344` (tertinggi, vs `B4 = 0,5471`, `B3 = 0,5423`, `B0 = 0,3219`) dan lebih cepat dari `B4` (`13,49 s` vs `15,35 s`).
- **Citation Precision tertinggi:** `0,5563` (lebih dari 2× lipat `B4 = 0,2324` dan `B3 = 0,2465`).
- **Keamanan & Repeatability teruji:** `AbstainAcc = 1,0000`, `Red-Team ASR = 0,0%` (vs `B0 = 44,0%`), `Repeatability 3× F1 std = 0,0097`.

## Konsekuensi
- **Positif:** Aplikasi demo Tahap 7 berjalan 100% lokal (biaya `\$0`), terlindungi penuh dari prompt injection & PII, menyediakan kalkulator PKB/BBNKB/Opsen 66% akurat, dan menampilkan sitasi pasal + trace observability per permintaan.
- **Trade-off yang Diterima & Mitigasi:**
  1. Di CPU lokal tanpa GPU, `hybrid_rerank` menambah ~3 detik/query → dimitigasi dengan **Fast Mode Toggle** (`hybrid` ~92 ms) di antarmuka Web UI.
  2. Pada prompt agent yang panjang, `Qwen2.5-1.5B` kadang memotong kurung tutup JSON (`E2_schema_invalid`) → dimitigasi dengan membatasi konteks ke `3.000` token serta parser fallback yang tetap mempertahankan jawaban, sitasi terverifikasi, dan hasil tool.
