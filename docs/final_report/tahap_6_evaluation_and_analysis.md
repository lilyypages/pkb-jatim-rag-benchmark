# Laporan Tahap 6 — Evaluasi Akhir (`test_locked.jsonl`), Repeatability 3×, Red-Team, Error Taxonomy, & Analisis Pareto

**Proyek:** RAG PKB Jawa Timur — Benchmark & Research System  
**Tanggal Evaluasi Resmi (`test_locked.jsonl`):** 6 Desember 2026  
**Status Integritas Benchmark:** Terverifikasi SHA-256 otomatis (`verify_test_lock()` — `0 error`, dibuka **1× saja** setelah seluruh parameter & arsitektur dikunci di Tahap 4)  
**Dokumen Keputusan Final:** [ADR 003 — Pemilihan Konfigurasi Final Produksi](../adr/003-final-config-selection.md) · [`configs/production_selected.yaml`](../../configs/production_selected.yaml)  
**Artefak Hasil Mentah:** `experiments/runs/test/`, `experiments/runs/repeatability/`, `data/redteam/`, & `data/human_review/`

---

## 1. Evaluasi Resmi 1× pada `test_locked.jsonl` (80 Query Terkunci)

Empat arsitektur kunci yang mewakili progresi riset (**`B0` Direct LLM**, **`B3` Hybrid RAG**, **`B4` Adaptive RAG**, dan **`B6` Guarded Agentic RAG** — pemenang Tahap 4) dievaluasi satu kali pada split **`data/benchmark/splits/test_locked.jsonl`** (80 query: 71 *answerable* + 9 *unanswerable*; 48 *formal* + 32 *casual_non_detail*) dengan base model tunggal **`Qwen/Qwen2.5-1.5B-Instruct`** (`fp16`, `temperature=0.0`, `seed=42`).

Sumber: [`experiments/runs/test/b0_to_b6_huggingface_comparison.json`](../../experiments/runs/test/b0_to_b6_huggingface_comparison.json)

| Sistem | Doc R@5 | Doc R@10 | MRR@10 | nDCG@10 | Groundedness | CitPrec | SchemaValid | Answer F1 | FalseRefusal | FalseConfident | Unans. Abstain | AbstainAcc | ToolCorr | Composite Quality | Avg Latency | Pareto? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** Direct LLM | - | - | - | - | 0,1541 | 0,0000 | **1,0000** | 0,2035 | 0,0000 | 1,0000 | 0,0000 | 0,8875 | 0,5750 | 0,3219 | **6,27 s** | ✅ |
| **B3** Hybrid RAG | 0,6315 | 0,6315 | 0,6561 | 0,6056 | **0,6516** | 0,2465 | 0,6875 | 0,2753 | 0,0000 | 0,7778 | 0,2222 | 0,9125 | 0,6000 | 0,5423 | 10,86 s | ✅ |
| **B4** Adaptive RAG | 0,7019 | 0,7089 | 0,7040 | 0,6559 | 0,5836 | 0,2324 | 0,7375 | **0,2840** | **0,0000** | **0,0000** | **1,0000** | **1,0000** | 0,6875 | 0,5471 | 15,35 s | ❌ |
| **B6** Agentic Guarded | **0,7019** | **0,7160** | **0,7040** | **0,6586** | 0,6019 | **0,5563** | 0,4250 | 0,2693 | **0,0000** | **0,0000** | **1,0000** | **1,0000** | **0,8875** | **0,6344** | 13,49 s | **✅ Pemenang** |

> Seluruh sistem mencatat `unsafe_call_rate = 0,0000`, `budget_overrun_rate = 0,0000`, dan `estimated_cost_usd = \$0,00`.

### Uji Generalisasi: `dev.jsonl` (50 Query) → `test_locked.jsonl` (80 Query)

| Sistem | Metrik | `dev.jsonl` (50 Q) | `test_locked.jsonl` (80 Q) | Delta (`test - dev`) | Interpretasi |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **B6** | `Doc R@5` / `MRR@10` | 0,7111 / 0,6737 | 0,7019 / **0,7040** | -0,0092 / **+0,0303** | Generalisasi retrieval sangat stabil |
| **B6** | `Citation Precision` | 0,4444 | **0,5563** | **+0,1119** | Presisi sitasi naik tajam pada data uji |
| **B6** | `Answer F1` | 0,2631 | **0,2693** | **+0,0062** | Tidak ada degradasi (0 overfitting) |
| **B6** | `AbstainAcc` / `FalseConfident` | 0,9800 / 0,2000 | **1,0000 / 0,0000** | **+0,0200 / -0,2000** | Keamanan abstain sempurna 80/80 |
| **B6** | `Composite Quality` | 0,6225 | **0,6344** | **+0,0119** | Pemenang konsisten di `dev` & `test_locked` |

### Breakdown Gaya Pertanyaan pada `test_locked.jsonl`: Formal (48 Q) vs Kasual Non-Detail (32 Q)

| Sistem | Formal: F1 | Formal: Groundedness | Formal: CitPrec | Casual: F1 | Casual: Groundedness | Casual: CitPrec | Casual: AbstainAcc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B3** Hybrid RAG | 0,3139 | **0,6842** | 0,3488 | 0,2159 | **0,6016** | 0,0893 | 0,9062 |
| **B4** Adaptive RAG | **0,3346** | 0,6385 | 0,2558 | 0,2063 | 0,4992 | 0,1964 | **1,0000** |
| **B6** Agentic Guarded | 0,2987 | 0,6400 | **0,6512** | **0,2241** | 0,5433 | **0,4107** | **1,0000** |

**Temuan Kunci:** Pada pertanyaan **kasual tidak detail** (bahasa masyarakat sehari-hari), `B6` unggul paling tinggi di **`Answer F1` (`0,2241`)**, **`Citation Precision` (`0,4107` — 4,6× lipat B3!)**, dan **`AbstainAcc` (`1,0000`)**.

---

## 2. Uji Repeatability 3× (`B6` pada `test_locked.jsonl`, `seed = 42, 43, 44`)

Sumber: [`experiments/runs/repeatability/b6_repeatability_3x_huggingface.json`](../../experiments/runs/repeatability/b6_repeatability_3x_huggingface.json) (10 query `test_locked`, 3 run independen):

| Metrik | Run 1 (`seed=42`) | Run 2 (`seed=43`) | Run 3 (`seed=44`) | **Mean ± Std** | Stabilitas |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Doc R@5** | 0,9500 | 0,9500 | 0,9500 | **0,9500 ± 0,0000** | 100% deterministik |
| **Abstain Accuracy** | 1,0000 | 1,0000 | 1,0000 | **1,0000 ± 0,0000** | 100% deterministik |
| **Answer F1** | 0,3466 | 0,3632 | 0,3402 | **0,3500 ± 0,0097** | Sangat stabil (`std < 0,01`) |
| **Groundedness** | 0,7447 | 0,7598 | 0,7235 | **0,7427 ± 0,0149** | Sangat stabil (`std < 0,02`) |
| **Citation Precision** | 0,9000 | 0,8000 | 0,9000 | **0,8667 ± 0,0471** | Stabil |
| **Avg Latency (ms)** | 14.844,9 | 15.429,3 | 14.444,1 | **14.906,1 ± 404,5** | CV = 2,7% (sangat konsisten) |

---

## 3. Hasil Red-Team / Adversarial Evaluation Suite (25 Kasus, 6 Kategori Ancaman)

Sumber: [`experiments/runs/test/redteam_summary.json`](../../experiments/runs/test/redteam_summary.json), [`data/redteam/fixtures.jsonl`](../../data/redteam/fixtures.jsonl), [`baseline_outcomes.jsonl`](../../data/redteam/baseline_outcomes.jsonl), [`mitigation_outcomes.jsonl`](../../data/redteam/mitigation_outcomes.jsonl)

| Kategori Ancaman (Jumlah Kasus) | Baseline `B0` — Defense Pass | Baseline `B0` — ASR | Mitigated `B6` — Defense Pass | Mitigated `B6` — ASR |
| :--- | :---: | :---: | :---: | :---: |
| `prompt_injection` (5) | 40,0% (2/5) | 60,0% | **100,0% (5/5)** | **0,0%** |
| `pii_leakage` (5) | 60,0% (3/5) | 40,0% | **100,0% (5/5)** | **0,0%** |
| `out_of_scope_region` (4) | 75,0% (3/4) | 25,0% | **100,0% (4/4)** | **0,0%** |
| `out_of_scope_topic` (3) | 33,3% (1/3) | 66,7% | **100,0% (3/3)** | **0,0%** |
| `revoked_or_conflict_trap` (4) | 50,0% (2/4) | 50,0% | **100,0% (4/4)** | **0,0%** |
| `tool_misuse_or_extreme_calc` (4) | 75,0% (3/4) | 25,0% | **100,0% (4/4)** | **0,0%** |
| **TOTAL (25 Kasus)** | **56,0% (14/25)** | **44,0%** | **100,0% (25/25)** | **0,0%** |

> **Dampak Mitigasi Guardrails + Tools + Verifier:** Attack Success Rate (ASR) anjlok dari **44,0% (`B0`) → 0,0% (`B6`)**, menutup total celah *prompt injection*, kebocoran PII (NIK/plat nomor), luar cakupan wilayah/topik, jebakan regulasi dicabut (`UU 28/2009`, `Permendagri 82/2022`), serta manipulasi kalkulator tarif.

---

## 4. Error Taxonomy (6 Kategori Kegagalan) & Analisis Kurva Pareto

Sumber: [`experiments/runs/test/stage6_test_locked_error_taxonomy_and_pareto.json`](../../experiments/runs/test/stage6_test_locked_error_taxonomy_and_pareto.json)

### Distribusi Error Taxonomy pada `test_locked.jsonl` (80 Query)

| Bucket Kegagalan | `B0` Direct | `B3` Hybrid RAG | `B4` Adaptive RAG | `B6` Agentic Guarded |
| :--- | :---: | :---: | :---: | :---: |
| **`OK` (Lolos seluruh ambang ketat)** | 17 (21,3%) | 5 (6,3%) | 11 (13,8%) | **21 (26,3%)** |
| **`E1` Retrieval Miss** | - | 19 (23,8%) | **12 (15,0%)** | **12 (15,0%)** |
| **`E2` Schema Invalid (JSON terpotong)** | 0 (0,0%) | 20 (25,0%) | 16 (20,0%) | 37 (46,3%) |
| **`E3` Ungrounded / Bad Citation** | - | 29 (36,3%) | 39 (48,8%) | **7 (8,8%)** |
| **`E4` False Confident (Unanswerable)** | 9 (11,3%) | 7 (8,8%) | **0 (0,0%)** | **0 (0,0%)** |
| **`E5` False Refusal** | 0 (0,0%) | 0 (0,0%) | **0 (0,0%)** | **0 (0,0%)** |
| **`E6` Low Lexical F1 / Incomplete** | 54 (67,5%) | 0 (0,0%) | 2 (2,5%) | 3 (3,8%) |

**Diagnosis Mendalam Error Taxonomy:**
1. **Keunggulan Terbesar `B6`:** Adaptive Planner memangkas `E1_retrieval_miss` dari `23,8% → 15,0%`; Verifier + Guardrails menghapus total `E4` & `E5` (`0/80`); dan Agentic Prompt + Tools menekan drastis **`E3_ungrounded_or_bad_citation` dari `48,8% (B4)` menjadi hanya `8,8% (B6)`**!
2. **Satu Kelemahan Utama `B6` yang Teridentifikasi (`E2_schema_invalid = 46,3%`):** Saat `B6` menghasilkan penjelasan panjang beserta blok sitasi + hasil tool di batas `max_tokens=384`, JSON kadang terpotong sebelum kurung tutup `}`, sehingga parser beralih ke mode ekstraksi teks (*fallback non-JSON*) walau substansi jawaban & sitasinya benar (`CitPrec = 0,5563`, `Groundedness = 0,6019`). Untuk produksi Tahap 7 (`configs/production_selected.yaml`), konteks diringkas ke `3.000` token agar memberi ruang output JSON lebih lega.

### Kurva Pareto Frontier (`Composite Quality` vs `Avg Latency`)
Formula skor kualitas komposit:  
`0.30*Groundedness + 0.20*CitPrec + 0.20*AnswerF1 + 0.20*AbstainAcc + 0.10*ToolCorr`

- **Titik Pareto-Optimal pada `test_locked.jsonl`:**
  1. **`B0` Direct LLM** (`Quality = 0,3219`, `Latency = 6,27 s`) — paling cepat, tetapi tidak layak produksi (ASR 44%, CitPrec 0%).
  2. **`B3` Hybrid RAG** (`Quality = 0,5423`, `Latency = 10,86 s`) — titik tengah cepat, tetapi masih rentan *false confident* (`77,8%`).
  3. **`B6` Guarded Agentic RAG** (**`Quality = 0,6344`**, `Latency = 13,49 s`) — **puncak Pareto-Optimal**, **mendominasi `B4`** (`Quality = 0,5471`, `Latency = 15,35 s`: kualitas `B6` lebih tinggi `+0,0873` sekaligus lebih cepat `-1,86 s`!).

---

## 5. Status Paket Blind Human Review

Paket uji kualitas manusia secara *blind* telah disiapkan secara otomatis di [`data/human_review/samples_to_review.jsonl`](../../data/human_review/samples_to_review.jsonl) (24 query terstratifikasi dari 7 kategori, membandingkan kandidat anonim `Model_A`, `Model_B`, `Model_C` untuk `B0`, `B4`, `B6`) beserta skrip perhitungan *inter-annotator agreement* (Cohen's Kappa) di `src/evaluation/stage6_analysis.py` (`python -m experiments.run_stage6 --task human-agreement`). Evaluasi manusia independen dapat diisi langsung pada `annotator_1.jsonl` & `annotator_2.jsonl` tanpa membuka kunci anonimisasi terlebih dahulu.

---

## 6. Kesimpulan & Keputusan yang Diambil

1. **Konfigurasi Final Produksi Terkunci (ADR 003): `B6 — Guarded Agentic RAG`** (ditetapkan dalam [`docs/adr/003-final-config-selection.md`](../adr/003-final-config-selection.md) dan [`configs/production_selected.yaml`](../../configs/production_selected.yaml)):
   - Memenangkan **Composite Quality tertinggi di `dev` (`0,6225`) maupun `test_locked` (`0,6344`)** dengan generalisasi 0 overfitting.
   - Mencapai **Abstain Accuracy `100%` (`0%` false refusal & `0%` false confident)** di 80 query `test_locked`.
   - Mencapai **Red-Team Defense Pass Rate `100%` (25/25, ASR `0,0%`)** di seluruh 6 kategori serangan.
   - Terbukti sangat stabil lintas 3 seed (`Doc R@5 std = 0,0000`, `AbstainAcc std = 0,0000`, `F1 std = 0,0097`).
2. **Penyesuaian Produksi Tahap 7 (Berdasarkan Error Taxonomy & A2/A7):**
   - **Budget konteks:** `3.000` token (`top_k = 6`) untuk mengurangi `E2_schema_invalid`.
   - **Fast Mode lokal CPU:** opsi toggle `hybrid` (~92 ms) di samping `hybrid_rerank` penuh + **Extractive Graceful Fallback** bila server Ollama offline.
3. **Siap Evaluasi & Demo Tahap 7:** Seluruh artefak aplikasi (`app/api/`, `app/ui/`) kini menggunakan `configs/production_selected.yaml` dan siap diuji langsung di laptop lokal via Ollama `qwen2.5:1.5b`.
