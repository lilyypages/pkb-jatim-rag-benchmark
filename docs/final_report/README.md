# Indeks Laporan Penelitian — RAG PKB Jawa Timur

Folder ini menyimpan seluruh dokumentasi dan laporan per tahap dalam format **Markdown (`.md`)** beserta keputusan riset yang diambil di setiap tahap.

## Ringkasan Progres & Keputusan Terpilih per Tahap

| Tahap | Dokumen Laporan | Status | Keputusan / Output Utama yang Diambil |
| :---: | :--- | :---: | :--- |
| **1** | [tahap_1_corpus_collection.md](tahap_1_corpus_collection.md) | ✅ Selesai | Korpus resmi terkunci **308 dokumen unik** (152 PDF + 156 HTML, 312,13 MB) dari 4 portal terbuka (`bapenda.jatimprov.go.id`, `peraturan.go.id`, `jdih.kemenkeu.go.id`, `jdih.dprd.jatimprov.go.id`), terverifikasi SHA-256 (`0 error`), lengkap dengan label status keberlakuan (`berlaku`, `diubah`, `dicabut`, `berlaku_periodik`). |
| **2** | [tahap_2_document_processing_a1.md](tahap_2_document_processing_a1.md) | ✅ Selesai | Ekstraksi **308/308 dokumen** (`951 BAB`, `8.465 Pasal`, `7.509 Ayat`) dan pembangunan 3 dataset chunking A1 (`fixed`, `heading_aware`, `hierarchical`). Pemenang A1 ditetapkan setelah uji resmi `dev.jsonl`: **`heading_aware`** (kualitas tertinggi + konteks 38% lebih hemat dari `fixed`). |
| **3** | [tahap_3_embedding_and_vectordb.md](tahap_3_embedding_and_vectordb.md) | ✅ Selesai | Stack retrieval terkunci ([ADR 001](../adr/001-embedding-and-vectordb.md)): `intfloat/multilingual-e5-small` (384-dim) + **FAISS (`IndexFlatIP`)** + **BM25** + **Weighted RRF** + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (29.847 vektor terindeks). Pemenang kualitas A2 pada `dev.jsonl`: **`hybrid_rerank`** (dengan `hybrid` sebagai fallback cepat 92 ms). |
| **4** | [tahap_4_rag_experiments.md](tahap_4_rag_experiments.md) · [Panduan Hybrid](tahap_4_panduan_eksekusi_colab_ollama.md) | ✅ Selesai | Seluruh eksperimen **B0–B6**, **A1–A7**, & QLoRA (`train_loss=0,3809`, `eval_loss=0,3856`) selesai pada `dev.jsonl` (50 query, base model tunggal `Qwen2.5-1.5B-Instruct`). Pemenang utama terkunci: **B6 Guarded Agentic RAG** (`DocR@5=0,7111`, `Groundedness=0,6500`, `CitPrec=0,4444`, `F1=0,2631`, `AbstainAcc=0,98`, `ToolCorr=0,90`, `UnsafeCall=0,00`) + pembanding **B4 Adaptive RAG** (`SchemaValid=0,80`). |
| **5** | [tahap_5_benchmark_preparation.md](tahap_5_benchmark_preparation.md) | ✅ Selesai | Benchmark resmi terkunci SHA-256: **200 query unik** (`120 formal` + `80 casual_non_detail`), **282 `qrels`**, split stratified `train=70 / dev=50 / test_locked=80`, `0 duplikat`, lulus uji anti-leakage. |
| **6** | *(Tahap berikutnya)* | ⏳ Berikutnya | Evaluasi akhir 1× pada `test_locked.jsonl` (80 query), uji *repeatability*, Blind Human Review, Red-Team Suite (20+ kasus), kurva Pareto, Error Taxonomy, & penguncian ADR 003. |
| **7** | *(Akan dibuat setelah pemilihan final ADR 003)* | ⏳ Menunggu Tahap 6 | Implementasi konfigurasi final terpilih menjadi aplikasi FastAPI + UI interaktif lokal via Ollama. |
