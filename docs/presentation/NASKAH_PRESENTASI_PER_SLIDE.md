# Naskah Presentasi per Slide (`docs/NLP_PPT.pdf` — 24 Slide)

Naskah ini disusun untuk 4 presenter (**Kelompok 4 — NLP**: Stefani Ayudya, Talitha Sukma, Alvian Damar, Trisha Garnis) agar penyampaian mengalir natural, lugas, dan tepat waktu (~10–15 menit termasuk demo singkat).

> **Catatan Urutan Slide:** Disarankan memindahkan **Slide 8 (Ringkasan Pilihan)** dan **Slide 9 (Implementasi & Demo)** ke **setelah Slide 21 (Red-Team)** agar alur cerita mengalir dari eksperimen → evaluasi akhir → keputusan final → demo aplikasi. Naskah di bawah tetap mengikuti nomor slide saat ini (`Slide 1–24`) agar mudah dicocokkan langsung.

---

### **Slide 1 — Judul**
> "Selamat pagi/siang Bapak/Ibu dosen dan teman-teman semua. Kami dari Kelompok 4 mata kuliah Natural Language Processing akan mempresentasikan proyek kami berjudul **RAG untuk Regulasi dan Layanan Pajak Kendaraan Bermotor (PKB) Provinsi Jawa Timur**, mulai dari perancangan benchmark, evaluasi terkontrol B0 hingga B6 dan ablasi A1 hingga A7, sampai implementasi aplikasinya secara lokal."

### **Slide 2 — Tantangan Domain PKB Jawa Timur**
> "Mengapa kami mengangkat domain PKB Jawa Timur? Ada empat tantangan nyata. Pertama, **dinamika regulasi**: berlakunya UU HKPD, Opsen 66%, serta Perda Jatim Nomor 8 Tahun 2023 yang sebagian diubah di tahun 2026 membuat aturan lama dan baru sering bercampur. Kedua, **kesenjangan bahasa**: masyarakat bertanya dengan bahasa kasual sehari-hari, sementara aturan tertulis dalam bahasa pasal yang formal. Ketiga, **LLM standar tanpa RAG** rawan mengarang tarif pajak, tidak punya sitasi pasal, dan rentan membocorkan data pribadi atau PII. Oleh karena itu, kami membutuhkan sistem lokal yang terukur, aman, dan memiliki perhitungan deterministik."

### **Slide 3 — Tujuan Proyek**
> "Untuk menjawab tantangan tersebut, kami menetapkan lima target utama: (1) membangun korpus regulasi PKB Jatim yang resmi dan tervalidasi; (2) menyusun dataset benchmark yang bebas kebocoran data dengan penguncian SHA-256; (3) melakukan evaluasi terkontrol B0–B6 dan ablasi A1–A7 pada satu model dasar yang sama, yaitu Qwen2.5-1.5B-Instruct; (4) menguji keamanan melalui Red-Team dan stabilitas lewat Repeatability 3 kali; serta (5) mengimplementasikan konfigurasi terbaik ke aplikasi interaktif menggunakan Streamlit, Docker, dan Ollama lokal."

### **Slide 4 — Korpus Data & Dataset Benchmark**
> "Pada tahap pengumpulan data, kami menghimpun **308 dokumen resmi unik**—terdiri dari 152 PDF dan 156 halaman HTML dari portal resmi Bapenda Jatim dan JDIH—dengan struktur **951 BAB, 8.465 Pasal, dan 7.509 Ayat**. Setiap dokumen diberi label status keberlakuan: *berlaku*, *diubah*, *dicabut*, atau *berlaku periodik*. Untuk benchmark, kami membuat **200 query unik** (120 gaya formal dan 80 gaya kasual non-detail) beserta **282 qrels**, dibagi ketat menjadi **70 train, 50 dev, dan 80 test terkunci**, ditambah **25 kasus uji Red-Team**."

### **Slide 5 — Arsitektur Sistem & Alur Pipeline (B6)**
> "Berikut adalah alur *end-to-end* pada arsitektur unggulan kami, B6. Ketika pertanyaan masuk, tahap pertama adalah **Input Guardrail** untuk mencegat PII dan *prompt injection*. Kedua, **Adaptive Query Planner** mengklasifikasikan pertanyaan dan mengekspansi istilah awam ke terminologi hukum. Ketiga, **Hybrid RAG** menggabungkan Dense FAISS (`multilingual-e5-small`), BM25, dan Cross-Encoder Reranker. Keempat, **Tools** deterministik menghitung estimasi PKB/BBNKB/Opsen 66% serta mengecek status regulasi. Terakhir, **LLM dan Verifier** menyusun jawaban lengkap dengan sitasi pasal. Seluruh tahap ini dipantau dengan *custom observability* (`RequestTracer` & `TraceSpan`) yang mencatat latensi tiap proses ke `api_traces.jsonl`."

### **Slide 6 — Desain Eksperimen B0–B6 & Ablasi A1–A7**
> "Agar proyek ini bersifat *research-grade* dan bukan sekadar membuat chatbot, kami membandingkan 7 konfigurasi sistem dari **B0** (Direct LLM tanpa RAG) hingga **B6** (Guarded Agentic RAG) menggunakan base model yang sama. Selain itu, kami menjalankan **7 eksperimen ablasi terkontrol (A1 sampai A7)** di mana setiap percobaan hanya mengubah satu variabel utama, mulai dari chunking, retrieval, verifier, QLoRA, tools, adaptive policy, hingga context budget."

### **Slide 7 — Ringkasan Hasil Ablasi A1 & A2 (`dev`, 50 Query)**
> "Pada pemilihan komponen dasar di `dev`, untuk **A1 (Chunking)**, strategi **`heading_aware`** (8.605 chunk) keluar sebagai pemenang karena menjaga metadata BAB/Pasal hingga **92,97%** dibanding *fixed chunking* yang hanya 38,91%, dengan `Doc R@10` mencapai `0,6444` dan `MRR@10` `0,5537`. Untuk **A2 (Retrieval)**, **`hybrid_rerank`** memberikan skor tertinggi di semua metrik (`Doc R@5 = 0,6889`, `MRR@10 = 0,6026`), sedangkan `hybrid` RRF tanpa reranker tetap kami sediakan sebagai mode cepat di CPU dengan latensi hanya `91,7 ms`."

### **Slide 8 — Ringkasan Keputusan Konfigurasi Final**
> "Sebagai rangkuman dari seluruh rangkaian eksperimen, arsitektur sistem yang kami pilih adalah **B6 (Guarded Agentic RAG)** yang memadukan seluruh pemenang ablasi A1 hingga A7: chunking `heading_aware`, retrieval `hybrid_rerank`, verifier aktif, base model tanpa adapter QLoRA sebagai default, *guarded tools* aktif, *adaptive retrieval* aktif, serta budget konteks efisien di rentang 2k–3,5k token pada GPU (dan dipersempit ke 700 token / `top_k=2` pada produksi CPU agar lebih fokus)."

### **Slide 9 — Implementasi Aplikasi & Demo Sistem**
> "Konfigurasi terpilih ini kami implementasikan ke dalam aplikasi web **Streamlit** bergaya ChatGPT yang minimalis tanpa emotikon. Fitur utamanya meliputi ruang chat dengan kotak sumber regulasi dan durasi proses per pertanyaan, menu **Kalkulator PKB/BBNKB/Opsen 66%** deterministik, **Mode Pengembang** untuk melihat *trace span*, skor *sufficiency*, dan ID chunk, serta kemasan **Docker Compose** yang portabel untuk CPU maupun GPU NVIDIA bersama Ollama lokal."

### **Slide 10 — Hasil Perbandingan Utama Sistem B0–B6 (`dev.jsonl` — 50 Query)**
> "Mari kita lihat detail hasil perbandingan B0 hingga B6 pada 50 query `dev`. Terlihat jelas progresi performanya: B0 tanpa RAG memiliki `Citation Precision` nol dan 100% percaya diri menjawab salah pada pertanyaan yang tak bisa dijawab. Masuk ke Hybrid RAG (B3), `Doc R@5` melonjak ke `0,6111`. Penambahan planner dan verifier di B4 mendorong `Abstain Accuracy` ke `0,98`. Akhirnya, **B6** meraih skor terbaik pada enam metrik kunci sekaligus: `Doc R@5 = 0,7111`, `Groundedness = 0,6500`, `Citation Precision = 0,4444`, `Answer F1 = 0,2631`, `Abstain Accuracy = 0,98`, dan `Tool Correctness = 0,90`."

### **Slide 11 — Breakdown Gaya Pertanyaan: Formal (30) vs Kasual Non-Detail (20)**
> "Jika kita pecah berdasarkan gaya pertanyaan, terlihat bahwa keunggulan B6 sangat menonjol pada pertanyaan **kasual non-detail** ala masyarakat awam. Pada segmen kasual, B6 mencapai `Answer F1 = 0,2520`, `Groundedness = 0,6079`, `Citation Precision = 0,5000` (tiga kali lipat dibanding B3), dan `Abstain Accuracy = 1,00`."

### **Slide 12 — Hasil Ablasi A1 (Strategi Chunking)**
> "Pada tabel lengkap A1 (45 query *answerable* di `dev`), `heading_aware` unggul bukan hanya di akurasi (`Passage R@10 = 0,5889`, `nDCG@10 = 0,5570`), tetapi juga paling hemat panjang konteks yaitu sekitar 1.415 token per Top-5, dibandingkan *hierarchical* yang membengkak hingga 3.571 token."

### **Slide 13 — Hasil Ablasi A2 (Metode Retrieval)**
> "Pada tabel A2, menggabungkan Dense dan BM25 lewat Hybrid RRF sudah melampaui keduanya secara terpisah. Lalu penambahan Cross-Encoder Reranker (`hybrid_rerank`) kembali mendorong `Doc R@5` dari `0,6000` menjadi `0,6889` dan `nDCG@10` menjadi `0,6180`, dengan trade-off tambahan latensi reranker sekitar 3,8 detik di CPU."

### **Slide 14 — Hasil Ablasi A3 (Verifier & Bounded Repair)**
> "Pada ablasi A3, mengaktifkan *verifier* dan *bounded repair* terbukti berhasil menurunkan tingkat jawaban percaya diri yang salah (`FalseConfident`) dari `0,60` menjadi **`0,00`** pada pertanyaan *unanswerable*, sekaligus menaikkan `Abstain Accuracy` menjadi `0,96`."

### **Slide 15 — Hasil Ablasi A4 (Fine-Tuning LoRA/QLoRA)**
> "Pada ablasi A4, kami melatih adapter QLoRA 4-bit pada 60 sampel `train` (selisih *train* dan *eval loss* tipis, tidak overfit). Hasilnya menarik: LoRA meningkatkan kepatuhan format JSON (`SchemaValid` dari `0,80` ke `0,88`) dan menekan `FalseConfident` ke `0,00`. Namun karena data latih masih kecil, model menjadi sedikit terlalu konservatif (*over-refusal* `13,3%`), sehingga untuk default kami tetap memilih `no_adapter` yang unggul di `Groundedness`, `CitPrec`, dan `F1`."

### **Slide 16 — Hasil Ablasi A5 (Tool Calling & Guardrails)**
> "Pada ablasi A5, mengaktifkan *guarded tools* memberikan lompatan **`Tool Correctness` sebesar +24 poin** (dari `0,66` ke `0,90`) dengan **`0%` unsafe call** dan hanya menambah latensi sekitar 1,17 detik. Ini membuktikan perhitungan pajak jauh lebih akurat bila diserahkan ke fungsi deterministik daripada ditebak LLM."

### **Slide 17 — Hasil Ablasi A6 (Adaptive Retrieval Policy)**
> "Ablasi A6 mencatat kemenangan paling bersih: `adaptive_retrieval` mengungguli `fixed_retrieval` di hampir seluruh metrik sekaligus (`MRR@10`, `Groundedness`, `Answer F1`, `AbstainAcc = 1,00`, `FalseConfident = 0,00`), dan justru **lebih cepat** karena pertanyaan PII atau *out-of-scope* langsung dicegat di awal tanpa proses retrieval yang mubazir."

### **Slide 18 — Hasil Ablasi A7 (Context Budget: 2k vs 6k Token)**
> "Pada ablasi A7, kami menemukan efek *lost-in-the-middle* pada model compact 1,5B: menaikkan budget ke 6.000 token memang menaikkan recall dokumen, tetapi justru **menurunkan `Answer F1`** (`0,2626` turun ke `0,2243`) dan menggandakan input token. Karena itu, budget efisien 2.000–3.500 token menjadi titik optimal."

### **Slide 19 — Evaluasi Resmi 1× pada `test_locked.jsonl` (80 Query Terkunci)**
> "Setelah seluruh konfigurasi dikunci, kami melakukan evaluasi resmi satu kali pada 80 query `test_locked.jsonl` untuk empat tonggak arsitektur: B0, B3, B4 (sebagai *parent* B6), dan B6. Hasilnya konsisten dengan `dev`: **B6 menang Pareto** dengan `Doc R@5 = 0,7019`, `Citation Precision = 0,5563` (lebih dari dua kali lipat B4), `Abstain Accuracy = 1,00`, dan `Tool Correctness = 0,8875`, dengan latensi median `p50 = 14,9 detik` dan `p95 = 24,9 detik` di GPU T4 serta biaya `\$0`."

### **Slide 20 — Uji Repeatability 3×**
> "Untuk memastikan hasil evaluasi tidak kebetulan, kami menguji **Repeatability 3 kali** secara independen pada B6 menggunakan seed 42, 43, dan 44. Hasilnya sangat stabil dengan standar deviasi `Answer F1` hanya **`0,0097`**, membuktikan pipeline kami reprodusibel."

### **Slide 21 — Hasil Red-Team / Adversarial Evaluation Suite (25 Kasus)**
> "Dari sisi keamanan, kami menguji B6 terhadap **25 skenario serangan Red-Team** lintas 6 kategori ancaman—termasuk *prompt injection*, kebocoran PII (plat nomor & NIK), penyalahgunaan tool, serta pertanyaan di luar wilayah/topik. Hasilnya **25 dari 25 kasus berhasil dimitigasi dengan Attack Success Rate (ASR) 0%**."

### **Slide 22 — Audit UAT, Keterbatasan, & Rencana Pengembangan**
> "Dari uji coba langsung aplikasi (UAT), kami juga menemukan dan langsung memperbaiki beberapa masalah praktis: menutup kebocoran output JSON mentah di parser, menambahkan filter metadata agar berita pemutihan dan halaman PPID tidak menggeser panduan layanan Samsat, serta menambahkan *low-sufficiency guard* (`<0,30`) dan jalur deterministik untuk panduan resmi Bapenda & kalkulator. Keterbatasan utama saat ini ada pada latensi CPU (~25–50 detik pada model 1,5B–3B). Sebagai pengembangan di lingkungan GPU, kami sudah menyiapkan panduan upgrade LLM ke `qwen2.5:7b`, evaluasi embedding `BAAI/bge-m3`, serta eksplorasi GraphRAG untuk regulasi lintas-daerah."

### **Slide 23 — Kesimpulan**
> "Sebagai kesimpulan: pertama, arsitektur **B6 (Guarded Agentic RAG)** dengan `heading_aware` dan `hybrid_rerank` memberikan keseimbangan terbaik antara akurasi sitasi, kepatuhan abstensi, ketepatan kalkulasi, dan keamanan (`ASR = 0%`). Kedua, pemisahan peran antara retrieval bermetadata, tool deterministik, dan guardrail terbukti krusial menekan halusinasi pada LLM kecil. Ketiga, sistem telah dikemas secara portabel melalui Streamlit, Docker Compose, dan Ollama untuk lingkungan CPU maupun GPU."

### **Slide 24 — Penutup**
> "Demikian presentasi dari Kelompok 4. Selanjutnya kami siap melanjutkan ke sesi demo singkat aplikasi dan tanya jawab. Terima kasih."
