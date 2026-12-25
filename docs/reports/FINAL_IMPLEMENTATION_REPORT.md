# Final Implementation Report

**Judul Penelitian:** Analisis Sentimen Ulasan Pengguna Aplikasi C-Access Menggunakan Algoritma Naive Bayes dan Support Vector Machine dengan SMOTE  
**Tanggal Penyelesaian:** 2026-12-05  
**Run ID Utama:** `run_20261205_093449_7a2128`  
**Status Akhir:** Selesai — Seluruh Fase (1, 1.1, 2, 3, 4, 5) Terverifikasi

---

## 1. Executive Summary

Aplikasi web penelitian skripsi berbasis **Python 3.13** dan **Streamlit 1.60** telah selesai dibangun secara bertahap dan terverifikasi penuh. Seluruh proses penelitian—mulai dari pemuatan dataset mentah `raw_dataset.csv` (`1.888` ulasan), seleksi periode 2024–2026 & deduplikasi (`1.809` ulasan), preprocessing awal, pelabelan **InSet Lexicon** (`Positif=360`, `Negatif=1.349`, `Netral=100`), preprocessing lanjutan (**NLTK** + **Sastrawi**), eksklusi 5 teks kosong (`1.804` layak pemodelan), *stratified split* `80:20` (`1.443` train / `361` test), **TF-IDF** (*train-only*), **SMOTE** (*train-only*), pelatihan 4 skenario **Naive Bayes** dan **SVM**, hingga evaluasi dan visualisasi—berjalan secara deterministik, bebas *data leakage*, dan dapat diaudit.

Skenario terbaik menurut metrik pembanding utama **Macro F1-score** adalah **`Naive Bayes (Dengan SMOTE)` (`0.4748`)**, meningkat `+12.65` poin persentase dibanding Naive Bayes tanpa SMOTE (`0.3483`), sedangkan **SVM dengan SMOTE** memperoleh Macro F1-score `0.4444` (`+2.37 pp` dibanding SVM tanpa SMOTE `0.4206`).

---

## 2. Research Objectives

1. Mengukur dan menganalisis kinerja **Naive Bayes** dan **Support Vector Machine (SVM)** dalam klasifikasi sentimen tiga kelas (`Positif`, `Negatif`, `Netral`) pada ulasan pengguna aplikasi C-Access (`com.kci.access`) di Google Play Store periode 2024–2026.
2. Menganalisis pengaruh penerapan **SMOTE** pada data latih terhadap kinerja kedua algoritma, khususnya pada kelas minoritas.
3. Membandingkan keempat skenario secara konsisten pada data uji yang sama dengan **Macro F1-score** sebagai metrik utama.

---

## 3. Final Application Architecture

Aplikasi menerapkan **Modular Architecture** dengan pemisahan tanggung jawab (*Separation of Concerns*):
- **Presentation (`app.py`, `src/ui/`):** Entry point `st.navigation` + `st.Page` untuk 8 halaman dengan tema *Modern Academic Analytics Dashboard* (`#0F172A` navy, `#1D4ED8` biru, `#FFFFFF` putih, `#F8FAFC` slate).
- **Configuration & Logging (`src/config/`):** `settings.py` dan `logging_config.py`.
- **Artifact Management (`src/artifacts/manager.py`):** Pemeriksaan status kesiapan, pembacaan laporan JSON/CSV, riwayat run, dan deteksi *stale artifact* berbasis SHA-256.
- **Domain Pipelines (`src/data/`, `src/preprocessing/`, `src/labeling/`, `src/features/`, `src/models/`, `src/evaluation/`, `src/visualization/`):** Seluruh logika bisnis terpisah dari UI dan dapat diuji independen.

---

## 4. Summary of All Development Phases

- **Phase 1 — Foundation & Architecture:** Struktur folder modular, konfigurasi, design system, 8 halaman skeleton dengan *empty state* jujur, dan 6 smoke tests.
- **Phase 1.1 — Methodology Alignment Audit:** Audit keselarasan dengan proposal `.docx` terbaru, koreksi kolom `date`/`score`, identifikasi dan resolusi resmi 2 konflik metodologi oleh peneliti (Sastrawi stemming aktif; `S(d) == 0 -> Netral` tanpa eksklusi).
- **Phase 2 — Dataset Management & Initial Preprocessing:** Salinan *byte-for-byte* `raw_dataset.csv`, validasi skema, seleksi periode 2024–2026 & deduplikasi (`1.888 -> 1.809`), crawler opsional, preprocessing awal + `slang_dict.csv`, dan halaman UI terkait (`18` tests OK).
- **Phase 3 — InSet Lexicon Labeling & Advanced Preprocessing:** InSet Lexicon (`3.607` pos, `6.606` neg, `9.071` gabungan `sum_weights`), pelabelan + negasi (`window=2`), NLTK + 5 stopword domain dengan melindungi negasi, Sastrawi stemming (`v1.0.1`), pelestarian label 100%, serta halaman UI terkait (`28` tests OK).
- **Phase 4 — TF-IDF, SMOTE, Training & Evaluation:** Pre-training audit, eksklusi 5 teks kosong (`1.804` layak modeling), stratified split `80:20`, TF-IDF (*train-only*), SMOTE (*train-only*), training & evaluasi 4 skenario, progres langsung 11 tahap, serta halaman **Training & Experiment** dan **Evaluation & Comparison** (`35` tests OK).
- **Phase 5 — Final Visualization & Integration:** Audit integritas independen, modul `src/visualization/charts.py`, finalisasi **Dashboard Overview** & **Visualization** (+ ekspor PNG), panduan pengguna & demonstrasi, verifikasi browser live, serta uji End-to-End (`38` tests OK).

---

## 5. Final Directory Structure

```text
.
├── .streamlit/config.toml
├── artifacts/
│   ├── configs/        (experiment_config.json, lexicon_manifest.json, split_manifest.json)
│   ├── figures/        (.gitkeep; ekspor PNG on-demand dari UI)
│   ├── logs/           (application.log)
│   ├── metrics/        (dataset_audit, preprocessing/labeling/smote/evaluation/CM/predictions)
│   ├── models/         (4 model .joblib, tfidf_vectorizer.joblib, experiment_summary.json)
│   └── runs/           (snapshot riwayat per run_id)
├── data/
│   ├── interim/        (validated_dataset.csv, initial_preprocessed_dataset.csv, labeled_dataset.csv)
│   ├── lexicon/        (positive_lexicon.csv, negative_lexicon.csv, slang_dict.csv)
│   ├── processed/      (final_preprocessed_dataset.csv, modeling_dataset.csv, train/test_dataset.csv)
│   └── raw/            (raw_dataset.csv — read-only)
├── docs/               (PRD, METHODOLOGY, ARCHITECTURE, DESIGN_SYSTEM, IMPLEMENTATION_PLAN, USER_GUIDE, DEMONSTRATION_GUIDE, reports/*)
├── src/                (artifacts, config, data, evaluation, features, labeling, models, preprocessing, ui, visualization)
├── tests/              (test_foundation.py, test_data.py, test_preprocessing.py, test_labeling.py, test_modeling_and_evaluation.py, test_phase5_integration.py)
├── AGENTS.md
├── README.md
├── app.py
└── requirements.txt
```

---

## 6. Dataset Statistics and Data Lineage

1. **Dataset Mentah (`data/raw/raw_dataset.csv`):** `1,888` baris (`SHA-256: beff30fc1eccaf101e721039749b0da7ed11c9cc746cb797013af84581c012c8`), rentang `2023-12-22` s.d. `2026-11-26`.
2. **Filter Periode 2024–2026:** `-7` baris tahun 2023 $\rightarrow$ `1,881` baris (`0` missing, `0` empty, `0` invalid date, `0` invalid score).
3. **Deduplikasi Eksak (`content`, *keep first*):** `-72` baris $\rightarrow$ **`1,809`** ulasan valid (`2024: 766`, `2025: 711`, `2026: 332`).
4. **Eksklusi Teks Kosong Pasca-Preprocessing Lanjutan:** `-5` baris (`525`, `1328`, `1345`, `1348`, `1490`) $\rightarrow$ **`1,804`** ulasan layak pemodelan (`reconciliation_valid: true`).

---

## 7. Final Research Methodology

Mengikuti proposal skripsi terbaru secara penuh:
1. Pengumpulan ulasan `com.kci.access` (2024–2026) tanpa menggunakan rating bintang sebagai label.
2. Preprocessing awal (*cleaning*, *case folding*, *tokenizing*, normalisasi slang `slang_dict.csv` 93 entri).
3. Pelabelan **InSet Lexicon** (`S(d) > 0` Positif, `S(d) < 0` Negatif, `S(d) == 0` Netral) dengan penanganan negasi (`tidak`, `bukan`, `belum`, `jangan`, `window = 2`).
4. Preprocessing lanjutan (NLTK Indonesian stopwords `757` + 5 domain stopwords dengan melindungi negasi + Sastrawi stemming `v1.0.1`).
5. Eksklusi teks akhir kosong $\rightarrow$ Stratified split `80:20` (`random_state=42`) $\rightarrow$ TF-IDF (*fit* train-only) $\rightarrow$ SMOTE (*fit_resample* train-only) $\rightarrow$ Training & evaluasi 4 skenario pada data uji yang identik.

---

## 8. Sentiment Labeling Results

Pada `1,809` ulasan (`data/interim/labeled_dataset.csv`):
- **Positif:** `360` (`19.90%`)
- **Negatif:** `1,349` (`74.57%`)
- **Netral:** `100` (`5.53%`) — `60` kecocokan seimbang, `38` non-kosong tanpa kecocokan leksikon, `2` teks kosong Phase 2.
- **Cakupan Leksikon:** `1,769 / 1,809` (`97.79%`). **Penyesuaian Negasi:** `589` ulasan (`775` penyesuaian).

---

## 9. Preprocessing Results

- **Preprocessing Awal (`1,809` baris):** `2,448` term dinormalisasi pada `1,121` baris; `2` teks kosong (`1328`, `1348`).
- **Preprocessing Lanjutan (`1,809` baris):** `9,274` stopword dihapus pada `1,625` ulasan; `2,244` token di-stem Sastrawi pada `1,068` ulasan; `5` baris memiliki `final_text` kosong; label sentimen 100% dipertahankan.

---

## 10. Train-Test Split Results

Dari `1,804` baris (`modeling_dataset.csv`, `Negatif=1,349`, `Positif=357`, `Netral=98`):
- **Train (`80%`):** `1,443` baris (`Negatif=1,079`, `Netral=78`, `Positif=286`).
- **Test (`20%`):** `361` baris (`Negatif=270`, `Netral=20`, `Positif=71`).
- `0` overlap `review_id` maupun `content` asli; `37` baris uji memiliki `final_text` identik dengan latih akibat penyusutan teks pendek.

---

## 11. TF-IDF Configuration

- `TfidfVectorizer(ngram_range=(1, 1), max_features=None, min_df=1, sublinear_tf=False, token_pattern=r"(?u)\b\w+\b")` di-fit eksklusif pada data latih (`final_text` saja).
- Kosakata: `1,885` term (`test_only_in_vocab = 0`).
- Matriks Train: `(1443, 1885)` (`density=0.003807`, `0` vektor nol). Matriks Test: `(361, 1885)` (`density=0.003224`, `4` vektor nol OOV).

---

## 12. SMOTE Results

`SMOTE(random_state=42, k_neighbors=5, sampling_strategy='auto')` pada matriks TF-IDF latih:
- Sebelum: `1,443` (`Negatif=1,079`, `Netral=78`, `Positif=286`).
- Sesudah: `3,237` (`Negatif=1,079`, `Netral=1,079`, `Positif=1,079`; total `+1,794` sampel sintetis: `Netral +1,001`, `Positif +793`).
- Data uji tetap `361` sampel asli (`test_data_untouched = true`).

---

## 13. Four Experimental Scenarios

1. `nb_no_smote`: `MultinomialNB(alpha=1.0)` pada data latih asli (`0.0020s` train).
2. `nb_smote`: `MultinomialNB(alpha=1.0)` pada data latih SMOTE (`0.0036s` train).
3. `svm_no_smote`: `SVC(kernel='linear', C=1.0, random_state=42)` pada data latih asli (`0.0843s` train).
4. `svm_smote`: `SVC(kernel='linear', C=1.0, random_state=42)` pada data latih SMOTE (`0.3645s` train).

---

## 14. Final Evaluation Results

| Skenario | Accuracy | Macro Precision | Macro Recall | **Macro F1-Score** | Weighted F1 | CM `[Neg, Net, Pos]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `nb_no_smote` | `0.7673` | `0.5876` | `0.3662` | `0.3483` | `0.6825` | `[[270,0,0], [20,0,0], [64,0,7]]` |
| `nb_smote` | `0.6731` | `0.4652` | **`0.5001`** | **`0.4748`** | `0.6941` | `[[199,20,51], [10,4,6], [24,7,40]]` |
| `svm_no_smote` | **`0.7839`** | `0.4980` | `0.4151` | `0.4206` | **`0.7301`** | `[[264,0,6], [18,0,2], [52,0,19]]` |
| `svm_smote` | `0.7119` | `0.4365` | `0.4557` | `0.4444` | `0.7162` | `[[217,15,38], [12,0,8], [28,3,40]]` |

---

## 15. Research Findings

1. Ketidakseimbangan kelas (`74.8%` Negatif vs `5.4%` Netral pada dataset pemodelan) membuat kedua model tanpa SMOTE bias ke kelas mayoritas dan menghasilkan `0.0000` Recall pada kelas `Netral`.
2. SMOTE menurunkan *Accuracy* (`-9.42 pp` pada NB; `-7.20 pp` pada SVM), namun secara konsisten meningkatkan **Macro F1-score** pada kedua algoritma (`+12.65 pp` pada NB; `+2.37 pp` pada SVM) serta menaikkan Recall kelas minoritas `Positif` hingga `56.34%` pada keduanya.
3. Skenario terbaik menurut **Macro F1-score** adalah **`Naive Bayes (Dengan SMOTE)` (`0.4748`)**.

---

## 16. Final Application Feature List

- 8 halaman interaktif terstruktur (*Modern Academic Analytics Dashboard*): Dashboard Overview, Dataset & Crawling, Preprocessing Awal, Pelabelan Sentimen, Preprocessing Lanjutan, Training & Experiment, Evaluation & Comparison, dan Visualization.
- Eksekusi pipeline end-to-end dengan progres langsung 11 tahap dan perlindungan *stale artifact*.
- Inspeksi detail data lineage, perbandingan teks bertahap, skor polaritas per token, kosakata & bobot TF-IDF, sebaran SMOTE, confusion matrix, dan filter prediksi salah.
- Unduhan lengkap seluruh artifact CSV, JSON, dan grafik PNG.

---

## 17. UI Verification & Host-Observed Evidence

Inspeksi desktop browser nyata (`1440x900`) dilakukan terhadap aplikasi Streamlit pada `http://localhost:8501` di seluruh 8 halaman dengan `0` exception Streamlit. Bug layout HTML pada `Status Pipeline Penelitian` serta pemotongan judul grafik yang ditemukan pada inspeksi awal telah diperbaiki dan diverifikasi ulang setelah restart server (bukti tangkapan layar host: `C:/Users/USER/.gemini/antigravity/brain/26b32551-b123-4044-86d0-99f2a1f040fe/browser_evidence/80666d8e-0b18-44fc-b92f-c85053ee3048/final_step_58.png`).

---

## 18. Research Integrity Verification

Audit integritas penuh pada [FINAL_RESEARCH_INTEGRITY_AUDIT.md](file:///c:/Tugas/Semester%207/Seminar%20Proposal/Projek/new/docs/reports/FINAL_RESEARCH_INTEGRITY_AUDIT.md) mengonfirmasi `0` kebocoran data, SHA-256 dataset mentah utuh, dan kecocokan seluruh metrik hingga `< 1e-12`.

---

## 19. End-to-End Testing Results

Pengujian E2E Mode A (memuat hasil tersimpan pada seluruh 8 halaman via `AppTest`) dan Mode B (eksekusi lengkap Dataset $\rightarrow$ Preprocessing Awal $\rightarrow$ Pelabelan $\rightarrow$ Preprocessing Lanjutan $\rightarrow$ Split $\rightarrow$ TF-IDF $\rightarrow$ SMOTE $\rightarrow$ Training 4 Skenario $\rightarrow$ Evaluasi $\rightarrow$ Ekspor PNG pada workspace temporer terisolasi) lulus tanpa memodifikasi artifact penelitian utama.

---

## 20. Final Automated Test Results

- `python -m compileall app.py src tests` $\rightarrow$ exit code `0`.
- `python -m unittest discover -s tests -v` $\rightarrow$ **38 tests ran in `9.618s` — `OK` (38 passed, 0 failed)**.

---

## 21. Known Issues and Limitations

1. Label evaluasi berasal dari InSet Lexicon otomatis (bukan *ground truth* anotator manusia).
2. Overlap `1,142` entri pada InSet mentah diselesaikan dengan kebijakan `sum_weights` tanpa bobot kustom.
3. Jendela negasi (`window=2`), batas klausa konjungsi, dan hyperparameter model (`alpha=1.0`, `SVC linear C=1.0`, `SMOTE k_neighbors=5`) adalah parameter baseline usulan awal; tanda baca telah dihapus sebelum Phase 3, dan pencocokan unigram tidak mencocokkan entri multi-kata InSet.
4. Stopword NLTK menghapus kata seperti `baik`/`sudah`/`lebih`, menyebabkan 3 ulasan pendek kosong bersama 2 ulasan emoji/simbol (`5` baris dikecualikan dari pemodelan).
5. `37` baris uji memiliki `final_text` identik dengan data latih (dari `content` asli berbeda), dan `4` sampel uji menghasilkan vektor TF-IDF nol (OOV).
6. Tidak dilakukan uji signifikansi statistik formal; hasil bergantung pada satu *stratified split* `80:20` (`random_state=42`).

---

## 22. Final Acceptance Checklist

- [x] Research Integrity Audit lulus (`FINAL_RESEARCH_INTEGRITY_AUDIT.md`).
- [x] Dashboard Overview & Visualization selesai dan sesuai *design system*.
- [x] Seluruh 8 halaman konsisten, interaktif, dan bebas error di browser maupun `AppTest`.
- [x] Seluruh artifact tersimpan persisten, ber-checksum, dan mendeteksi *stale state*.
- [x] Ekspor CSV, JSON, dan PNG berfungsi.
- [x] User Guide (`docs/USER_GUIDE.md`) dan Demonstration Guide (`docs/DEMONSTRATION_GUIDE.md`) selesai.
- [x] Seluruh 38 automated tests lulus (`OK`).
- [x] Dataset mentah dan proposal asli tetap utuh.

---

## 23. Application Startup Instructions

```powershell
python -m nltk.downloader stopwords
streamlit run app.py
```

---

## 24. Recommendations for Thesis Demonstration

Ikuti urutan 10 langkah pada [DEMONSTRATION_GUIDE.md](file:///c:/Tugas/Semester%207/Seminar%20Proposal/Projek/new/docs/DEMONSTRATION_GUIDE.md) menggunakan artifact tersimpan agar alur presentasi ringkas, fokus pada temuan ilmiah (Accuracy vs Macro F1-score serta dampak SMOTE), dan terhindar dari waktu tunggu retraining.

---

## 25. Final Project Readiness Assessment

**SIAP PENUH (Production-Ready for Thesis Research & Defense).** Seluruh kode, data, artifact eksperimen, audit integritas, pengujian otomatis (`38/38 OK`), verifikasi browser langsung, serta dokumentasi pengguna dan demonstrasi telah lengkap dan terverifikasi.
