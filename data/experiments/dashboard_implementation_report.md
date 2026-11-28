# Laporan Implementasi Dashboard & Halaman Visualisasi

- **Tanggal Implementasi:** 2026-11-28
- **Acuan Rancangan:** `data/experiments/dashboard_implementation_plan.md`

---

## 1. File yang Diubah
- `app.py` — Penyelarasan teks kartu `Tahap Data` ke Unified Preprocessing & Lexicon-Based Labeling.
- `utils/dashboard_ui.py` — Penambahan helper analitis read-only & chart builders Plotly (`select_best_model`, `build_labeled_vs_unlabeled_chart`, `build_multi_metric_comparison_chart`, `compute_smote_impact`, `build_smote_impact_delta_chart`, `extract_per_class_dataframe`, `build_per_class_metric_chart`, `compute_sensitivity_comparison`, `build_sensitivity_comparison_chart`, `generate_research_insights`).
- `pages/1_Dashboard.py` — Pembaruan Dashboard Utama sesuai 5 blok rancangan.
- `pages/7_Visualization.py` — Pembaruan halaman Visualisasi sesuai 7 section analitis.

---

## 2. Komponen Dashboard yang Dibuat (`pages/1_Dashboard.py`)
1. **Research Overview:** Menampilkan judul penelitian, status penelitian dinamis, dataset (*Ulasan Aplikasi C-Access*), banner `RESEARCH RESULT`, serta ringkasan algoritma (`MultinomialNB` & `LinearSVC`), metode pelabelan (`Lexicon-Based`), dan metode SMOTE (`train-only`).
2. **Dataset KPI & Distribution:** 5 KPI (`Total Review Raw: 1,888`, `Review Unik: 1,816`, `Data Labeled: 1,681`, `Unlabeled: 135`, `Coverage Labeling: 92.57%`) + chart `Distribusi Sentimen Dataset Final` (`Negatif 1.252`, `Positif 388`, `Netral 41` beserta `%`) + chart `Perbandingan Labeled vs Unlabeled`.
3. **Experiment Overview:** 4 KPI (`Jumlah Eksperimen: 4`, `Test Samples: 337`, `Best Accuracy: 89.61%`, `Best Macro F1: 64.75%`).
4. **Model Comparison:** Grouped bar chart perbandingan `Accuracy`, `Precision Macro`, `Recall Macro`, `F1 Macro`, dan `F1 Weighted` untuk 4 skenario dengan skala `0–112%` + tabel ringkasan.
5. **Best Model:** Dipilih secara dinamis oleh `select_best_model()` berdasarkan `F1 Macro` tertinggi (`SVM — With SMOTE`), menampilkan `Accuracy` (89,61%), `Precision Macro` (75,80%), `Recall Macro` (61,52%), `F1 Macro` (64,75%), dan `F1 Weighted` (88,77%).
6. **Dataset & Research Pipeline Status:** Tabel progres 7 tahap aktual di dalam *expander* agar layar utama tetap bersih.

---

## 3. Komponen Visualisasi yang Dibuat (`pages/7_Visualization.py`)
1. **Section 1 — Dataset Distribution:** Chart distribusi sentimen final dan rasio Labeled vs Unlabeled.
2. **Section 2 — Model Performance Comparison:** Grouped bar chart (`Accuracy, F1 Macro, F1 Weighted`), grouped bar chart (`Precision Macro, Recall Macro, F1 Macro`), dan tabel peringkat berdasarkan `F1 Macro`.
3. **Section 3 — Impact of SMOTE:** Grafik delta `pp` untuk `Naive Bayes vs NB + SMOTE` dan `SVM vs SVM + SMOTE` (hijau untuk kenaikan, merah untuk penurunan), tabel lengkap `Tanpa SMOTE` vs `Dengan SMOTE` vs `Delta (pp)`, serta expander distribusi sampel train sebelum/sesudah SMOTE vs testing asli.
4. **Section 4 — Confusion Matrix (Grid 2×2):** 4 heatmap dalam urutan kelas konsisten `Negatif → Netral → Positif` (`Rows = Actual`, `Columns = Predicted`).
5. **Section 5 — Per-Class Performance:** Tabs interaktif untuk `F1-Score`, `Recall`, dan `Precision` per kelas (`Negatif`, `Netral`, `Positif`) pada 4 model, plus tab `Classification Report` lengkap.
6. **Section 6 — Sensitivity Analysis (Analisis Robustness Tambahan):** Perbandingan terpisah antara `Main Test Set (337)` dan `Non-Overlap Subset (304)` untuk `Accuracy`, `F1 Macro`, dan `F1 Weighted`, beserta konfirmasi bahwa ranking model **tidak berubah**.
7. **Section 7 — Research Interpretation:** Insight otomatis berbasis angka aktual artifact (model terbaik, dampak SMOTE pada NB dan SVM, performa kelas Netral & catatan support=8, dan trade-off mayoritas vs minoritas) + expander detail teknis reproducibility.

---

## 4. Sumber Data Setiap Komponen
- **KPI & Distribusi Dataset:** `inspect_dataset_status()` membaca langsung `data/raw_dataset.csv`, `data/labeled_dataset.csv`, dan `data/dataset_preprocessing.csv`.
- **Metrik Eksperimen, Best Model, Dampak SMOTE, Confusion Matrix, Classification Report:** `load_experiment_state()` dan `load_comparison_summary()` membaca `model/comparison_summary.json` dan `model/eval_*.json`.
- **Sensitivity Analysis:** `compute_sensitivity_comparison()` (`@st.cache_data`, *read-only*) memuat `data/dataset_preprocessing.csv`, merekonstruksi split deterministik dari `pipeline_metadata` (`random_state=42`, `test_size=0.2`), dan mengevaluasi model `.pkl` tersimpan via `model/tfidf_vectorizer.pkl` tanpa training ulang.
- Tidak ada angka eksperimen yang di-hardcode di kode UI.

---

## 5. Deskripsi UI
Menggunakan tema *Modern Academic Data Analytics Dashboard* (off-white `#F8FAFC`, card putih `#FFFFFF`, border `#E2E8F0`, aksen emerald `#059669`, dan warna kelas konsisten: Negatif `#DC2626`, Netral `#D97706`, Positif `#059669`), dengan hierarki jelas, skala sumbu Y grafik persentase dimulai dari `0`, dan proteksi banner `RESEARCH RESULT`.

---

## 6. Hasil Testing
- **`py_compile`:** **PASS** pada `app.py`, `utils/dashboard_ui.py`, `pages/1_Dashboard.py`, dan `pages/7_Visualization.py`.
- **Unit Test (`tests/`):** **29/29 PASS** (0.275s).
- **Streamlit `AppTest`:**
  - `app.py`: **PASS** (tanpa exception).
  - `pages/1_Dashboard.py`: **PASS** — seluruh KPI dan metrik Best Model terverifikasi identik dengan artifact aktual (`1,888`, `1,816`, `1,681`, `135`, `92.57%`, `4`, `337`, `89.61%`, `64.75%`, `75.80%`, `61.52%`, `88.77%`) dan banner `RESEARCH RESULT` aktif.
  - `pages/7_Visualization.py`: **PASS** — seluruh 7 section berjalan tanpa exception, banner `RESEARCH RESULT` aktif, dan status ranking Sensitivity Analysis terverifikasi `TIDAK BERUBAH`.

---

## 7. Potensi Masalah
- Streamlit mencatat deprecation warning terkait `use_container_width=True` (masih didukung penuh pada versi saat ini, namun dapat dimigrasikan ke `width='stretch'` pada pemeliharaan mendatang).

---

## 8. Konfirmasi Integritas Model dan Dataset
Timestamp dan ukuran `model/comparison_summary.json` (7:38:00 PM), `data/raw_dataset.csv` (4:32:35 PM), `data/labeled_dataset.csv` (7:35:32 PM), dan `data/dataset_preprocessing.csv` (7:35:32 PM) terverifikasi **tidak berubah**. Tidak ada training ulang dan tidak ada perubahan pada dataset maupun pipeline penelitian.
