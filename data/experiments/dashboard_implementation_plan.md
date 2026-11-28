# Rencana Implementasi Integrasi Dashboard & Visualisasi Hasil Penelitian

> **Status Dokumen:** Rancangan / Perencanaan (*Read-Only Audit*). Belum ada perubahan kode, dataset, maupun artifact model pada tahap ini.

---

## 1. Audit Kondisi Dashboard Saat Ini

| File | Kondisi Saat Ini | Temuan & Celah |
|---|---|---|
| `app.py` | Memakai tema Modern Academic (`#F8FAFC` / `#059669`) & ringkasan alur penelitian. | Baris 41 masih menulis `"Crawling, Manual Annotation, dan Preprocessing ulasan C-Access"`, perlu diselaraskan ke Unified Preprocessing + Lexicon-Based Labeling. |
| `pages/1_Dashboard.py` | Memiliki header, status penelitian dinamis, banner `RESEARCH RESULT`, 6 KPI dataset (`1.816`, `1.681`, `135`, `1.252`, `41`, `388`), chart distribusi sentimen, tabel 7 tahap pipeline, serta 4 card + tabel ringkas eksperimen. | Belum memiliki: KPI `Total Raw (1.888)` & `Coverage Labeling (92,57%)`, visualisasi `Labeled vs Unlabeled`, KPI `Experiment Overview` (`4 eksperimen`, `337 test samples`, `Best Accuracy`, `Best Macro F1`), grafik perbandingan metrik, serta panel khusus **Best Model** berbasis **F1 Macro**. |
| `pages/7_Visualization.py` | Memiliki Experiment Selector, tabel 4 skenario, 5 grafik terpisah per metrik, SMOTE distribution chart, 1 Confusion Matrix + 1 Classification Report (per pilihan dropdown), dan Experiment Details. | Belum memiliki: Section `Dataset Distribution` (Section 1), grafik gabungan `Accuracy/F1 Macro/F1 Weighted` & ranking (Section 2), grafik & tabel delta dampak SMOTE dalam **pp** (Section 3), tampilan 4 Confusion Matrix sekaligus (Section 4), grafik perbandingan Per-Class Performance (Section 5), Section `Sensitivity Analysis` 337 vs 304 (Section 6), serta `Research Interpretation` otomatis berbasis data aktual (Section 7). |
| `utils/dashboard_ui.py` | Berisi helper inspeksi dataset/artifact, chart distribusi sentimen, chart metrik tunggal, SMOTE chart, heatmap CM, dan formatter classification report. | Perlu ditambah builder reusable untuk: `Labeled vs Unlabeled`, `Best Model` selector berbasis F1 Macro, `SMOTE Impact (pp)` chart/table, `Per-Class Performance` grouped chart, `4-up Confusion Matrix`, `Sensitivity Analysis` loader/chart, dan generator `Research Interpretation` deterministik. |
| `model/` & `data/experiments/` | Berisi 11 artifact penelitian aktual (`experiment_type: research`) serta laporan audit `experiment_result_audit.md` dan `experiment_sensitivity_audit.md`. | Data eksperimen utama sudah terstruktur JSON (`comparison_summary.json`, `eval_*.json`), sedangkan hasil sensitivity analysis baru berupa markdown (perlu sumber terstruktur atau fungsi read-only cached). |

---

## 2. Komponen yang Dipertahankan
- Tema **Modern Academic Data Analytics Dashboard** (`.streamlit/config.toml`, off-white `#F8FAFC`, card putih `#FFFFFF`, aksen emerald `#059669`, warna kelas konsisten: Negatif `#DC2626`, Netral `#D97706`, Positif `#059669`).
- Proteksi `render_experiment_status_banner()` (`RESEARCH RESULT` vs `SIMULATION DATA`).
- Loader artifact dari `utils/experiments.py` (`load_comparison_summary`, `load_experiment_artifacts`).
- Fungsi `inspect_dataset_status()`, `determine_research_status()`, `get_pipeline_stages_status()`, dan `render_empty_state()`.
- Urutan kelas konsisten (`Negatif`, `Netral`, `Positif`) dan orientasi Confusion Matrix (`Rows = Actual`, `Columns = Predicted`).

---

## 3. Komponen yang Harus Diperbarui
1. **`app.py`:** Perbaiki 1 kalimat di card `Tahap Data` agar konsisten dengan Unified Preprocessing & Lexicon-Based Labeling.
2. **`utils/dashboard_ui.py`:** Tambah fungsi komputasi metrik turunan (delta `pp` SMOTE, pemilihan Best Model berbasis F1 Macro, perbandingan per kelas, generator insight aktual, serta loader/komputasi read-only Sensitivity Analysis).
3. **`pages/1_Dashboard.py`:** Restrukturisasi ke 5 blok terpadu (Research Overview, Dataset Overview, Experiment Overview, Model Performance Comparison, Best Model) + Pipeline Status.
4. **`pages/7_Visualization.py`:** Restrukturisasi menjadi 7 section analitis yang terstruktur rapi menggunakan tabs/columns agar tidak padat.

---

## 4. Rancangan Dashboard Utama (`pages/1_Dashboard.py`)

### Wireframe Teks
```text
+------------------------------------------------------------------------------+
| [Header] Sentiment Analysis Dashboard                                        |
| Judul penelitian | Dataset: Ulasan Aplikasi C-Access | Status: RESEARCH      |
+------------------------------------------------------------------------------+
| [Banner] RESEARCH RESULT — Hasil eksperimen berasal dari dataset aktual      |
+------------------------------------------------------------------------------+
| A. RESEARCH OVERVIEW                                                         |
| [Algoritma: MultinomialNB & LinearSVC] [SMOTE: Train-only, k=5] [Split 80:20]|
+------------------------------------------------------------------------------+
| B. DATASET OVERVIEW                                                          |
| KPI: [Raw: 1.888] [Unik: 1.816] [Labeled: 1.681] [Unlabeled: 135] [Cov:92.6%]|
| +----------------------------------+ +-------------------------------------+ |
| | Chart: Distribusi Sentimen       | | Chart: Labeled vs Unlabeled         | |
| | Neg 1.252 | Pos 388 | Net 41     | | (1.681 vs 135) + Info Dataset Final | |
| +----------------------------------+ +-------------------------------------+ |
+------------------------------------------------------------------------------+
| C. EXPERIMENT OVERVIEW                                                       |
| KPI: [Eksperimen: 4] [Test Set: 337] [Best Acc: SVM+SMOTE 89.61%] [Best F1M] |
+------------------------------------------------------------------------------+
| D. MODEL PERFORMANCE COMPARISON      | E. BEST MODEL (Berdasarkan F1 Macro)  |
| +----------------------------------+ | +-----------------------------------+ |
| | Grouped Bar Chart + Tabel 4 Model| | | Kandidat Terbaik: SVM + SMOTE     | |
| | (Acc, Prec M, Rec M, F1M, F1W)   | | | Acc: 89.61% | Macro P: 75.80%     | |
| +----------------------------------+ | | Macro R: 61.52% | Macro F1: 64.75% | |
|                                      | | Weighted F1: 88.77%               | |
|                                      | +-----------------------------------+ |
+------------------------------------------------------------------------------+
| [Expander] Dataset Pipeline Status (7 Tahap Aktual)                          |
+------------------------------------------------------------------------------+
```

---

## 5. Rancangan Halaman Visualisasi (`pages/7_Visualization.py`)

### Wireframe Teks
```text
+------------------------------------------------------------------------------+
| [Header] Visualisasi & Analisis Eksperimen | [Banner] RESEARCH RESULT        |
+------------------------------------------------------------------------------+
| [Section 1] Dataset Distribution                                             |
| - Bar/Donut distribusi dataset final (Negatif 1.252, Positif 388, Netral 41) |
| - Info ketidakseimbangan kelas & rasio Labeled (1.681) vs Unlabeled (135)    |
+------------------------------------------------------------------------------+
| [Section 2] Model Comparison                                                 |
| - Grouped Bar: Accuracy, F1 Macro, F1 Weighted (skala 0-100%)                |
| - Grouped Bar: Precision Macro, Recall Macro, F1 Macro                       |
| - Tabel Ranking 4 Skenario                                                   |
+------------------------------------------------------------------------------+
| [Section 3] Impact of SMOTE                                                  |
| - Tabs/Columns: [Naive Bayes: NB vs NB+SMOTE] | [SVM: SVM vs SVM+SMOTE]      |
| - Bar/Delta Chart perubahan dalam percentage points (pp) + Distribusi SMOTE  |
+------------------------------------------------------------------------------+
| [Section 4] Confusion Matrix (4 Model)                                       |
| - Grid 2x2 Heatmap (NB, NB+SMOTE, SVM, SVM+SMOTE) urutan Neg-Net-Pos         |
+------------------------------------------------------------------------------+
| [Section 5] Per-Class Performance                                            |
| - Selector Kelas / Grouped Bar (Precision, Recall, F1-score per kelas)       |
| - Tabel Classification Report lengkap                                        |
+------------------------------------------------------------------------------+
| [Section 6] Sensitivity Analysis (Pendukung — Terpisah dari Hasil Utama)     |
| - Tabel & Chart perbandingan Main (337) vs Non-Overlap (304)                 |
| - Penegasan ranking tidak berubah & SVM + SMOTE tetap #1 (F1 Macro 63.93%)   |
+------------------------------------------------------------------------------+
| [Section 7] Research Interpretation                                          |
| - Insight otomatis berbasis metrik aktual (tanpa klaim tak berdasar)         |
+------------------------------------------------------------------------------+
```

---

## 6. Rancangan Grafik
- **Skala Sumbu Y:** Seluruh grafik metrik persentase memakai rentang seragam `0–108%` atau `0–110%` (dimulai dari `0`, tidak memotong sumbu agar tidak menyesatkan).
- **Jenis Grafik:**
  1. *Horizontal Bar* untuk distribusi sentimen & Labeled vs Unlabeled (label jumlah + `%`).
  2. *Grouped Bar* untuk perbandingan metrik 4 model & dampak SMOTE (`Without SMOTE` `#64748B` vs `With SMOTE` `#059669`).
  3. *Diverging / Annotated Bar (pp)* untuk delta dampak SMOTE (`+` emerald `#059669`, `-` merah `#DC2626`).
  4. *Heatmap 3×3* dengan `Rows = Actual` dan `Columns = Predicted` (`Negatif`, `Netral`, `Positif`).
  5. *Grouped Bar Per-Class* untuk membandingkan `Precision`, `Recall`, dan `F1-score` per kelas sebelum vs sesudah SMOTE.
  6. *Grouped Bar Sensitivity* membandingkan `Main (337)` vs `Non-Overlap (304)`.

---

## 7. Data Source Setiap Komponen

| Komponen | Sumber Data Tunggal | Hardcode? |
|---|---|---|
| KPI Raw, Unik, Labeled, Unlabeled, Coverage | `inspect_dataset_status()` membaca `data/raw_dataset.csv` & `data/labeled_dataset.csv` | Tidak |
| Distribusi Sentimen Final & Labeled vs Unlabeled | `inspect_dataset_status()` (`labeled_dataset.csv`) & `pipeline_metadata` (`dataset_preprocessing.csv`) | Tidak |
| Pipeline Status 7 Tahap | `get_pipeline_stages_status()` membaca keberadaan & isi file aktual `data/` dan `model/` | Tidak |
| KPI & Tabel Eksperimen (4 skenario) | `load_comparison_summary("model")` (`model/comparison_summary.json`) | Tidak |
| Best Model (F1 Macro tertinggi) | `max(..., key=lambda r: r["f1_macro"])` dari `comparison_summary.json` | Tidak |
| Dampak SMOTE (pp) & Distribusi Train/Test | Selisih langsung dari `scenarios` & `smote_info` di `comparison_summary.json` | Tidak |
| Confusion Matrix & Classification Report | `results[key]["confusion_matrix"]` & `results[key]["classification_report"]` dari `comparison_summary.json` / `eval_*.json` | Tidak |
| Sensitivity Analysis (337 vs 304) | **Rekomendasi:** Fungsi read-only `@st.cache_data` (atau file terstruktur `data/experiments/sensitivity_summary.json` yang diekspor dari skrip audit) menggunakan model `.pkl` + `dataset_preprocessing.csv`, **bukan** angka hardcoded | Tidak |
| Research Interpretation | Template aturan berbasis nilai aktual di `comparison_summary.json` | Tidak |

---

## 8. Urutan Implementasi (Setelah Disetujui)
1. **Tahap 1 — Data Layer (`utils/dashboard_ui.py`):** Tambah fungsi read-only `compute_smote_impact()`, `select_best_model()`, `extract_per_class_metrics()`, `compute_sensitivity_comparison()` (cached), dan `generate_research_insights()`.
2. **Tahap 2 — Chart Builders (`utils/dashboard_ui.py`):** Tambah builder grafik baru dengan skala konsisten `0–110%` dan palet warna seragam.
3. **Tahap 3 — Home & Dashboard (`app.py`, `pages/1_Dashboard.py`):** Implementasi 5 blok Dashboard + perbaiki teks `app.py`.
4. **Tahap 4 — Visualization (`pages/7_Visualization.py`):** Implementasi 7 section Visualization lengkap.
5. **Tahap 5 — Verification:** `py_compile`, uji konsistensi nilai KPI terhadap JSON/CSV aktual, dan `AppTest` pada seluruh halaman.

---

## 9. Potensi Masalah & Mitigasi
- **Kepadatan Halaman (`7_Visualization.py`):** Menampilkan 4 Confusion Matrix + banyak grafik sekaligus bisa membuat scroll terlalu panjang. *Mitigasi:* Gunakan grid 2×2 untuk Confusion Matrix dan `st.tabs` untuk Per-Class Performance (Negatif / Netral / Positif atau Precision / Recall / F1).
- **Performa Reload Sensitivity Analysis:** Menghitung prediksi ulang `X_test` saat halaman dibuka memakan waktu kecil (~0,1–0,3 detik). *Mitigasi:* Bungkus dengan `@st.cache_data` atau muat dari `sensitivity_summary.json`.
- **Empty / Simulation State:** Jika suatu saat `model/` berisi artifact `simulation` atau kosong, seluruh section baru (Best Model, Impact of SMOTE, Sensitivity Analysis, Research Interpretation) wajib tetap tunduk pada `render_experiment_status_banner()` dan `render_empty_state()`.

---

## 10. Acceptance Criteria
1. Tidak ada angka metrik yang di-hardcode di UI; seluruh angka berasal dari `data/*.csv` dan `model/*.json`.
2. Best Model ditentukan dinamis berdasarkan `f1_macro` tertinggi (`SVM + SMOTE`: `64,75%`).
3. Dampak SMOTE menampilkan selisih dalam satuan `pp` secara akurat (`NB F1 Macro +8,26 pp`, `SVM F1 Macro +8,51 pp`, `NB Acc -2,08 pp`, `SVM Acc +1,18 pp`).
4. Sensitivity Analysis tampil di section terpisah sebagai analisis pendukung dan tidak menimpa angka evaluasi utama.
5. Seluruh halaman lulus `py_compile` dan `streamlit.testing.v1.AppTest` tanpa exception atau artefak HTML bocor.

---

## 11. Rekomendasi UI/UX
- Gunakan maksimal 4–6 KPI per baris agar proporsional pada layar desktop.
- Tempatkan **Best Model** sejajar di samping ringkasan **Model Performance Comparison** pada Dashboard utama agar dosen/penguji langsung melihat kesimpulan utama di layar pertama (*above the fold*).
- Gunakan tabel ringkas + *expanders* untuk detail teknis (`model_params`, `library_versions`) agar visualisasi tetap bersih dan fokus pada analisis ilmiah.
