# Final Research Integrity Audit Report

**Tanggal Audit:** 2026-12-05  
**Run ID Terverifikasi:** `run_20261205_093449_7a2128`  
**Status:** Lulus Penuh (Zero Calculation or Leakage Defects)

---

## 1. Ringkasan Audit

Audit integritas independen telah dilakukan terhadap seluruh artifact Phase 1–4 (`data/raw/raw_dataset.csv`, `data/processed/modeling_dataset.csv`, `train_dataset.csv`, `test_dataset.csv`, `tfidf_vectorizer.joblib`, `smote_report.json`, 4 classifier `.joblib`, 4 `predictions_*.csv`, 4 `classification_report_*.json`, 4 `confusion_matrix_*.json`, `evaluation_comparison.json`, dan `experiment_summary.json`) dengan menghitung ulang seluruh metrik secara langsung dari file prediksi dan data uji tersimpan.

**Kesimpulan:** Tidak ditemukan cacat metodologi, kesalahan perhitungan, maupun kebocoran data (*data leakage*).

---

## 2. Verifikasi Integritas Data & Anti-Leakage

| Aspek Pemeriksaan | Hasil Verifikasi | Status |
| :--- | :--- | :---: |
| **Checksum `data/raw/raw_dataset.csv`** | `beff30fc1eccaf101e721039749b0da7ed11c9cc746cb797013af84581c012c8` (identik dengan audit Phase 1.1) | **Valid** |
| **Kesamaan `review_id` data uji antar 4 skenario** | `361` ID identik dan berurutan sama pada `predictions_nb_no_smote.csv`, `nb_smote`, `svm_no_smote`, dan `svm_smote` | **Valid** |
| **Overlap `review_id` & `content` asli (Train vs Test)** | `0` tumpang tindih `review_id`; `0` tumpang tindih `content` asli | **Valid** |
| **Fit TF-IDF Eksklusif pada Train** | Kosakata `1,885` term identik dengan token unik pada `train_dataset.csv` (`test_only_in_vocab = 0`) | **Valid** |
| **SMOTE Eksklusif pada Fitur Train** | Train `1,443 -> 3,237` (`+1,794` sintetis); Test tetap `361` sampel asli (`test_data_untouched = true`) | **Valid** |
| **Rating Bintang Tidak Digunakan** | Kolom fitur TF-IDF hanya menggunakan `final_text` | **Valid** |

---

## 3. Verifikasi Perhitungan Ulang Metrik Evaluasi

Seluruh metrik dihitung ulang secara independen dari `predictions_<sid>.csv` (`reference_label` vs `predicted_label`) dan dibandingkan dengan `classification_report_<sid>.json` serta `evaluation_comparison.json` hingga toleransi `< 1e-12`:

| Skenario | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Total CM | Support Total | Selisih vs Artifact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nb_no_smote` | `0.767313` | `0.587571` | `0.366197` | `0.348291` | `361` | `361` | `< 1e-12` |
| `nb_smote` | `0.673130` | `0.465160` | `0.500139` | `0.474769` | `361` | `361` | `< 1e-12` |
| `svm_no_smote` | `0.783934` | `0.498041` | `0.415128` | `0.420642` | `361` | `361` | `< 1e-12` |
| `svm_smote` | `0.711911` | `0.436491` | `0.455695` | `0.444361` | `361` | `361` | `< 1e-12` |

- **Pemilihan Model Terbaik:** Berdasarkan **Macro F1-score**, **`nb_smote`** (`0.474769`) terpilih sebagai skenario terbaik (`is_tie = false`), berbeda dari model dengan *Accuracy* tertinggi (`svm_no_smote`, `0.783934`).
- **Verifikasi Selisih Poin Persentase (*Full-Precision*):**
  - `nb_smote_impact`: Accuracy `-9.42 pp`, Macro Precision `-12.24 pp`, Macro Recall `+13.39 pp`, Macro F1 **`+12.65 pp`** (cocok).
  - `svm_smote_impact`: Accuracy `-7.20 pp`, Macro Precision `-6.15 pp`, Macro Recall `+4.06 pp`, Macro F1 **`+2.37 pp`** (cocok).
  - `nb_vs_svm_no_smote`: Accuracy `+1.66 pp`, Macro Precision `-8.95 pp`, Macro Recall `+4.89 pp`, Macro F1 `+7.24 pp` (cocok).
  - `nb_vs_svm_with_smote`: Accuracy `+3.88 pp`, Macro Precision `-2.87 pp`, Macro Recall `-4.44 pp`, Macro F1 `-3.04 pp` (cocok).

---

## 4. Audit `final_text` Identik Lintas Train dan Test

- **Jumlah baris uji yang memiliki `final_text` sama dengan baris latih:** **`37`** dari `361` baris (`10.25%`), mencakup `24` string unik (mis. `"error"`, `"bagus"`, `"aplikasi error"`, `"good"`, `"buruk"`).
- **Asal-usul:** Seluruh `37` baris tersebut berasal dari **ulasan asli yang berbeda** (`overlapping_original_content = 0`), namun menyusut menjadi token akhir yang identik akibat normalisasi, stopword removal, dan stemming.
- **Potensi Dampak pada Evaluasi:** Akurasi pada `37` baris tersebut lebih tinggi (`nb_no_smote: 91.89%`, `nb_smote: 75.68%`, `svm_no_smote: 91.89%`, `svm_smote: 86.49%`) dibandingkan `324` baris uji non-identik (`75.00%`, `66.36%`, `76.85%`, `69.44%`). Sesuai aturan integritas, split tidak diubah secara diam-diam dan temuan ini dicatat transparan sebagai keterbatasan dataset teks pendek.
