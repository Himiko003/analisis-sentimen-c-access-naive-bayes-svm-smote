# Audit Lanjutan Hasil 4 Eksperimen Machine Learning

- **Tanggal Audit:** 2026-11-28 (Waktu eksperimen UTC: `2026-11-28T12:38:00.191014+00:00`)
- **Dataset:** `data/dataset_preprocessing.csv` (**1.681** data valid; Train 80% = **1.344**, Test 20% = **337**)
- **Tipe Eksperimen:** `research` (`is_simulation: False`)
- **Sifat Audit:** *Read-only* (tanpa training ulang, tanpa perubahan kode, model, atau dataset).

---

## 1. Ringkasan Validasi Artifact
Seluruh **11 file artifact** di folder `model/` telah diperiksa dan diverifikasi terhadap prediksi langsung model `.pkl` atas `tfidf_vectorizer.pkl`:
- `comparison_summary.json`, `pipeline_config.json`, `tfidf_vectorizer.pkl`
- `model_nb_no_smote.pkl` & `eval_nb_no_smote.json`
- `model_nb_smote.pkl` & `eval_nb_smote.json`
- `model_svm_no_smote.pkl` & `eval_svm_no_smote.json`
- `model_svm_smote.pkl` & `eval_svm_smote.json`

**Hasil Verifikasi:**
- Seluruh angka pada `comparison_summary.json` (`scenarios` dan `results`) **100% identik** dengan masing-masing file `eval_*.json`.
- Prediksi ulang model `.pkl` terhadap `X_test` yang di-transform oleh `tfidf_vectorizer.pkl` menghasilkan Confusion Matrix yang **100% identik** dengan yang tersimpan di JSON.
- `tfidf_vectorizer.pkl` terverifikasi memiliki `vocabulary_` (1.950 fitur) dan `idf_` yang identik dengan fitting pada `X_train` saja.

---

## 2. Confusion Matrix 4 Model
Urutan kelas konsisten: **Baris (Rows) = Actual**, **Kolom (Columns) = Predicted** (`Negatif → Netral → Positif`).

### A. Naive Bayes (Tanpa SMOTE) — `nb_no_smote`
| Actual \ Predicted | Negatif | Netral | Positif | Total Actual |
|---|---:|---:|---:|---:|
| **Negatif** | **251** | 0 | 0 | 251 |
| **Netral** | 8 | **0** | 0 | 8 |
| **Positif** | 43 | 0 | **35** | 78 |
| **Total Predicted** | 302 | 0 | 35 | **337** |

- `Negatif`: TP=251, FP=51, FN=0, Pred=302, Actual=251
- `Netral`: TP=0, FP=0, FN=8, Pred=0, Actual=8
- `Positif`: TP=35, FP=0, FN=43, Pred=35, Actual=78

### B. Naive Bayes + SMOTE — `nb_smote`
| Actual \ Predicted | Negatif | Netral | Positif | Total Actual |
|---|---:|---:|---:|---:|
| **Negatif** | **225** | 20 | 6 | 251 |
| **Netral** | 6 | **2** | 0 | 8 |
| **Positif** | 22 | 4 | **52** | 78 |
| **Total Predicted** | 253 | 26 | 58 | **337** |

- `Negatif`: TP=225, FP=28, FN=26, Pred=253, Actual=251
- `Netral`: TP=2, FP=24, FN=6, Pred=26, Actual=8
- `Positif`: TP=52, FP=6, FN=26, Pred=58, Actual=78

### C. SVM (`LinearSVC`) (Tanpa SMOTE) — `svm_no_smote`
| Actual \ Predicted | Negatif | Netral | Positif | Total Actual |
|---|---:|---:|---:|---:|
| **Negatif** | **249** | 0 | 2 | 251 |
| **Netral** | 8 | **0** | 0 | 8 |
| **Positif** | 29 | 0 | **49** | 78 |
| **Total Predicted** | 286 | 0 | 51 | **337** |

- `Negatif`: TP=249, FP=37, FN=2, Pred=286, Actual=251
- `Netral`: TP=0, FP=0, FN=8, Pred=0, Actual=8
- `Positif`: TP=49, FP=2, FN=29, Pred=51, Actual=78

### D. SVM (`LinearSVC`) + SMOTE — `svm_smote`
| Actual \ Predicted | Negatif | Netral | Positif | Total Actual |
|---|---:|---:|---:|---:|
| **Negatif** | **242** | 1 | 8 | 251 |
| **Netral** | 6 | **1** | 1 | 8 |
| **Positif** | 19 | 0 | **59** | 78 |
| **Total Predicted** | 267 | 2 | 68 | **337** |

- `Negatif`: TP=242, FP=25, FN=9, Pred=267, Actual=251
- `Netral`: TP=1, FP=1, FN=7, Pred=2, Actual=8
- `Positif`: TP=59, FP=9, FN=19, Pred=68, Actual=78

---

## 3. Classification Report 4 Model

### A. Naive Bayes (Tanpa SMOTE)
| Kelas | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negatif | 83,11% | 100,00% | 90,78% | 251 |
| Netral | 0,00% | 0,00% | 0,00% | 8 |
| Positif | 100,00% | 44,87% | 61,95% | 78 |

### B. Naive Bayes + SMOTE
| Kelas | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negatif | 88,93% | 89,64% | 89,29% | 251 |
| Netral | 7,69% | 25,00% | 11,76% | 8 |
| Positif | 89,66% | 66,67% | 76,47% | 78 |

### C. SVM (`LinearSVC`) (Tanpa SMOTE)
| Kelas | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negatif | 87,06% | 99,20% | 92,74% | 251 |
| Netral | 0,00% | 0,00% | 0,00% | 8 |
| Positif | 96,08% | 62,82% | 75,97% | 78 |

### D. SVM (`LinearSVC`) + SMOTE
| Kelas | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negatif | 90,64% | 96,41% | 93,44% | 251 |
| Netral | 50,00% | 12,50% | 20,00% | 8 |
| Positif | 86,76% | 75,64% | 80,82% | 78 |

---

## 4. Perbandingan Dampak SMOTE pada Naive Bayes

| Metrik | Tanpa SMOTE | Dengan SMOTE | Perubahan (pp) |
|---|---:|---:|---:|
| Accuracy | 84,87% | 82,79% | **-2,08 pp** |
| Precision Macro | 61,04% | 62,09% | **+1,05 pp** |
| Recall Macro | 48,29% | 60,44% | **+12,15 pp** |
| F1 Macro | 50,91% | 59,17% | **+8,26 pp** |
| Precision Weighted | 85,05% | 87,17% | **+2,12 pp** |
| Recall Weighted | 84,87% | 82,79% | **-2,08 pp** |
| F1 Weighted | 81,95% | 84,48% | **+2,53 pp** |

- **Kelas Meningkat:** `Positif` (F1 +14,52 pp; Recall +21,80 pp) dan `Netral` (F1 +11,76 pp; Recall +25,00 pp).
- **Kelas Menurun / Trade-off:** `Negatif` mengalami penurunan Recall (-10,36 pp) dan F1 (-1,49 pp) karena 20 sampel aktual Negatif terprediksi sebagai Netral dan 6 sebagai Positif. Hal ini juga menyebabkan Accuracy turun -2,08 pp dan Precision Netral hanya 7,69% (2 TP vs 24 FP).
- **Sumber Peningkatan Macro F1 (+8,26 pp):** Berasal dari **kedua kelas minoritas** (`Positif` +14,52 pp dan `Netral` +11,76 pp).

---

## 5. Perbandingan Dampak SMOTE pada SVM (`LinearSVC`)

| Metrik | Tanpa SMOTE | Dengan SMOTE | Perubahan (pp) |
|---|---:|---:|---:|
| Accuracy | 88,43% | 89,61% | **+1,18 pp** |
| Precision Macro | 61,05% | 75,80% | **+14,75 pp** |
| Recall Macro | 54,01% | 61,52% | **+7,51 pp** |
| F1 Macro | 56,24% | 64,75% | **+8,51 pp** |
| Precision Weighted | 87,08% | 88,78% | **+1,70 pp** |
| Recall Weighted | 88,43% | 89,61% | **+1,18 pp** |
| F1 Weighted | 86,65% | 88,77% | **+2,12 pp** |

- **Kelas Meningkat:** Semua kelas meningkat pada F1-score — `Netral` (+20,00 pp), `Positif` (+4,85 pp), dan `Negatif` (+0,70 pp).
- **Trade-off pada Kelas Negatif:** Recall Negatif turun ringan (-2,79 pp dari 99,20% menjadi 96,41%), tetapi Precision Negatif naik (+3,58 pp dari 87,06% menjadi 90,64%) sehingga F1 Negatif justru **meningkat** (+0,70 pp). Precision Positif turun -9,32 pp karena 8 sampel Negatif dan 1 Netral terprediksi Positif, namun Recall Positif naik signifikan (+12,82 pp).
- **Sumber Peningkatan Macro F1 (+8,51 pp):** Terutama dari kelas `Netral` (+20,00 pp, dari 0% menjadi 20%) dan `Positif` (+4,85 pp).

---

## 6. Analisis Performa Tiap Kelas
- **Tanpa SMOTE:** Baik `MultinomialNB` maupun `LinearSVC` gagal memprediksi kelas `Netral` sama sekali (`TP=0, Pred=0`) dan bias kuat ke kelas mayoritas `Negatif` (Recall 100,00% pada NB, 99,20% pada SVM), sehingga banyak ulasan `Positif` salah masuk ke `Negatif` (43 pada NB, 29 pada SVM).
- **Dengan SMOTE:** Kedua model mulai mampu memprediksi kelas `Netral` dan meningkatkan Recall `Positif` secara substansial. `SVM + SMOTE` memberikan keseimbangan terbaik dengan `Accuracy 89,61%`, `F1 Macro 64,75%`, dan `F1 Weighted 88,77%` serta false positive minimal pada kelas Netral (1 FP vs 24 FP pada `NB + SMOTE`).

---

## 7. Audit Data Leakage
| Pemeriksaan | Status | Bukti dari Artifact & Kode |
|---|---|---|
| Test set identik di 4 skenario | **Terverifikasi** | `test_samples=337` dan `class_distribution_test={'negatif': 251, 'netral': 8, 'positif': 78}` identik pada seluruh `eval_*.json`. |
| Tidak ada test data dalam SMOTE | **Terverifikasi** | `smote_info.applied_on == "train_only"`, `train_samples_before=1344 -> 3003`, `test_samples=337` tidak berubah. |
| TF-IDF di-fit hanya pada training | **Terverifikasi** | `pipeline_config.json` mencatat `fitted_on="train_only"` dan `tfidf_vectorizer.pkl` memiliki `vocabulary_` & `idf_` identik dengan hasil fit `X_train` saja. |
| Evaluasi terhadap test set asli | **Terverifikasi** | Prediksi ulang model `.pkl` pada `X_test` asli menghasilkan CM identik dengan `eval_*.json`. |
| Tidak ada data unlabeled | **Terverifikasi** | `dataset_preprocessing.csv` memiliki 0 baris dengan `annotation_status != 'terverifikasi'`. |
| Tidak ada duplicate `review_id` train-test | **Terverifikasi** | `DUP_REVIEW_ID_IN_PREP = 0` dan `OVERLAP_REVIEW_ID_TRAIN_TEST = 0`. |
| Catatan: Overlap `preprocessed_text` pendek | **Ditemukan (Bukan Leakage Split)** | 22 string `preprocessed_text` pendek (seperti `"bagus"`, `"error"`, `"lambat"`, `"mantap"`, `"ok"`) muncul di train dan test karena deduplikasi dilakukan pada `content` mentah sebelum cleaning/normalisasi (90 baris di `dataset_preprocessing.csv` memiliki `preprocessed_text` yang sama dari `content` berbeda). |

---

## 8. Audit Reproducibility
- **Tersimpan Lengkap:** `random_state=42`, `test_size=0.2`, `stratified=True`, `tfidf_config`, `smote_params` (`k_neighbors=5`, `random_state=42`), `model_params` untuk `MultinomialNB` (`alpha=1.0`, `fit_prior=True`) dan `LinearSVC` (`C=1.0`, `max_iter=5000`, `random_state=42`), serta `library_versions` (`python 3.13.3`, `scikit_learn 1.6.1`, `imbalanced_learn 0.14.2`, `numpy 2.2.6`, `pandas 2.2.3`, `scipy 1.15.3`, `joblib 1.5.1`).
- **Catatan Audit:** `pipeline_config.json` **tidak menyimpan daftar eksplisit `split_indices` atau `test_ids`** (`HAS_EXPLICIT_SPLIT_INDICES_IN_ARTIFACT = False`), namun split dapat direproduksi identik selama dijalankan pada `data/dataset_preprocessing.csv` yang sama dengan `random_state=42` dan versi `scikit-learn` yang tercatat.

---

## 9. Keterbatasan Khusus Kelas Netral
- Jumlah kelas `Netral` keseluruhan hanya **41** sampel (2,44% dari 1.681): **33** di train dan **8** di test.
- **Konsekuensi Metodologis:**
  1. Setiap 1 sampel Netral di test set mewakili **12,50%** Recall kelas Netral — fluktuasi 1–2 prediksi mengubah Precision/Recall/F1 kelas Netral secara sangat tajam (pada `SVM + SMOTE`, 1 TP dan 1 FP langsung menghasilkan Precision 50,00%, Recall 12,50%, F1 20,00%).
  2. Pada SMOTE (`k_neighbors=5`), 33 sampel training Netral di-oversampling hampir 30 kali lipat menjadi 1.001 sampel sintetis di ruang TF-IDF berdimensi 1.950, yang berisiko menimbulkan *over-generalization* pada region kelas Netral (terlihat pada `NB + SMOTE` yang menghasilkan 24 False Positive Netral).
  3. Metrik Macro-average (terutama `F1 Macro`) sangat sensitif terhadap kelas Netral yang hanya memiliki 8 sampel uji, sehingga dalam analisis Bab 4 **Accuracy**, **F1 Macro**, **F1 Weighted**, serta **per-class breakdown** harus dibahas berdampingan secara proporsional.

---

## 10. Kesimpulan Audit & Rekomendasi Tahap Selanjutnya
- **Kesimpulan:** Seluruh 4 eksperimen valid, konsisten antara artifact JSON dan model `.pkl`, bebas leakage `review_id` maupun TF-IDF/SMOTE leakage, serta menunjukkan pola ilmiah yang jelas: **SVM (`LinearSVC`) + SMOTE** merupakan model terbaik (`Accuracy 89,61%`, `F1 Macro 64,75%`, `F1 Weighted 88,77%`), dan SMOTE berhasil mengatasi kegagalan prediksi kelas minoritas (`Netral` dari F1 `0%` → `11,76%` pada NB dan `20,00%` pada SVM) serta meningkatkan `Recall` dan `F1` kelas `Positif`.
- **Rekomendasi Tahap Selanjutnya (Menunggu Persetujuan):**
  1. Meninjau hasil audit ini dan mengonfirmasi apakah temuan (termasuk catatan 22 `preprocessed_text` pendek yang identik pasca-cleaning serta keterbatasan 8 sampel uji Netral) sudah memadai untuk dokumentasi Bab 4.
  2. Setelah disetujui, melanjutkan ke **Fase 6 (Prediction Page)** / penyempurnaan akhir jika diperlukan.
