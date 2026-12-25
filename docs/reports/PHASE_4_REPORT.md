# Phase 4 — TF-IDF, SMOTE, Model Training & Evaluation Report

**Tanggal Laporan:** 2026-12-05  
**Run ID Aktif:** `run_20261205_093449_7a2128`  
**Status:** Selesai & Terverifikasi (Menunggu Review Sebelum Phase 5)

---

## 1. Executive Summary

Phase 4 telah dilaksanakan setelah audit pra-pelatihan ([PHASE_4_PRETRAINING_AUDIT.md](file:///c:/Tugas/Semester%207/Seminar%20Proposal/Projek/new/docs/reports/PHASE_4_PRETRAINING_AUDIT.md)) dinyatakan lulus tanpa cacat implementasi material. Sebanyak `5` baris ber-`final_text` kosong dikecualikan hanya dari dataset pemodelan (`1,809 -> 1,804` baris), lalu dilakukan *stratified train-test split* `80:20` (`1,443` train / `361` test, `random_state=42`). Pembobotan **TF-IDF** di-fit eksklusif pada data latih (`1,885` fitur), dan **SMOTE** diterapkan eksklusif pada matriks TF-IDF data latih (`1,443 -> 3,237` sampel, `+1,794` sintetis).

Keempat skenario eksperimen diuji pada `361` data uji yang identik. Skenario terbaik menurut metrik utama **Macro F1-score** adalah **Naive Bayes dengan SMOTE (`0.4748`)**, meningkat `+12.65` poin persentase dibanding Naive Bayes tanpa SMOTE (`0.3483`), sedangkan **SVM dengan SMOTE** memperoleh Macro F1-score `0.4444` (`+2.37 pp` dibanding SVM tanpa SMOTE `0.4206`). Seluruh **35 automated tests** (`unittest`) lulus (`OK`).

---

## 2. Pre-Training Audit Results

Audit pra-pelatihan lengkap terdokumentasi pada [PHASE_4_PRETRAINING_AUDIT.md](file:///c:/Tugas/Semester%207/Seminar%20Proposal/Projek/new/docs/reports/PHASE_4_PRETRAINING_AUDIT.md):
- Tidak ditemukan cacat material pada pipeline Phase 3 maupun file InSet Lexicon.
- Dikonfirmasi bahwa `clean_text` menghapus tanda baca sebelum Phase 3, sehingga batas negasi pada `normalized_text` aktual bergantung pada konjungsi kontras (`tapi`, `tetapi`, `namun`, `melainkan`, `sedangkan`, `padahal`) dan `negation_window = 2`.
- Dikonfirmasi bahwa pencocokan token unigram tidak mencocokkan `238` entri multi-kata positif dan `500` entri multi-kata negatif InSet sebagai frasa gabungan.

---

## 3. InSet Count Reconciliation and Overlap Policy Verification

- **Upstream `fajri91/InSet` (commit `9cb9d2971c575d64f4f0ed13c35048095f072a5b`):** `3,609` entri positif & `6,609` entri negatif.
- **Lokal (`positive_lexicon.csv` & `negative_lexicon.csv`):** `3,607` positif (`-2` duplikat *case-insensitive*: `'karena Allah'`, `'hamba Allah'`) & `6,606` negatif (`-3` duplikat *case-insensitive* dengan retensi bobot pertama: `'gila': -4`, `'iri': -4`, `'anda': -1`).
- **Overlap lintas file:** `1,142` kata muncul di kedua file; `3,607 + 6,606 - 1,142 = 9,071` entri unik gabungan.
- **Kebijakan `sum_weights`:** Terverifikasi menjumlahkan `weight_pos + weight_neg` tanpa *double counting* atau *silent overwriting* dan dicatat sebagai pilihan teknis implementasi (bukan aturan resmi InSet).

---

## 4. Empty-Text Exclusion Report

Dari `1,809` baris `final_preprocessed_dataset.csv`, `5` baris ber-`final_text` kosong dikecualikan hanya untuk pemodelan (`modeling_data_audit.json`):
- Indeks `525` (`"sudah lebih baik dari sebelumnya"`, `Positif`, `1.0`) — habis oleh NLTK stopwords.
- Indeks `1328` (`"👎👎👎..."`, `Netral`, `0.0`) — kosong sejak Phase 2 cleaning.
- Indeks `1345` (`"Baik"`, `Positif`, `2.0`) — habis oleh NLTK stopwords.
- Indeks `1348` (`"' ' ' '"`, `Netral`, `0.0`) — kosong sejak Phase 2 cleaning.
- Indeks `1490` (`"Sudah lebih baik"`, `Positif`, `4.0`) — habis oleh NLTK stopwords.

Seluruh `38` ulasan non-kosong tanpa kecocokan leksikon tetap dipertahankan sebagai `Netral`.

---

## 5. Final Modeling Dataset Statistics

- **File:** `data/processed/modeling_dataset.csv` (`SHA-256: 0dc238c5669b49ca3377eacfb20585fc49a1d45b5a2ac9273c08cbc0641b530f`)
- **Total baris:** `1,804` (`reconciliation_valid: true`)
- **Distribusi sentimen sebelum eksklusi (`1,809`):** `Negatif = 1,349`, `Positif = 360`, `Netral = 100`
- **Distribusi sentimen sesudah eksklusi (`1,804`):** `Negatif = 1,349`, `Positif = 357`, `Netral = 98`

---

## 6. Train-Test Split Statistics

- **Metode:** Stratified split `80:20` (`random_state=42`) berdasarkan `sentiment_label`
- **Data Latih (`train_dataset.csv`):** `1,443` baris — `Negatif: 1,079`, `Netral: 78`, `Positif: 286`
- **Data Uji (`test_dataset.csv`):** `361` baris — `Negatif: 270`, `Netral: 20`, `Positif: 71`
- **Overlap `review_id`:** `0` | **Overlap `content` asli:** `0`
- **Audit `final_text` lintas subset:** `37` baris uji memiliki `final_text` identik dengan baris latih (`24` teks unik, mis. `"error"`, `"bagus"`, `"aplikasi error"`) karena ulasan asli yang berbeda menyusut setelah stopword removal dan stemming.

---

## 7. TF-IDF Configuration and Feature Dimensions

- **Konfigurasi (Baseline Usulan):** `TfidfVectorizer(ngram_range=(1, 1), max_features=None, min_df=1, sublinear_tf=False, token_pattern=r"(?u)\b\w+\b")`, di-fit **eksklusif** pada `train_dataset.csv` kolom `final_text` saja.
- **Ukuran Kosakata:** `1,885` term
- **Dimensi Matriks Latih:** `(1443, 1885)` (`10,356` entri non-nol, density `0.003807`, `0` vektor nol)
- **Dimensi Matriks Uji:** `(361, 1885)` (`2,194` entri non-nol, density `0.003224`, `4` vektor nol karena seluruh kata uji bersifat OOV terhadap kosakata latih)

---

## 8. SMOTE Class Distribution Before and After Resampling

Diterapkan **eksklusif** pada matriks TF-IDF data latih (`sampling_strategy='auto'`, `k_neighbors=5`, `random_state=42`):
- **Sebelum SMOTE (`1,443`):** `Negatif = 1,079`, `Netral = 78`, `Positif = 286`
- **Sesudah SMOTE (`3,237`):** `Negatif = 1,079`, `Netral = 1,079`, `Positif = 1,079`
- **Data Uji:** Tidak disentuh (`361` sampel asli).

---

## 9. Synthetic Sample Counts

- `Negatif`: `+0`
- `Netral`: `+1,001`
- `Positif`: `+793`
- **Total sampel sintetis:** **`+1,794`**

---

## 10. Model Hyperparameters

Baseline usulan (identik untuk pasangan tanpa/dengan SMOTE; `scikit-learn 1.6.1`, `imbalanced-learn 0.14.2`):
- **Naive Bayes (`nb_no_smote`, `nb_smote`):** `MultinomialNB(alpha=1.0)`
- **SVM (`svm_no_smote`, `svm_smote`):** `SVC(kernel='linear', C=1.0, random_state=42)`

---

## 11. Results of All Four Scenarios

Evaluasi pada **`361` data uji yang identik** (`zero_division=0.0`, terhadap label referensi InSet Lexicon):

| Skenario | Accuracy | Macro Precision | Macro Recall | **Macro F1-Score** | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `nb_no_smote` — Naive Bayes (Tanpa SMOTE) | `0.7673` | `0.5876` | `0.3662` | `0.3483` | `0.6825` |
| `nb_smote` — **Naive Bayes (Dengan SMOTE)** | `0.6731` | `0.4652` | **`0.5001`** | **`0.4748`** | `0.6941` |
| `svm_no_smote` — SVM (Tanpa SMOTE) | **`0.7839`** | `0.4980` | `0.4151` | `0.4206` | **`0.7301`** |
| `svm_smote` — SVM (Dengan SMOTE) | `0.7119` | `0.4365` | `0.4557` | `0.4444` | `0.7162` |

---

## 12. Classification Reports

- **`nb_no_smote`:** Negatif (`P=0.7627, R=1.0000, F1=0.8654, sup=270`), Netral (`P=0.0000, R=0.0000, F1=0.0000, sup=20`), Positif (`P=1.0000, R=0.0986, F1=0.1795, sup=71`).
- **`nb_smote`:** Negatif (`P=0.8541, R=0.7370, F1=0.7913, sup=270`), Netral (`P=0.1290, R=0.2000, F1=0.1569, sup=20`), Positif (`P=0.4124, R=0.5634, F1=0.4762, sup=71`).
- **`svm_no_smote`:** Negatif (`P=0.7904, R=0.9778, F1=0.8742, sup=270`), Netral (`P=0.0000, R=0.0000, F1=0.0000, sup=20`), Positif (`P=0.7037, R=0.2676, F1=0.3878, sup=71`).
- **`svm_smote`:** Negatif (`P=0.8444, R=0.8037, F1=0.8235, sup=270`), Netral (`P=0.0000, R=0.0000, F1=0.0000, sup=20`), Positif (`P=0.4651, R=0.5634, F1=0.5096, sup=71`).

---

## 13. Confusion Matrices

Urutan label baris (aktual/referensi) dan kolom (prediksi): **`[Negatif, Netral, Positif]`** (total `361`):
- **`nb_no_smote`:** `[[270, 0, 0], [20, 0, 0], [64, 0, 7]]`
- **`nb_smote`:** `[[199, 20, 51], [10, 4, 6], [24, 7, 40]]`
- **`svm_no_smote`:** `[[264, 0, 6], [18, 0, 2], [52, 0, 19]]`
- **`svm_smote`:** `[[217, 15, 38], [12, 0, 8], [28, 3, 40]]`

---

## 14. Macro F1-Score Comparison

1. **`nb_smote`:** **`0.4748`** *(tertinggi)*
2. **`svm_smote`:** `0.4444`
3. **`svm_no_smote`:** `0.4206`
4. **`nb_no_smote`:** `0.3483`

---

## 15. Per-Class Performance Comparison

- Tanpa SMOTE, kedua algoritma gagal mengenali kelas minoritas terkecil `Netral` (`Recall = 0.0000`, `F1 = 0.0000`) dan memiliki recall rendah pada `Positif` (`0.0986` NB; `0.2676` SVM).
- Dengan SMOTE, recall `Positif` meningkat tajam pada kedua model (`0.5634` pada NB+SMOTE dan SVM+SMOTE), sementara `Netral` mulai terdeteksi pada `nb_smote` (`Recall = 0.2000`, `F1 = 0.1569`), namun pada `svm_smote` seluruh 18 prediksi `Netral` justru keliru memprediksi kelas `Negatif`/`Positif` (`Recall = 0.0000`).

---

## 16. SMOTE Impact Analysis

| Perbandingan | Delta Accuracy (pp) | Delta Macro Prec (pp) | Delta Macro Recall (pp) | Delta Macro F1 (pp) |
| :--- | :---: | :---: | :---: | :---: |
| **NB tanpa vs dengan SMOTE** | `-9.42` | `-12.24` | `+13.39` | **`+12.65`** |
| **SVM tanpa vs dengan SMOTE** | `-7.20` | `-6.15` | `+4.06` | **`+2.37`** |
| **NB vs SVM (Tanpa SMOTE)** | `+1.66` | `-8.95` | `+4.89` | `+7.24` |
| **NB vs SVM (Dengan SMOTE)** | `+3.88` | `-2.87` | `-4.44` | `-3.04` |

SMOTE menurunkan *Accuracy* secara absolut karena berkurangnya bias prediksi ke kelas mayoritas `Negatif`, namun secara konsisten **meningkatkan Macro Recall dan Macro F1-score** pada kedua algoritma.

---

## 17. Training and Prediction Execution Times

- **Split 80:20:** `0.0876s` | **TF-IDF:** `0.0252s` | **SMOTE:** `0.0062s` | **Evaluasi:** `0.0160s`
- **Training & Prediksi:**
  - `nb_no_smote`: train `0.0020s`, predict `0.0002s`
  - `nb_smote`: train `0.0036s`, predict `0.0001s`
  - `svm_no_smote`: train `0.0843s`, predict `0.0133s`
  - `svm_smote`: train `0.3645s`, predict `0.0269s`
- **Total waktu eksperimen lengkap:** **`0.8087s`**

---

## 18. Best-Performing Scenario

**`Naive Bayes (Dengan SMOTE)` (`nb_smote`)** adalah skenario terbaik tunggal berdasarkan **Macro F1-score = `0.4748`** (`is_tie: false`). *(Catatan: tidak diklaim signifikansi statistik tanpa uji hipotesis statistik.)*

---

## 19. Generated Artifacts and Checksums

- `data/processed/modeling_dataset.csv` (`SHA-256: 0dc238c5669b49ca3377eacfb20585fc49a1d45b5a2ac9273c08cbc0641b530f`)
- `data/processed/train_dataset.csv` (`SHA-256: 61d70515d1dc0f7f59897054e875386de92ca739914749a113b1f2227bf48538`)
- `data/processed/test_dataset.csv` (`SHA-256: 13ed1ca213d9765bc6d7f55d0fcabbec0770420d532d31ac71a358e728945e83`)
- `artifacts/models/tfidf_vectorizer.joblib` (`SHA-256: 79d18170af2a26239673c8998ea6b0e7356992b8be4ed8da1e59f51a839920a8`)
- Model `.joblib`: `nb_no_smote` (`f93a6508...`), `nb_smote` (`86e43d1b...`), `svm_no_smote` (`b265d432...`), `svm_smote` (`5e9ee0ed...`)
- Laporan JSON & CSV: `modeling_data_audit.json`, `split_manifest.json`, `tfidf_metadata.json`, `smote_report.json`, `evaluation_comparison.json`, `experiment_config.json`, `experiment_summary.json`, 4x `classification_report_*.json`, 4x `confusion_matrix_*.json`, 4x `predictions_*.csv`, serta salinan run di `artifacts/runs/run_20261205_093449_7a2128/`.

---

## 20. UI Implementation Summary

- **`src/ui/pages/training_experiment.py`:** Ringkasan kelayakan input, konfigurasi tetap, aksi jalankan/jalankan ulang dengan konfirmasi, progres langsung 11 tahap, serta tab inspeksi **Pembagian Data**, **TF-IDF**, **SMOTE**, dan **Pelatihan 4 Model**.
- **`src/ui/pages/evaluation_comparison.py`:** Perbandingan utama 4 skenario, detail *classification report* & *confusion matrix heatmap*, dampak SMOTE dalam poin persentase, inspeksi prediksi (filter kesalahan + paginasi), serta unduhan lengkap tanpa melatih ulang.
- **`src/ui/pages/overview.py`:** Terintegrasi menampilkan status `7/7` artifact tersedia, skenario terbaik (`nb_smote`), dan tabel ringkasan metrik 4 skenario.

---

## 21. Live Training Progress Implementation

Menggunakan callback `ProgressEvent` dari `src/models/trainer.py` yang memperbarui `st.progress` dan tabel status 11 tahap (`Menunggu`, `Sedang diproses`, `Selesai`, `Gagal`) lengkap dengan waktu eksekusi aktual (*wall-clock seconds*, tanpa simulasi *sleep*).

---

## 22. Commands Executed

```powershell
python -c "from src.models.trainer import run_all_experiments; run_all_experiments()"
python -m compileall app.py src tests
python -m unittest discover -s tests -v
```

---

## 23. Actual Automated Test Results

- `python -m compileall app.py src tests` $\rightarrow$ exit code `0`.
- `python -m unittest discover -s tests -v` $\rightarrow$ **35 tests ran in `4.044s` — `OK` (35 passed, 0 failed)**, termasuk rendering seluruh 8 halaman Streamlit via `AppTest` dengan artifact Phase 4 aktif.

---

## 24. Research Limitations

1. Evaluasi mengukur kesesuaian terhadap label referensi **InSet Lexicon** (bukan *ground truth* anotator manusia).
2. Kelas minoritas `Netral` hanya memiliki `78` sampel latih dan `20` sampel uji, serta `38` di antaranya merupakan ulasan tanpa kecocokan leksikon sehingga sangat sulit diprediksi oleh model berbasis kosakata.
3. Terdapat `4` vektor uji ber-nilai nol karena seluruh tokennya OOV terhadap kosakata latih (`1,885` fitur).
4. Tidak dilakukan uji signifikansi statistik formal (seperti uji McNemar) terhadap selisih performa.

---

## 25. Phase 4 Acceptance Checklist

- [x] Pre-training audit selesai (`PHASE_4_PRETRAINING_AUDIT.md`).
- [x] Eksklusi 5 teks kosong terdokumentasi (`modeling_dataset.csv`: `1,804`).
- [x] Stratified split 80:20 (`1,443` train / `361` test, `random_state=42`).
- [x] TF-IDF di-fit hanya pada data latih (`1,885` fitur).
- [x] SMOTE diterapkan hanya pada TF-IDF data latih (`+1,794` sampel sintetis).
- [x] 4 skenario dilatih dan diuji pada data uji yang sama.
- [x] Evaluasi lengkap, confusion matrix, dan perbandingan dampak SMOTE terhitung & tereconciliasi.
- [x] Halaman Training & Experiment, Evaluation & Comparison, dan Dashboard Overview berfungsi dengan progres langsung & artifact persisten.
- [x] Seluruh 35 automated tests lulus (`OK`).
- [x] Tidak ada implementasi Phase 5 yang dilakukan.

---

## 26. Phase 5 Readiness Assessment

**SIAP (Ready for Phase 5).** Seluruh artifact model, split, TF-IDF, SMOTE, prediksi, confusion matrix, dan perbandingan metrik sudah tersedia secara persisten dan tervalidasi untuk pembuatan modul `src/visualization/` dan finalisasi halaman **Visualization** serta **Dashboard Overview** pada Phase 5.
