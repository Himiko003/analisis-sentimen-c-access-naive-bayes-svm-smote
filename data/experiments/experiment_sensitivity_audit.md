# Audit Sensitivitas Tambahan — 22 Overlapping Preprocessed Texts

> **Catatan Metodologis:** Dokumen ini merupakan **analisis sensitivitas tambahan (READ-ONLY)** dan **bukan** pengganti hasil penelitian utama. Hasil utama tetap mengacu pada evaluasi full stratified test set (337 sampel).

## 1. Daftar 22 Overlapping Preprocessed Texts (Train vs Test)
Ke-22 string berikut memiliki `review_id` berbeda (teks mentah `content` berbeda, misal perbedaan huruf kapital, tanda baca, atau stopword), namun menghasilkan `preprocessed_text` yang identik setelah cleaning & normalisasi:

| No | `preprocessed_text` | Jml Train | Jml Test | Label | Contoh Original (Train) | Contoh Original (Test) | Karakteristik |
|---:|---|---:|---:|---|---|---|---|
| 1 | `aplikasinya error` | 1 | 1 | negatif | hari ini aplikasinya error | Aplikasinya sering error | Teks sangat pendek / ekspresi generik |
| 2 | `bagus` | 4 | 1 | positif | bagus | Bagus | Teks sangat pendek / ekspresi generik |
| 3 | `baik` | 3 | 1 | positif | Sudah lebih baik | sudah lebih baik dari sebelumnya | Teks sangat pendek / ekspresi generik |
| 4 | `error` | 6 | 4 | negatif | Aplikasi nya errorr | Sering error, | Teks sangat pendek / ekspresi generik |
| 5 | `error terus` | 2 | 3 | negatif | error teruuusssss | error terus | Teks sangat pendek / ekspresi generik |
| 6 | `jadwal tidak sesuai` | 1 | 1 | negatif | 👎 jadwal GK sesuai..... | jadwal tidak sesuai | Frasa keluhan/pujian berulang semantik |
| 7 | `kacau` | 1 | 1 | negatif | aplikasi kacauuu | kacau | Teks sangat pendek / ekspresi generik |
| 8 | `lambat` | 6 | 2 | negatif | Makin lelet | Lemoott app nya | Teks sangat pendek / ekspresi generik |
| 9 | `mantap` | 3 | 1 | positif | Mantap | Mantap☕. | Teks sangat pendek / ekspresi generik |
| 10 | `ok` | 1 | 1 | positif | ok | Ok | Teks sangat pendek / ekspresi generik |
| 11 | `rusak` | 1 | 1 | negatif | Aplikasi rusak | apk rusak | Teks sangat pendek / ekspresi generik |
| 12 | `sampah` | 2 | 3 | negatif | Sampah | sampah | Teks sangat pendek / ekspresi generik |
| 13 | `sangat berguna` | 1 | 1 | positif | aplikasi yang sangat berguna | sangat berguna | Teks sangat pendek / ekspresi generik |
| 14 | `sangat membantu perjalanan` | 1 | 1 | positif | aplikasi yang sangat membantuuu, untuk perjal... | sangat membantu untuk perjalanan | Frasa keluhan/pujian berulang semantik |
| 15 | `tidak bisa di buka` | 3 | 1 | negatif | g bs di buka ! | Tidak bisa di buka aplikasi nya | Frasa keluhan/pujian berulang semantik |
| 16 | `tidak bisa dibuka` | 5 | 2 | negatif | Ga bisa dibuka | Gk bisa dibuka | Frasa keluhan/pujian berulang semantik |
| 17 | `tidak bisa digunakan` | 2 | 1 | negatif | Tidak bisa digunakan | Sering ga bisa digunakan | Frasa keluhan/pujian berulang semantik |
| 18 | `tidak bisa dipakai` | 1 | 1 | negatif | Aplikasi gak bisa dipakai | Tidak bisa dipakai saat diperlukan | Frasa keluhan/pujian berulang semantik |
| 19 | `tidak bisa dipake` | 2 | 1 | negatif | Aplikasi ga bisa dipake... | apk tdk bisa dipake.... | Frasa keluhan/pujian berulang semantik |
| 20 | `tidak bisa kebuka` | 1 | 1 | negatif | Aplikasi nya TDK bisa kebuka | Ga bisa kebuka | Frasa keluhan/pujian berulang semantik |
| 21 | `tidak jelas` | 5 | 3 | negatif | Gak jelas | Ini aplikasi apa ? Gak jelas | Teks sangat pendek / ekspresi generik |
| 22 | `tolol` | 4 | 1 | negatif | apk tolol | App tolol | Teks sangat pendek / ekspresi generik |

## 2. Analisis Sampel Test yang Terdampak
- **Jumlah Test Samples Terdampak:** **33** dari 337 sampel test (9.79%).
- **Distribusi Label Aktual Terdampak:** `negatif`: **27**, `positif`: **6**, `netral`: **0**.
- **Distribusi Subset Non-Overlap (304 sampel):** `negatif`: **224**, `positif`: **72**, `netral`: **8**.
- **Penting:** **0 sampel kelas `netral`** masuk ke kelompok overlap ini — seluruh 8 sampel uji kelas Netral berada di subset non-overlap!

| Model | Benar (dari 33) | Salah (dari 33) | Akurasi pada Subset Terdampak | Distribusi Prediksi |
|---|---:|---:|---:|---|
| Naive Bayes (Tanpa SMOTE) | 33 | 0 | 100.00% | {'negatif': 27, 'positif': 6} |
| Naive Bayes + SMOTE | 29 | 4 | 87.88% | {'negatif': 23, 'positif': 6, 'netral': 4} |
| SVM (LinearSVC) (Tanpa SMOTE) | 33 | 0 | 100.00% | {'negatif': 27, 'positif': 6} |
| SVM (LinearSVC) + SMOTE | 33 | 0 | 100.00% | {'negatif': 27, 'positif': 6} |

## 3. Sensitivity Analysis (Evaluasi pada 304 Sampel Test Non-Overlap)

| Model | Accuracy (Utama → Sens.) | Prec. Macro (Utama → Sens.) | Rec. Macro (Utama → Sens.) | F1 Macro (Utama → Sens.) | F1 Weighted (Utama → Sens.) |
|---|---:|---:|---:|---:|---:|
| Naive Bayes (Tanpa SMOTE) | 84.87% → **83.22%** | 61.04% → **60.48%** | 48.29% → **46.76%** | 50.91% → **49.07%** | 81.95% → **79.75%** |
| Naive Bayes + SMOTE | 82.79% → **82.24%** | 62.09% → **61.79%** | 60.44% → **59.69%** | 59.17% → **58.84%** | 84.48% → **83.49%** |
| SVM (LinearSVC) (Tanpa SMOTE) | 88.43% → **87.17%** | 61.05% → **60.42%** | 54.01% → **52.94%** | 56.24% → **55.14%** | 86.65% → **85.14%** |
| SVM (LinearSVC) + SMOTE | 89.61% → **88.49%** | 75.80% → **75.02%** | 61.52% → **60.70%** | 64.75% → **63.93%** | 88.77% → **87.55%** |

## 4. Dampak terhadap Ranking Model
- **Ranking berdasarkan Accuracy:** **TIDAK BERUBAH**
  - Utama: SVM (LinearSVC) + SMOTE (89.61%) > SVM (LinearSVC) (Tanpa SMOTE) (88.43%) > Naive Bayes (Tanpa SMOTE) (84.87%) > Naive Bayes + SMOTE (82.79%)
  - Sensitivitas (Non-Overlap): SVM (LinearSVC) + SMOTE (88.49%) > SVM (LinearSVC) (Tanpa SMOTE) (87.17%) > Naive Bayes (Tanpa SMOTE) (83.22%) > Naive Bayes + SMOTE (82.24%)
- **Ranking berdasarkan F1 Macro:** **TIDAK BERUBAH**
  - Utama: SVM (LinearSVC) + SMOTE (64.75%) > Naive Bayes + SMOTE (59.17%) > SVM (LinearSVC) (Tanpa SMOTE) (56.24%) > Naive Bayes (Tanpa SMOTE) (50.91%)
  - Sensitivitas (Non-Overlap): SVM (LinearSVC) + SMOTE (63.93%) > Naive Bayes + SMOTE (58.84%) > SVM (LinearSVC) (Tanpa SMOTE) (55.14%) > Naive Bayes (Tanpa SMOTE) (49.07%)
- **Ranking berdasarkan F1 Weighted:** **TIDAK BERUBAH**
  - Utama: SVM (LinearSVC) + SMOTE (88.77%) > SVM (LinearSVC) (Tanpa SMOTE) (86.65%) > Naive Bayes + SMOTE (84.48%) > Naive Bayes (Tanpa SMOTE) (81.95%)
  - Sensitivitas (Non-Overlap): SVM (LinearSVC) + SMOTE (87.55%) > SVM (LinearSVC) (Tanpa SMOTE) (85.14%) > Naive Bayes + SMOTE (83.49%) > Naive Bayes (Tanpa SMOTE) (79.75%)

## 5. Keterbatasan Kelas Netral (Support = 8)
- Karena **0 sampel Netral** terdapat pada 33 sampel overlap, seluruh 8 sampel uji kelas Netral tetap utuh pada subset non-overlap.
- Nilai Precision/Recall/F1 kelas Netral sangat sensitif karena 1 sampel mewakili 12,50% Recall; hal ini menjadi keterbatasan dataset yang harus dijelaskan dalam pembahasan Bab 4.

## 6. Penjelasan Error Command Exit Code 1 pada Audit Sebelumnya
- **Error yang terjadi:** `SyntaxError: unterminated string literal` saat menjalankan `python -c "..."` di PowerShell akibat konflik parsing tanda kutip ganda pada `spec["name"]`.
- **Dampak terhadap artifact/hasil:** **Tidak ada.** Error terjadi pada tahap parsing sintaks sebelum Python mengeksekusi baris apa pun.
- **Mengapa audit berikutnya berhasil:** Logika audit dipindahkan ke file Python terpisah (`scratch/audit_experiments.py`) sehingga tidak terkena *shell quote escaping*, dan berjalan sukses dengan exit code 0 (`ALL_ARTIFACT_AND_PREDICTION_CHECKS_PASSED`).

## 7. Kesimpulan & Rekomendasi Metodologis
- **Kesimpulan:** Ke-22 string `preprocessed_text` yang muncul di train dan test mayoritas merupakan ekspresi pendek/generik ulasan aplikasi (`bagus`, `ok`, `mantap`, `error`, `lambat`, `sangat membantu`, `tidak bisa digunakan`) dari pengguna berbeda dengan penulisan mentah berbeda. Sensitivity analysis membuktikan bahwa keberadaan sampel test tersebut tidak memengaruhi kelas Netral (0 sampel Netral terdampak) dan **SVM (`LinearSVC`) + SMOTE** tetap unggul konsisten di posisi #1 pada seluruh metrik utama.
- **Rekomendasi Metodologis:** Pertahankan hasil eksperimen utama (full test set 337 sampel) karena deduplikasi pada teks mentah (`content`) dan representasi ulang frasa umum (`bagus`, `error`) pada pengguna yang berbeda merupakan karakteristik alami korpus ulasan aplikasi nyata; sertakan hasil sensitivity analysis ini sebagai bukti pendukung ketahanan (*robustness*) model pada Bab 4.