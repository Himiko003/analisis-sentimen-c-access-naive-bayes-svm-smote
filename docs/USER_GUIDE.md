# Panduan Pengguna (User Guide)

Aplikasi Penelitian Skripsi: **"Analisis Sentimen Ulasan Pengguna Aplikasi C-Access Menggunakan Algoritma Naive Bayes dan Support Vector Machine dengan SMOTE"**.

---

## 1. Instalasi & Persiapan Environment

1. Pastikan **Python 3.10+** terpasang (diverifikasi pada Python `3.13.3`).
2. Buat dan aktifkan virtual environment (disarankan):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Pasang seluruh dependensi:
   ```powershell
   pip install -r requirements.txt
   ```
4. Unduh korpus *stopword* bahasa Indonesia dari **NLTK** (cukup dijalankan sekali):
   ```powershell
   python -m nltk.downloader stopwords
   ```

---

## 2. Menjalankan Aplikasi

Dari direktori utama proyek, jalankan:

```powershell
streamlit run app.py
```

Aplikasi akan terbuka pada peramban di alamat lokal `http://localhost:8501`.

---

## 3. Penjelasan 8 Halaman Dashboard

1. **Dashboard Overview:** Menampilkan ringkasan metrik utama (`1,888` awal, `1,804` layak modeling, Accuracy tertinggi vs Macro F1-score tertinggi), alur seleksi dataset, distribusi sentimen, perbandingan 4 skenario, dampak SMOTE, dan status real-time seluruh tahapan dari `ArtifactManager`.
2. **Dataset & Crawling:** Memuat & memvalidasi `data/raw/raw_dataset.csv` (`read-only`), opsi impor CSV terpisah, opsi *crawling* Google Play (`com.kci.access`) ke file ber-timestamp baru, menjalankan seleksi periode 2024–2026 & deduplikasi `content`, melihat grafik tahun/rating, serta mengunduh `validated_dataset.csv` & `dataset_audit.json`.
3. **Preprocessing Awal:** Menjalankan *cleaning* konservatif, *case folding*, *tokenizing*, dan normalisasi kata tidak baku (`data/lexicon/slang_dict.csv`), memeriksa perbandingan sebelum-sesudah per ulasan, serta mengunduh `initial_preprocessed_dataset.csv` & `initial_preprocessing_report.json`.
4. **Pelabelan Sentimen:** Menghitung skor polaritas **InSet Lexicon** beserta penanganan negasi (`tidak`, `bukan`, `belum`, `jangan`), menampilkan distribusi Positif/Negatif/Netral, diagnostik cakupan leksikon terpisah, rincian skor per token, serta mengunduh `labeled_dataset.csv`, `labeling_report.json`, & `lexicon_manifest.json`.
5. **Preprocessing Lanjutan:** Menjalankan penghapusan *stopword* NLTK + stopword domain (`aplikasi`, `caccess`, `access`, `commuter`, `kci`) dengan melindungi kata negasi, diikuti *stemming* **Sastrawi** sambil mempertahankan skor/label sentimen utuh.
6. **Training & Experiment:** Menampilkan kelayakan dataset (`1,804` baris setelah eksklusi `5` teks kosong), konfigurasi tetap, tombol `"Jalankan Semua Eksperimen"` / `"Jalankan Ulang Semua Eksperimen"` dengan progres langsung 11 tahap, serta tab inspeksi **Pembagian Data**, **TF-IDF**, **SMOTE**, dan **Pelatihan 4 Model**.
7. **Evaluation & Comparison:** Membaca hasil tersimpan tanpa melatih ulang model; menampilkan tabel perbandingan 4 skenario, *classification report* & *confusion matrix* per skenario, dampak SMOTE dalam poin persentase (`pp`), inspeksi prediksi + filter kesalahan, dan unduhan artifact evaluasi.
8. **Visualization:** Menyajikan 6 bagian visualisasi ilmiah inti (Distribusi Sentimen, Distribusi SMOTE, Perbandingan 4 Skenario, Dampak SMOTE, Grid 2x2 Confusion Matrix, dan Interpretasi Hasil) lengkap dengan tombol unduh grafik **PNG**.

---

## 4. Memeriksa Hasil Tersimpan vs Menjalankan Ulang Pipeline

- **Memeriksa Hasil Tersimpan (Tanpa Retraining):** Saat membuka aplikasi, seluruh halaman langsung membaca artifact valid dari `data/` dan `artifacts/`. Anda dapat langsung membuka **Dashboard Overview**, **Evaluation & Comparison**, dan **Visualization** tanpa menjalankan ulang training.
- **Menjalankan Tahap Penelitian:** Setiap halaman memiliki tombol aksi eksplisit. Jika suatu tahap input berubah, halaman hilir akan menampilkan peringatan **Kedaluwarsa (Stale)** hingga dijalankan ulang.

---

## 5. Interpretasi Metrik Evaluasi

- **Accuracy:** Persentase prediksi benar dari seluruh `361` sampel uji. Pada data tidak seimbang, model yang selalu menebak kelas mayoritas (`Negatif`) tetap bisa menghasilkan Accuracy tinggi meski gagal mengenali kelas minoritas (`Netral`).
- **Macro F1-Score (Metrik Utama):** Rata-rata F1-score dari ketiga kelas (`Negatif`, `Netral`, `Positif`) tanpa bobot jumlah sampel, sehingga kegagalan pada kelas minoritas langsung memengaruhi skor.
- **Label Referensi:** Seluruh metrik mengukur kesesuaian prediksi model terhadap label otomatis InSet Lexicon, bukan *ground truth* anotator manusia.

---

## 6. Pemecahan Masalah (Troubleshooting)

- **Error NLTK Stopwords Belum Terpasang:** Jalankan `python -m nltk.downloader stopwords` di terminal lalu muat ulang halaman.
- **Status "Kedaluwarsa (Stale)":** Terjadi jika file dataset atau konfigurasi upstream berubah; klik tombol jalankan pada tahap yang ditandai stale.
- **Port 8501 Terpakai:** Jalankan `streamlit run app.py --server.port 8502`.
