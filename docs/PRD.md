# Product Requirements Document (PRD)

## 1. Informasi Proyek

- **Judul Penelitian:** Analisis Sentimen Ulasan Pengguna Aplikasi C-Access Menggunakan Algoritma Naive Bayes dan Support Vector Machine dengan SMOTE
- **Objek Penelitian:** Ulasan pengguna aplikasi **C-Access** (`com.kci.access`) di Google Play Store
- **Periode Penelitian:** Tahun 2024–2026
- **Platform Aplikasi:** Web Dashboard berbasis Python & Streamlit

---

## 2. Tujuan Aplikasi

1. Mendukung seluruh alur kerja penelitian analisis sentimen secara terstruktur, transparan, dan *reproducible*.
2. Menyediakan antarmuka interaktif untuk memantau dan mengeksekusi setiap tahapan metodologi penelitian (dari akuisisi data hingga visualisasi).
3. Membandingkan kinerja algoritma **Naive Bayes** dan **Support Vector Machine (SVM)** **sebelum dan sesudah** penerapan **SMOTE** dengan **Macro F1-score** sebagai metrik perbandingan utama.
4. Menjamin kepatuhan terhadap aturan integritas penelitian (*anti-data-leakage*, *reproducibility*, dan *data lineage logging*).

---

## 3. Ruang Lingkup

### Termasuk dalam Ruang Lingkup
- Manajemen dan validasi dataset ulasan Google Play Store (`com.kci.access`) periode 2024–2026.
- Pemeriksaan nilai kosong (*missing values*) dan duplikasi berdasarkan atribut `content`.
- Preprocessing awal (cleaning, case folding, tokenizing, normalisasi kata tidak baku).
- Pelabelan otomatis berbasis leksikon (*InSet Lexicon*) dengan perhitungan skor polaritas dan penanganan kata negasi (positif, negatif, netral).
- Preprocessing lanjutan (*stopword removal* NLTK dengan mempertahankan kata negasi, serta *stemming* Sastrawi).
- *Stratified train-test split* (80:20), pembobotan TF-IDF, dan SMOTE hanya pada data latih.
- Pelatihan dan evaluasi 4 skenario eksperimen pada data uji yang sama.
- Visualisasi hasil eksperimen dan perbandingan performa model.

### Di Luar Ruang Lingkup
- Pelabelan manual penuh oleh banyak anotator manusia (*crowdsourced human annotation*).
- Model *deep learning* (misalnya IndoBERT/LSTM) di luar Naive Bayes dan SVM.
- Deployment ke layanan cloud publik berskala produksi (fokus utama adalah aplikasi riset lokal/akademik).

---

## 4. Kebutuhan Fungsional

| Kode | Kebutuhan Fungsional | Halaman Terkait |
| :--- | :--- | :--- |
| FR-01 | Menampilkan ringkasan status pipeline penelitian, metrik ringkas (atau *empty state*), dan keterlacakan data per tahap | Dashboard Overview |
| FR-02 | Mengelola dataset awal (~1.888 ulasan), melakukan validasi periode 2024–2026 (~1.881 ulasan), serta memeriksa data kosong & duplikat `content` | Dataset & Crawling |
| FR-03 | Menjalankan dan menampilkan hasil *cleaning*, *case folding*, *tokenizing*, dan normalisasi kata tidak baku | Preprocessing Awal |
| FR-04 | Melakukan pelabelan *InSet Lexicon* (skor > 0 positif, < 0 negatif, == 0 netral) beserta penanganan negasi dan distribusi kelas | Pelabelan Sentimen |
| FR-05 | Menjalankan *stopword removal* NLTK (mempertahankan kata negasi) dan *stemming* Sastrawi | Preprocessing Lanjutan |
| FR-06 | Melakukan *stratified split* 80:20, *fit* TF-IDF pada train set, SMOTE pada train set TF-IDF, dan melatih 4 skenario model | Training & Experiment |
| FR-07 | Mengevaluasi 4 skenario pada data uji yang sama (Accuracy, per-class & Macro/Weighted Precision/Recall/F1-score, Confusion Matrix, distribusi kelas sebelum/sesudah SMOTE, dan waktu eksekusi training) | Evaluation & Comparison |
| FR-08 | Menyajikan grafik perbandingan metrik, distribusi sentimen, efek SMOTE, dan visualisasi kata dominan | Visualization |

---

## 5. Kebutuhan Nonfungsional

1. **Reproducibility:** Setiap eksperimen menyimpan konfigurasi (`random_state`, parameter vectorizer, parameter model, rasio split) dan artifact terkait.
2. **Modularitas:** Logika bisnis dipisahkan dari antarmuka Streamlit (*separation of concerns*).
3. **Transparansi & Kejujuran Ilmiah:** Tidak ada angka evaluasi palsu/dummy; status yang belum dijalankan wajib tampil sebagai *empty state*.
4. **Keterbacaan & Desain Akademik:** Antarmuka bersih, responsif (*desktop-first*), menggunakan palet warna navy/biru/putih/slate yang konsisten.
5. **Keterujian (*Testability*):** Setiap modul inti memiliki pengujian otomatis di direktori `tests/`.
