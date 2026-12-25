# Panduan Demonstrasi Skripsi (Demonstration Guide)

Panduan alur presentasi dan demo langsung aplikasi untuk Sidang / Seminar Skripsi tanpa perlu menunggu *retraining* yang lama, namun tetap menunjukkan kemampuan interaktif penuh.

---

## Persiapan Sebelum Presentasi

1. Pastikan artifact eksperimen utama (`run_20261205_093449_7a2128`) sudah tersedia di `data/` dan `artifacts/` (status di **Dashboard Overview** menunjukkan **`7/7 Tahap Tersedia`**).
2. Jalankan aplikasi sebelum sesi dimulai:
   ```powershell
   streamlit run app.py
   ```
3. *(Opsional)* Siapkan satu jendela terminal terpisah untuk menunjukkan uji otomatis (`python -m unittest discover -s tests -v` $\rightarrow$ 38 tests OK).

---

## Urutan Demonstrasi (10 Langkah Terstruktur)

1. **Mulai di `Dashboard Overview`:**
   - Tunjukkan judul penelitian, `run_id` aktif, dan 4 kartu metrik utama (`1,888` asli, `1,804` pemodelan, Accuracy tertinggi `0.7839` oleh SVM Tanpa SMOTE vs Macro F1 tertinggi `0.4748` oleh Naive Bayes Dengan SMOTE).
   - Jelaskan bahwa aplikasi membaca artifact nyata dari disk tanpa angka dummy.
2. **Dataset & Seleksi (`Dataset & Crawling`):**
   - Tunjukkan `raw_dataset.csv` (`1,888` baris) yang bersifat *read-only* dengan SHA-256 terverifikasi.
   - Tunjukkan tabel *data lineage*: `1,888` $\rightarrow$ `-7` di luar periode 2024–2026 (`1,881`) $\rightarrow$ `-72` duplikat eksak `content` (`1,809` valid).
   - Tekankan bahwa kolom `score` (rating bintang) hanya metadata dan **tidak** digunakan sebagai label sentimen.
3. **Preprocessing Awal (`Preprocessing Awal`):**
   - Pilih satu ulasan pada menu inspeksi perbandingan sebelum-sesudah untuk memperlihatkan *cleaning*, *case folding*, *tokenizing*, dan normalisasi kata tidak baku (`93` entri `slang_dict.csv`), dengan tetap mempertahankan kata negasi (`tidak`, `bukan`, `belum`, `jangan`).
4. **Pelabelan InSet Lexicon (`Pelabelan Sentimen`):**
   - Tunjukkan distribusi sentimen pada `1,809` ulasan (`Positif = 360 / 19.90%`, `Negatif = 1,349 / 74.57%`, `Netral = 100 / 5.53%`) dan cakupan leksikon (`97.79%`).
   - Pilih satu ulasan yang memiliki kata negasi untuk menunjukkan tabel kontribusi polaritas per token (`S(d)`).
5. **Preprocessing Lanjutan (`Preprocessing Lanjutan`):**
   - Tunjukkan penghapusan stopword NLTK (`757`) + domain (`aplikasi`, `caccess`, `access`, `commuter`, `kci`) dengan tetap melindungi kata negasi, serta *stemming* Sastrawi (`v1.0.1`).
   - Tunjukkan bahwa label sentimen tetap 100% identik, dan tunjukkan peringatan `5` ulasan ber-`final_text` kosong (`empty_text_flag=True`).
6. **Train-Test Split & TF-IDF (`Training & Experiment`):**
   - Buka tab **Pembagian Data (80:20)** $\rightarrow$ tunjukkan `1,443` data latih dan `361` data uji yang terpisah bersih (`0` overlap ID/content).
   - Buka tab **TF-IDF** $\rightarrow$ jelaskan bahwa TF-IDF di-fit **hanya pada data latih** (`1,885` fitur) dan tunjukkan inspeksi bobot TF-IDF untuk satu ulasan uji.
7. **SMOTE (`Training & Experiment` $\rightarrow$ Tab `SMOTE`):**
   - Tunjukkan kelas latih berubah dari `Negatif=1,079 | Netral=78 | Positif=286` (`1,443`) menjadi seimbang `1,079 | 1,079 | 1,079` (`3,237`, `+1,794` sampel sintetis), sedangkan `361` data uji **tidak disentuh**.
8. **Empat Skenario Model (`Training & Experiment` $\rightarrow$ Tab `Pelatihan 4 Model`):**
   - Tunjukkan konfigurasi identik untuk pasangan tanpa/dengan SMOTE (`MultinomialNB alpha=1.0`, `SVC linear C=1.0`), durasi pelatihan aktual, dan simpanan model `.joblib`.
   - *(Catatan: tidak perlu menekan tombol `"Jalankan Ulang Semua Eksperimen"` saat demo kecuali ingin memperlihatkan progres langsung 11 tahap).*
9. **Evaluasi & Perbandingan (`Evaluation & Comparison`):**
   - Tunjukkan tabel perbandingan 4 skenario, pilih beberapa skenario pada dropdown untuk melihat *classification report* dan *confusion matrix*, serta gunakan filter `"Hanya Prediksi Salah"` pada inspeksi prediksi uji.
10. **Visualisasi & Temuan Utama (`Visualization`):**
    - Tampilkan keenam bagian visualisasi (Distribusi Sentimen, SMOTE, Perbandingan 4 Skenario, Dampak SMOTE, Grid 2x2 Confusion Matrix, dan Interpretasi Hasil).
    - Simpulkan temuan utama: tanpa SMOTE, *Accuracy* tinggi (`0.7839` SVM, `0.7673` NB) karena bias ke kelas mayoritas `Negatif` (`Recall Netral = 0.0000`). Dengan SMOTE, **Macro F1-score meningkat pada kedua algoritma** (`+12.65 pp` menjadi `0.4748` pada Naive Bayes; `+2.37 pp` menjadi `0.4444` pada SVM), menjadikan **Naive Bayes dengan SMOTE** skenario terbaik menurut metrik utama.
