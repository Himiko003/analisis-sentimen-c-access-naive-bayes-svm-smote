# AGENTS.md — Aturan Pengembangan & Integritas Penelitian

Dokumen ini menjadi panduan wajib bagi seluruh pengembang dan AI agent yang bekerja pada repository penelitian skripsi:
**"Analisis Sentimen Ulasan Pengguna Aplikasi C-Access Menggunakan Algoritma Naive Bayes dan Support Vector Machine dengan SMOTE"**.

---

## 1. Prinsip Utama & Integritas Penelitian (Research Integrity)

Seluruh kode, eksperimen, dan antarmuka pengguna **WAJIB** mematuhi aturan berikut tanpa pengecualian:

1. **Dilarang menggunakan rating bintang sebagai label sentimen.** Pelabelan sentimen dilakukan **hanya** menggunakan metode *Lexicon-Based* dengan **InSet Lexicon** (berbasis skor polaritas dan penanganan kata negasi).
2. **Dilarang *data leakage* pada ekstraksi fitur:** Fit `TfidfVectorizer` **hanya** dilakukan pada data latih (`X_train`), lalu diterapkan (`transform`) ke data uji (`X_test`). Jangan pernah melakukan fit TF-IDF pada keseluruhan dataset.
3. **Dilarang *data leakage* pada SMOTE:** SMOTE **hanya** diterapkan pada data latih setelah transformasi TF-IDF dan setelah *stratified train-test splitting* (80:20).
4. **Dilarang menerapkan SMOTE pada data uji (`X_test`, `y_test`).**
5. **Kesetaraan data uji:** Seluruh empat skenario eksperimen (Naive Bayes tanpa SMOTE, Naive Bayes dengan SMOTE, SVM tanpa SMOTE, SVM dengan SMOTE) **wajib** dievaluasi menggunakan data uji yang identik.
6. **Kejujuran label evaluasi:** Label hasil *Lexicon-Based* harus disebut sebagai **label referensi evaluasi** (*lexicon-based reference labels*), bukan diklaim sebagai *ground truth* yang telah divalidasi oleh anotator manusia.
7. **Dilarang memalsukan data atau hasil:** Jangan pernah membuat hasil eksperimen, distribusi label, metrik evaluasi, atau *confusion matrix* dummy/palsu yang menyerupai hasil aktual. Gunakan *empty state* yang eksplisit apabila suatu tahapan belum dijalankan.
8. **Pelacakan jumlah data (*Data Lineage*):** Setiap tahapan wajib mencatat jumlah data masuk, jumlah data dikeluarkan (beserta alasannya), dan jumlah data keluar.
9. **Transparansi keterbatasan:** Dokumentasikan keterbatasan pelabelan otomatis berbasis leksikon, termasuk penanganan ulasan berskor nol (`S(d) == 0` -> **Netral** sesuai proposal terbaru, tanpa mengecualikan ulasan yang tidak memiliki kecocokan leksikon; cakupan leksikon dicatat terpisah untuk transparansi) dan kata-kata di luar kosakata leksikon (OOV).
10. **Keputusan metodologi final (Proposal Terbaru):** Proposal skripsi terbaru merupakan rujukan utama dan otoritatif. Konflik Phase 1.1 telah diputuskan oleh peneliti: (a) **menggunakan stemming Sastrawi** pada preprocessing lanjutan (Phase 3), dan (b) **mengklasifikasikan ulasan berskor nol (`S(d) == 0`) sebagai Netral**. Parameter model yang belum ditetapkan dalam proposal tetap ditandai sebagai **usulan awal** (*proposed default*).
11. **Perlindungan dataset asli:** Jangan pernah menghapus, menimpa, atau memodifikasi file dataset mentah asli. Simpan hasil proses pada direktori `data/interim/` atau `data/processed/`.

---

## 2. Konvensi Arsitektur & Kode

- **Modular Architecture (*Separation of Concerns*):**
  - `app.py` dan modul `src/ui/pages/` hanya bertugas mengatur navigasi, tata letak UI, dan memanggil layanan/modul di `src/`.
  - **Dilarang** menaruh *business logic* (crawling, preprocessing, labeling, TF-IDF, SMOTE, training, evaluasi) di `app.py` atau file halaman Streamlit.
- **Konvensi Python:**
  - Gunakan Python 3.10+ dengan *type hints* yang jelas pada fungsi publik.
  - Berikan *docstring* ringkas pada setiap kelas dan fungsi publik.
  - Gunakan `pathlib.Path` dan konfigurasi terpusat dari `src/config/settings.py` (hindari *hardcoded paths*).
  - Gunakan `logging` standar dari `src/config/logging_config.py`, bukan `print()`.
- **UI/UX:**
  - Ikuti `docs/DESIGN_SYSTEM.md` (tema Modern Academic Analytics Dashboard: navy, biru, putih, slate).
  - Hindari emoji berlebihan atau dekorasi yang tidak relevan dengan konteks akademik.
  - Selalu sediakan *empty state* yang informatif saat artifact/hasil tahap penelitian belum tersedia.

---

## 3. Alur Kerja Pengembangan Bertahap

Pengembangan dilakukan bertahap sesuai `docs/IMPLEMENTATION_PLAN.md`:
- **Phase 1:** Foundation & Architecture (selesai terlebih dahulu dan direview).
- **Phase 2:** Data Collection, Validation & Initial Preprocessing.
- **Phase 3:** InSet Lexicon Labeling & Advanced Preprocessing.
- **Phase 4:** TF-IDF, Stratified Split, SMOTE & Model Training (4 Skenario).
- **Phase 5:** Evaluation, Comparison & Visualization.

Setiap perubahan kode harus disertai unit/smoke test di `tests/` dan diverifikasi sebelum melanjutkan ke fase berikutnya.
