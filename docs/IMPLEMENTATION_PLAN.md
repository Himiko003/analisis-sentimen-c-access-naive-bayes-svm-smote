# Implementation Plan (Roadmap Bertahap)

Dokumen ini menjabarkan rencana implementasi bertahap dari fondasi hingga evaluasi dan visualisasi lengkap.

---

## Phase 1 — Foundation & Architecture (Saat Ini)

**Tujuan:** Membangun kerangka kerja modular, dokumentasi, konfigurasi, desain sistem UI, dan aplikasi Streamlit yang dapat dijalankan dengan *empty state* jujur.

**Deliverables:**
- Dokumentasi lengkap (`AGENTS.md`, `README.md`, `docs/*.md`).
- Struktur folder modular (`src/`, `data/`, `artifacts/`, `tests/`).
- Konfigurasi terpusat (`src/config/settings.py`, `logging_config.py`, `.streamlit/config.toml`).
- `src/artifacts/manager.py` untuk inspeksi status artifact tanpa data palsu.
- Design system & komponen UI dasar (`src/ui/theme.py`, `components.py`, `navigation.py`).
- `app.py` dan 8 halaman skeleton dengan *empty state*.
- `requirements.txt`, `.gitignore`, dan smoke tests di `tests/test_foundation.py`.

**Acceptance Criteria:**
- Seluruh import modul berjalan tanpa error.
- Aplikasi Streamlit berjalan dengan 8 halaman dapat dinavigasi tanpa error.
- Tidak ada metrik/hasil penelitian palsu.
- Automated smoke test lulus 100%.

---

## Phase 2 — Data Collection, Validation & Initial Preprocessing (Selesai)

**Tujuan:** Mengimplementasikan akuisisi data, validasi dataset, dan preprocessing awal.

**Deliverables:**
- Modul `src/data/` untuk scraping Google Play (`com.kci.access`) dan loader dataset CSV (tanpa menimpa data asli).
- Validasi periode 2024–2026 (memverifikasi jumlah aktual terhadap ekspektasi ~1.881 dari ~1.888 ulasan).
- Pemeriksaan missing values & duplikasi berdasarkan atribut `content` beserta pelaporan *data lineage*.
- Modul `src/preprocessing/initial.py` (cleaning, case folding, tokenizing, normalisasi kata tidak baku).
- Integrasi halaman **Dataset & Crawling** dan **Preprocessing Awal** beserta unit tests.

**Acceptance Criteria:**
- Jumlah data masuk, keluar, dan disaring tercatat otomatis.
- Dataset mentah asli tetap utuh.
- Unit tests validasi dan preprocessing awal lulus.

---

## Phase 3 — InSet Lexicon Labeling & Advanced Preprocessing (Selesai)

**Tujuan:** Mengimplementasikan pelabelan berbasis leksikon dan preprocessing lanjutan.

**Deliverables:**
- Modul `src/labeling/` dengan InSet Lexicon, perhitungan skor polaritas, dan penanganan kata negasi.
- Kategorisasi `S(d) > 0` (positif), `S(d) < 0` (negatif), dan `S(d) == 0` (netral, sesuai Tabel 5 proposal terbaru, tanpa mengecualikan ulasan tanpa kecocokan leksikon; cakupan leksikon dicatat terpisah untuk transparansi).
- Modul `src/preprocessing/advanced.py` (NLTK stopword removal + domain stopwords dengan mempertahankan kata negasi, serta stemming Sastrawi sesuai konfirmasi final peneliti).
- Integrasi halaman **Pelabelan Sentimen** dan **Preprocessing Lanjutan** beserta unit tests.

**Acceptance Criteria:**
- Kata negasi terbukti tetap dipertahankan setelah stopword removal.
- Rating bintang tidak digunakan dalam proses pelabelan.
- Unit tests untuk negasi, scoring, dan stemming lulus.

---

## Phase 4 — Feature Extraction, SMOTE & Model Training (Selesai)

**Tujuan:** Mengimplementasikan split data, TF-IDF, SMOTE, dan pelatihan 4 skenario model.

**Deliverables:**
- Modul `src/features/` untuk *stratified train-test split* (80:20), TF-IDF (*fit* hanya pada train), dan SMOTE (*fit_resample* hanya pada train TF-IDF).
- Modul `src/models/` untuk pelatihan 4 skenario (NB, NB+SMOTE, SVM, SVM+SMOTE) dan penyimpanan model + konfigurasi eksperimen.
- Integrasi halaman **Training & Experiment** beserta unit tests anti-leakage.

**Acceptance Criteria:**
- Dimensi dan isi data uji identik untuk seluruh 4 skenario.
- Tidak ada *data leakage* (diverifikasi oleh test).
- Artifact model dan konfigurasi tersimpan rapi.

---

## Phase 5 — Evaluation, Comparison & Visualization (Selesai)

**Tujuan:** Mengimplementasikan evaluasi model, perbandingan kinerja, dan visualisasi akademik.

**Deliverables:**
- Modul `src/evaluation/` untuk Accuracy, per-class & Macro/Weighted Precision/Recall/F1-score, Confusion Matrix, distribusi kelas sebelum/sesudah SMOTE, serta waktu eksekusi training.
- Modul `src/visualization/` untuk grafik perbandingan skenario (fokus pada Macro F1-score), distribusi kelas sebelum/sesudah SMOTE, dan *confusion matrix*.
- Integrasi halaman **Evaluation & Comparison**, **Visualization**, serta pembaruan **Dashboard Overview** dengan hasil nyata dari artifact.
- End-to-end verification tests.

**Acceptance Criteria:**
- Seluruh 4 skenario dievaluasi pada data uji yang sama.
- Macro F1-score ditampilkan sebagai metrik perbandingan utama.
- Seluruh hasil berasal dari artifact eksperimen nyata.
