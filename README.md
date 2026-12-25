# Analisis Sentimen Ulasan Pengguna Aplikasi C-Access

Aplikasi penelitian skripsi berbasis **Python** dan **Streamlit** untuk mendukung proses analisis sentimen ulasan pengguna aplikasi **C-Access** (`com.kci.access`) menggunakan algoritma **Naive Bayes** dan **Support Vector Machine (SVM)** dengan **SMOTE**.

---

## Status Pengembangan

**Status: Selesai — Seluruh Phase 1 hingga Phase 5 Terverifikasi**

- **Phase 1 & 1.1:** Fondasi arsitektur modular, dokumentasi, design system, dan audit keselarasan metodologi.
- **Phase 2:** Validasi dataset (`data/raw/raw_dataset.csv`, 1.888 $\rightarrow$ 1.809 ulasan valid periode 2024–2026), *data lineage*, crawler opsional, preprocessing awal, serta halaman **Dataset & Crawling** dan **Preprocessing Awal**.
- **Phase 3:** Pelabelan InSet Lexicon + negasi (`Positif=360`, `Negatif=1.349`, `Netral=100`), preprocessing lanjutan (NLTK stopwords + domain + Sastrawi stemming), serta halaman **Pelabelan Sentimen** dan **Preprocessing Lanjutan**.
- **Phase 4:** Eksklusi 5 teks kosong (`1.804` layak modeling), stratified split 80:20 (`1.443` train / `361` test), TF-IDF train-only (`1.885` fitur), SMOTE train-only (`+1.794` sampel sintetis), pelatihan & evaluasi 4 skenario (`nb_smote` terbaik pada Macro F1 = `0.4748`), serta halaman **Training & Experiment** dan **Evaluation & Comparison**.
- **Phase 5:** Audit integritas final, modul visualisasi (`src/visualization/charts.py`), finalisasi **Dashboard Overview** & **Visualization** (dengan ekspor PNG), panduan pengguna & demonstrasi, serta verifikasi End-to-End (`38/38` tests OK).

---

## Struktur Project

- `app.py`: Entry point aplikasi Streamlit (mengatur navigasi dan halaman).
- `src/config/`: Konfigurasi path dataset/artifact, parameter usulan, dan logging.
- `src/data/`: (Phase 2) Akuisisi data Google Play Store dan validasi dataset.
- `src/preprocessing/`: (Phase 2–3) Preprocessing awal dan preprocessing lanjutan.
- `src/labeling/`: (Phase 3) Pelabelan sentimen berbasis InSet Lexicon & negasi.
- `src/features/`: (Phase 4) Stratified split 80:20, TF-IDF, dan SMOTE (train-only).
- `src/models/`: (Phase 4) Pelatihan 4 skenario model (NB & SVM dengan/tanpa SMOTE).
- `src/evaluation/`: (Phase 5) Evaluasi metrik (Accuracy, Macro Precision/Recall/F1, Confusion Matrix).
- `src/visualization/`: (Phase 5) Visualisasi grafik dan perbandingan eksperimen.
- `src/artifacts/`: Manajemen artifact eksperimen dan inspeksi status pipeline.
- `src/ui/`: Design tokens, komponen UI reusable, dan 8 halaman dashboard.
- `data/`: Direktori dataset (`raw/`, `interim/`, `processed/`, `lexicon/`).
- `artifacts/`: Direktori output eksperimen (`models/`, `metrics/`, `figures/`, `configs/`, `logs/`).
- `docs/`: Dokumentasi lengkap (`PRD.md`, `METHODOLOGY.md`, `ARCHITECTURE.md`, `DESIGN_SYSTEM.md`, `IMPLEMENTATION_PLAN.md`).
- `tests/`: Automated tests.

---

## Instalasi & Menjalankan Aplikasi

### 1. Persiapan Environment

Disarankan menggunakan virtual environment Python 3.10+:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi Streamlit

```powershell
streamlit run app.py
```

### 3. Menjalankan Automated Tests

```powershell
python -m unittest discover -s tests -v
```

---

## Dokumentasi Terkait

- [AGENTS.md](AGENTS.md) — Aturan pengembangan & integritas penelitian
- [docs/PRD.md](docs/PRD.md) — Kebutuhan fungsional dan nonfungsional
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md) — Rincian 18 langkah metodologi penelitian
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Arsitektur modular & alur data
- [docs/DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md) — Sistem desain UI/UX
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Roadmap implementasi bertahap
