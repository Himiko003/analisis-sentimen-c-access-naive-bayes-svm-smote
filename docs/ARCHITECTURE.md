# Arsitektur Aplikasi

Aplikasi dibangun menggunakan **Modular Architecture** dengan prinsip *Separation of Concerns* agar setiap komponen penelitian mudah diuji, dipelihara, dan diaudit.

---

## 1. Struktur Direktori

```text
.
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema & server Streamlit
├── artifacts/                      # Output eksperimen (dikelola ArtifactManager)
│   ├── configs/                    # Snapshot konfigurasi, lexicon manifest, & split manifest (.json)
│   ├── figures/                    # Direktori gambar hasil visualisasi
│   ├── logs/                       # Log eksekusi aplikasi
│   ├── metrics/                    # Laporan audit, preprocessing, pelabelan, SMOTE, evaluasi, & prediksi
│   ├── models/                     # Model terlatih (.joblib), TF-IDF vectorizer, & experiment_summary.json
│   └── runs/                       # Riwayat snapshot per run_id eksperimen
├── data/                           # Penyimpanan data penelitian
│   ├── interim/                    # Data hasil validasi, preprocessing awal, pelabelan
│   ├── lexicon/                    # InSet Lexicon, kamus normalisasi, daftar negasi
│   ├── processed/                  # Data siap latih & split train/test
│   └── raw/                        # Dataset asli (read-only / tidak ditimpa)
├── docs/                           # Dokumentasi arsitektur, metodologi, desain, PRD
├── src/                            # Seluruh source code aplikasi
│   ├── artifacts/                  # Manajemen penyimpanan & pembacaan artifact
│   ├── config/                     # Konfigurasi path, parameter usulan, & logging
│   ├── data/                       # Data collection (scraper) & dataset validation
│   ├── evaluation/                 # Perhitungan metrik & confusion matrix
│   ├── features/                   # TF-IDF vectorizer & SMOTE (train-only)
│   ├── labeling/                   # InSet Lexicon scoring & negation handling
│   ├── models/                     # Training 4 skenario (NB & SVM +/- SMOTE)
│   ├── preprocessing/              # Preprocessing awal & preprocessing lanjutan
│   ├── ui/                         # Design system, komponen reusable, navigasi, & halaman
│   └── visualization/              # Generator grafik & visualisasi
├── tests/                          # Automated unit & smoke tests
├── AGENTS.md                       # Aturan pengembangan & integritas penelitian
├── README.md                       # Panduan pengguna & instalasi
├── app.py                          # Entry point Streamlit (hanya routing & layout)
└── requirements.txt                # Daftar dependensi Python
```

---

## 2. Pemisahan Tanggung Jawab (*Separation of Concerns*)

| Layer | Paket / File | Tanggung Jawab | Larangan |
| :--- | :--- | :--- | :--- |
| **Entry Point & UI** | `app.py`, `src/ui/` | Navigasi 8 halaman, *design tokens*, komponen UI, menampilkan *empty state* atau hasil dari artifact | Dilarang melakukan logika ML, preprocessing, atau manipulasi dataframe inti langsung di UI |
| **Configuration & Logging** | `src/config/` | Path terpusat, parameter usulan eksperimen, setup logger | Dilarang menyimpan *hardcoded secret* atau hasil eksperimen |
| **Data & Validation** | `src/data/` | Scraping Play Store (`com.kci.access`), filter periode 2024–2026, cek null & duplikat `content` | Dilarang menimpa dataset asli |
| **Preprocessing** | `src/preprocessing/` | *Initial* (cleaning, case folding, tokenizing, normalisasi) & *Advanced* (NLTK stopword + keep negation, Sastrawi stemming) | Dilarang membuang kata negasi saat *stopword removal* |
| **Labeling** | `src/labeling/` | Pembobotan InSet Lexicon + negasi, klasifikasi `>0`, `<0`, `==0` | Dilarang membaca kolom rating sebagai label |
| **Features** | `src/features/` | Stratified split 80:20, TF-IDF (`fit` pada train saja), SMOTE (`fit_resample` pada train TF-IDF saja) | Dilarang fit TF-IDF/SMOTE pada data uji atau full dataset |
| **Models** | `src/models/` | Training 4 skenario (NB, NB+SMOTE, SVM, SVM+SMOTE) | Dilarang melatih dengan data uji |
| **Evaluation** | `src/evaluation/` | Evaluasi Accuracy, Macro Precision/Recall/F1, Confusion Matrix pada data uji yang sama | Dilarang menghasilkan metrik palsu |
| **Visualization** | `src/visualization/` | Grafik perbandingan model, distribusi kelas, *confusion matrix* | Dilarang memanipulasi angka hasil |
| **Artifacts** | `src/artifacts/` | Simpan/muat artifact, cek ketersediaan hasil per tahap untuk *empty state* UI | — |

---

## 3. Alur Data (*Data Flow*)

```text
[Google Play / Raw CSV]
        │
        ▼  (Phase 2: Validation & Period Filter 2024–2026 + Null/Duplicate Check)
[data/interim/validated_reviews.csv]
        │
        ▼  (Phase 2: Initial Preprocessing: Clean, Case Fold, Tokenize, Normalize)
[data/interim/initial_preprocessed.csv]
        │
        ▼  (Phase 3: InSet Lexicon + Negation -> Positif / Negatif / Netral)
[data/interim/labeled_reviews.csv]
        │
        ▼  (Phase 3: Advanced Preprocessing: NLTK Stopword [keep negation] + Sastrawi)
[data/processed/final_preprocessed.csv]
        │
        ▼  (Phase 4: Stratified Split 80:20)
   ┌────┴────────────────────┐
   ▼                         ▼
[Train Set 80%]          [Test Set 20%] (Identik untuk 4 skenario)
   │                         │
   ▼  fit_transform TF-IDF   ▼  transform TF-IDF (NO FIT, NO SMOTE)
[X_train_tfidf]          [X_test_tfidf]
   │                         │
   ├──► (Tanpa SMOTE) ──► NB & SVM ──┐
   │                                 ├──► (Phase 5: Evaluasi & Visualisasi)
   └──► SMOTE ──► (Dengan SMOTE) ────┘
```
