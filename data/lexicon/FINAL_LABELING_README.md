# Dokumentasi Reproducibility — Final Lexicon-Based Sentiment Labeling

## 1. Informasi Umum & Sumber Data
- **Tanggal Proses:** 2026-11-28
- **Dataset Sumber:** `data/raw_dataset.csv` (1.888 baris mentah; 0 baris kosong; 72 duplikat dihapus; **1.816 ulasan unik**).
- **Output Pelabelan Final:** `data/labeled_dataset.csv` (1.816 baris).
- **Output Preprocessing:** `data/dataset_preprocessing.csv` (1.680 baris siap training).
- **Metode Pelabelan:** **Lexicon-Based Sentiment Labeling** (`lexicon_based`) — *bukan* anotasi manual dan *tidak* menggunakan rating Google Play (`score`) sebagai label sentimen. Rating `score` hanya dipertahankan sebagai metadata.

## 2. Sumber Lexicon & Aturan Kamus
- **Lexicon Utama:** InSet Lexicon (*Indonesia Sentiment Lexicon*), Fajri Koto & Gemala Y. Rahmaningtyas, *"InSet Lexicon: Evaluation of a Word List for Indonesian Sentiment Analysis in Microblogs"*, IEEE 21st International Conference on Asian Language Processing (IALP), 2017 (`https://github.com/fajri91/InSet`).
  - `data/lexicon/positive_lexicon.csv` (3.607 entri)
  - `data/lexicon/negative_lexicon.csv` (6.606 entri)
- **Domain Overrides (`data/lexicon/domain_overrides.csv`):** Penyesuaian eksplisit bobot kata domain ulasan aplikasi seluler (mis. `bagus`, `cepat`, `mudah`, `lambat`, `kecewa`, `keren`, `payah`, `kacau`, `akurat`, `mantap`, `ngaco`, `scam`, `berisik`, `terbantu`, `helpful`, `delay`, `stuck`, `terlambat`).
- **Kamus Slang (`data/lexicon/slang_dict.csv`):** Normalisasi variasi bahasa informal/typo terverifikasi dari dataset asli (mis. `g/ga/gak/gk/nggak/enggak/engga/ngga -> tidak`, `mantab -> mantap`, `baguss -> bagus`, `mmbntu -> membantu`, `leled/lemot/lelet -> lambat`, `ngelag -> lag`, `delai -> delay`, `topup -> top up`).
- **Eksklusi Kata Non-Sentimen (`data/lexicon/non_sentiment_exclusions.csv`):** Pengecualian kata fungsi dan istilah layanan netral domain C-Access (mis. `aplikasi`, `yang`, `kereta`, `saldo`, `jadwal`, `transaksi`, `top`, `up`) dari skor polaritas InSet mentah.
- **Aturan Frasa Domain (`data/lexicon/domain_phrases.csv`):** Pencocokan *longest-match-first* dalam klausa yang sama untuk frasa keluhan (`tidak bisa digunakan`, `tidak bisa login`, `tidak bisa dibuka`, `gagal login`, `saldo tidak masuk`, `tidak masuk`, `tidak pernah sesuai`, `tidak update`, `belum update`, `saldo belum bertambah`, `tidak nambah`, `suka lag`, `suka stuck`, `loading terus`) dan frasa layanan netral (`top up`, `isi saldo`, `cek saldo`, `perbarui saldo`, `cek jadwal`, `opsi pengembang` berbobot `0`).

## 3. Aturan Scoring, Negasi, & Intensifier
- **Negation Handling:** Kata negasi (`tidak`, `bukan`, `jangan`, `belum`, `kurang`, `tak`, `tanpa`, `tiada`) menggunakan `negation_window = 1` dalam batas klausa (`<CLAUSE>`) dan konjungsi kontras (`tapi`, `tetapi`, `namun`, `padahal`, `sedangkan`, `melainkan`). Token eksklusi/non-polaritas tetap mengurangi sisa jarak negasi agar negasi tidak melompati kata secara sembarangan, sedangkan intensifier menjaga jendela negasi tetap aktif.
- **Intensifier & Downtoner:** Amplifiers (`sangat`, `amat`, `terlalu`, `sekali`, `banget`, `sungguh`, `paling`, `super` → `1.5x`; `betul`, `benar` → `1.3x`), post-intensifiers (`banget`, `sekali` → `1.5x`), dan downtoners (`cukup`, `agak`, `lumayan`, `sedikit` → `0.5x`).
- **Kriteria Label:**
  - **Positive (`positif`, `2`):** `matched_word_count > 0` dan `sentiment_score > 0`.
  - **Negative (`negatif`, `0`):** `matched_word_count > 0` dan `sentiment_score < 0`.
  - **Neutral (`netral`, `1`):** `matched_word_count > 0` dan `sentiment_score == 0` (`balanced_neutral`).
  - **Unlabeled (`""`, `belum_dilabeli`):** `matched_word_count == 0` (`labeling_status = "unlabeled"`). Tidak diubah menjadi Neutral dan **dikecualikan** dari preprocessing serta training model.

## 4. Distribusi Final & Verifikasi
- **Distribusi pada `data/labeled_dataset.csv` (1.816 unik):**
  - Positive: **388** (21,37%)
  - Negative: **1.253** (69,00%)
  - Neutral (Balanced): **42** (2,31%)
  - Unlabeled (No Match): **133** (7,32%)
  - Total Siap Preprocessing (Labeled): **1.683** (92,68%)
- **Distribusi pada `data/dataset_preprocessing.csv` (1.680 final):**
  - 133 data `unlabeled` dikecualikan; 3 review dihapus karena teks kosong setelah stopword removal & stemming (`empty_removed = 3`).
  - Positive: **385** | Negative: **1.253** | Neutral: **42**.
- **Unit Test Terakhir:** **20/20 PASS** (`tests/test_lexicon.py`).
