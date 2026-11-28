# Audit & Simulasi: Preprocessing Sebelum Lexicon-Based Labeling

## 1. Ringkasan Audit
Audit ini mengevaluasi perubahan metodologi dari **Pipeline A (Baseline saat ini)** ke **Pipeline B (Satu tahap preprocessing sebelum Lexicon-Based Labeling)** menggunakan **1,816** ulasan unik dari `data/raw_dataset.csv` (**1,888** baris mentah) secara *in-memory* tanpa mengubah dataset, lexicon, kode produksi, maupun model.

**Temuan Utama:** Jika fungsi preprocessing saat ini (`clean_text -> normalize -> remove_stopword -> stemming`) diterapkan mentah-mentah sebelum Lexicon-Based Labeling, sebanyak **460** ulasan (25,33%) mengalami perubahan label, jumlah ulasan `unlabeled` melonjak dari **133** (7,32%) menjadi **273** (15,03%), dan banyak frasa keluhan inti serta intensifier rusak akibat stopword removal dan stemming Sastrawi.

## 2. Pipeline Saat Ini (Pipeline A)
1. Deduplikasi `raw_dataset.csv` → **1.816** ulasan unik.
2. **Lexicon-Based Labeling** pada teks asli menggunakan `tokenize_for_lexicon()` (case folding, hapus URL/mention, `<CLAUSE>` pada tanda baca, reduksi karakter berulang, normalisasi slang `slang_dict.csv`, **tanpa** stopword removal dan **tanpa** stemming).
3. **Preprocessing Lanjutan** (`preprocess_dataframe()`): `clean_text` (hapus tanda baca & angka) → `normalize` (`NORMALIZATION_DICT`) → `remove_stopword` (NLTK Indonesian + custom stopwords `aplikasi, caccess, access, commuter, kci`, mempertahankan `NEGATION_WORDS`) → `stemming` (Sastrawi). Baris `unlabeled` (133) dan `empty_removed` (3) dikeluarkan sehingga menghasilkan **1.680** data siap TF-IDF.

## 3. Pipeline Simulasi Baru (Pipeline B)
1. Deduplikasi `raw_dataset.csv` → **1.816** ulasan unik.
2. **Satu Tahap Preprocessing** (`preprocess_text()`) pada seluruh 1.816 ulasan → menghasilkan `preprocessed_text` (**5** ulasan menjadi kosong).
3. **Lexicon-Based Labeling** dijalankan langsung pada `preprocessed_text`.

## 4. Perbandingan Distribusi Label (Pipeline A vs Pipeline B)

| Metrik / Kelas | Pipeline A (Saat Ini) | % A | Pipeline B (Simulasi) | % B | Selisih (B - A) |
|---|---:|---:|---:|---:|---:|
| Positive (`positif`) | 388 | 21.37% | 424 | 23.35% | +36 |
| Negative (`negatif`) | 1,253 | 69.00% | 1,087 | 59.86% | -166 |
| Neutral (`netral`) | 42 | 2.31% | 32 | 1.76% | -10 |
| Unlabeled (`no_match`) | 133 | 7.32% | 273 | 15.03% | +140 |
| Coverage Labeling (Matched) | 1,683 | 92.68% | 1,543 | 84.97% | -140 |
| Review Kosong Pasca-Preprocessing | 3 (dari 1.683) | — | 5 (dari 1.816) | — | — |
| **Total Review Unik** | **1,816** | **100,00%** | **1,816** | **100,00%** | **0** |

## 5. Perbandingan Label per Ulasan
- **Total Ulasan Sama Label:** **1,356** (74.67%)
- **Total Ulasan Berubah Label:** **460** (25.33%)

| Label Pipeline A | Label Pipeline B | Jumlah Ulasan |
|---|---|---:|
| negatif | unlabeled | 153 |
| negatif | positif | 114 |
| positif | negatif | 75 |
| positif | unlabeled | 23 |
| unlabeled | negatif | 23 |
| netral | negatif | 20 |
| negatif | netral | 17 |
| unlabeled | positif | 14 |
| netral | positif | 13 |
| positif | netral | 7 |
| netral | unlabeled | 1 |

## 6. Contoh Kasus Perubahan Label

| Review Asli | `preprocessed_text` (Pipeline B) | Label A (Skor) | Label B (Skor) |
|---|---|---|---|
| tidak bisa msuk aplikasi ini cara gmana dh dowlaond berpa kli tetap gbisa | tidak msuk gmana dh dowlaond berpa kli tidak | negatif (-3.0) | unlabeled (0.0) |
| tolong dibenerin dan di-update masa tulisan kereta tujuan Bogor yg Dateng malah ... | tolong dibenerin update tulis kereta tuju bogor dateng tuju nambo kira... | netral (0.0) | negatif (-3.0) |
| Responnya ga ada solusi yg jelas, sebelum nya pernah topup lewat NFC tapi gagal ... | responnya tidak solusi nya topup nfc gagal transaksi hasil cek stasiun... | positif (11.0) | negatif (-11.0) |
| aplikasi tidak bisa diakses | tidak akses | negatif (-3.0) | unlabeled (0.0) |
| Aplikasi terjadi kendala terus, tidak dapat diakses | kendala tidak akses | positif (3.0) | unlabeled (0.0) |
| Bleguk, waktu ga cocok. saat peak time juga kereta malah terbatas | bleguk tidak cocok peak time kereta batas | positif (2.0) | negatif (-4.0) |
| tolong donk di ubah jadwal kereta yang arah jakarta kota atau Manggarai dari sta... | tolong donk ubah jadwal kereta arah jakarta kota manggarai stasiun cik... | negatif (-16.0) | positif (3.0) |
| yang mengatakan aplikasi ini bagus,hei kalian abis makan apa??? pertama, mau bel... | bagus hei abis makan beli tiket masuk data lengkap data simpan transak... | netral (0.0) | negatif (-11.0) |
| fungsi dengan baik | fungsi | positif (2.0) | unlabeled (0.0) |
| masa sekarang perbarui saldo ga bisa pda hal udah top up | baru saldo tidak pda top up | negatif (-3.0) | unlabeled (0.0) |
| tidak bisa meng update | tidak meng update | negatif (-3.0) | unlabeled (0.0) |
| sangat membantu untuk mendapatkan informasi tentang perjalanan dan jadwal kereta | bantu informasi jalan jadwal kereta | positif (3.5) | negatif (-1.0) |
| sangat membantu | bantu | positif (4.5) | negatif (-1.0) |
| sering logout sendiri. | logout | negatif (-3.0) | unlabeled (0.0) |
| aplikasi transportasi kereta commuter line yang memudahkan untuk pencarian rute ... | transportasi kereta line mudah cari rute posisi kereta | positif (4.0) | negatif (-2.0) |

## 7. Analisis Dampak Preprocessing Terhadap Lexicon

### A. Dampak Stopword Removal (`remove_stopword`)
- **Kata Negasi yang Dihapus:** Tidak ada (dipertahankan)
- **Amplifiers yang Terhapus:** `amat, benar, betul, paling, sangat, sekali, terlalu` — intensifier penting seperti `sangat`, `terlalu`, `sekali`, `amat`, `paling`, `benar` terhapus sebelum scoring!
- **Downtoners yang Terhapus:** `agak, cukup, sedikit` (`cukup`, `agak`)
- **Contrast Conjunctions yang Terhapus:** `melainkan, namun, padahal, sedangkan, tapi, tetapi` (`tapi`, `tetapi`, `namun`, `padahal`, `sedangkan`, `melainkan`) — batas kontras antar klausa hilang!

### B. Dampak Stemming Sastrawi pada `domain_overrides.csv`
| Kata Override | Bobot | Hasil Stemming Sastrawi | Bobot Kata Dasar di Lexicon |
|---|---:|---|---:|
| `membantu` | 3 | `bantu` | -1.0 |
| `terpercaya` | 4 | `percaya` | 2.0 |
| `terbantu` | 3 | `bantu` | -1.0 |
| `terlambat` | -3 | `lambat` | -3.0 |

### C. Dampak Preprocessing pada `domain_phrases.csv`
Dari **34** frasa domain, sebanyak **16** frasa **gagal cocok** setelah preprocessing karena kata kerja/benda di dalamnya ter-stem atau terhapus stopword:

| Frasa Asli | Bobot | Hasil Preprocessing | Masih Cocok? |
|---|---:|---|---|
| `tidak bisa digunakan` | -4 | `tidak` | **Tidak** |
| `tidak dapat digunakan` | -4 | `tidak` | **Tidak** |
| `tidak bisa dibuka` | -4 | `tidak buka` | **Tidak** |
| `tidak bisa di buka` | -4 | `tidak buka` | **Tidak** |
| `tidak bisa login` | -4 | `tidak login` | **Tidak** |
| `tidak bisa dihubungkan` | -4 | `tidak hubung` | **Tidak** |
| `tidak bisa meng update` | -3 | `tidak meng update` | **Tidak** |
| `tidak bisa update` | -3 | `tidak update` | Ya |
| `tidak bisa masuk` | -4 | `tidak masuk` | Ya |
| `tidak bisa di gunakan` | -4 | `tidak` | **Tidak** |
| `tidak berfungsi` | -4 | `tidak fungsi` | **Tidak** |
| `tidak jelas` | -3 | `tidak` | **Tidak** |
| `tidak bisa` | -3 | `tidak` | **Tidak** |
| `loading terus` | -3 | `loading` | **Tidak** |

## 8. Risiko Metodologis
1. **Hilangnya Batas Klausa & Kontras:** `clean_text` menghapus tanda baca dan `remove_stopword` menghapus `tapi/tetapi/namun/padahal`, sehingga negasi/intensifier lebih mudah bocor antar klausa.
2. **Hilangnya Intensifier:** `sangat`, `terlalu`, `sekali`, `amat`, `cukup`, `agak` terhapus oleh NLTK stopwords, sehingga skor intensitas tidak lagi berfungsi.
3. **Distorsi Makna oleh Stemming:** Contoh paling fatal adalah `berkurang` → `kurang` (berubah menjadi kata negasi!) dan `membantu` → `bantu` (bobot InSet mentah `bantu` = `-1.0` negatif!! Sehingga `sangat membantu` berubah menjadi `bantu` = **NEGATIF (-1.0)**!!).
4. **Rusaknya Domain Phrases:** Frasa seperti `tidak bisa digunakan`, `tidak bisa dibuka`, `tidak berfungsi`, `saldo belum bertambah`, `tidak nambah` tidak terdeteksi karena ter-stem atau terhapus stopword (`tidak bisa` → `tidak`, `tidak berfungsi` → `tidak fungsi`, `tidak bisa digunakan` → `tidak`).

## 9. Rekomendasi Final
**TIDAK LAYAK** jika menggunakan preprocessing saat ini secara langsung (mentah-mentah) sebelum Lexicon-Based Labeling, karena menyebabkan **460** perubahan label (25,33%), menurunkan cakupan dari 92,68% menjadi 84,97%, serta membalikkan makna kata kunci seperti `membantu -> bantu (-1.0)`.

**LAYAK secara metodologis** apabila menggunakan **rancangan satu tahap preprocessing yang disesuaikan (Lexicon-Safe Unified Preprocessing)** sehingga memenuhi flowchart skripsi (*1 tahap preprocessing sebelum labeling, tanpa preprocessing kedua setelah labeling*) tanpa merusak skor lexicon.

## 10. Rancangan Pipeline Final yang Disarankan (Jika Disetujui)
Agar sesuai 100% dengan flowchart skripsi (**satu tahap preprocessing sebelum Lexicon-Based Labeling**), rancangan yang aman secara akademis adalah:
1. **Satu Tahap Preprocessing Terpadu** (sebelum labeling) menghasilkan dua representasi atau satu alur bersih yang aman untuk lexicon:
   - **Opsi 1 (Paling Aman & Bersih):** Satu tahap preprocessing **tanpa stemming sebelum lexicon** (Cleaning + Case Folding + Normalisasi Slang terpadu + Stopword Removal yang mempertahankan `NEGATION_WORDS`, `INTENSIFIERS`, dan `CONTRAST_CONJUNCTIONS`), lalu **Lexicon-Based Labeling**, lalu **langsung TF-IDF** (TF-IDF pada Bahasa Indonesia dengan `ngram_range=(1,2)` bekerja sangat baik bahkan tanpa stemming, atau stemming hanya dilakukan pada fitur TF-IDF di dalam `TfidfVectorizer` *preprocessor/tokenizer* pada data train saat split — bukan sebagai tahap preprocessing dataset terpisah!).
   - **Opsi 2 (Jika Stemming Wajib Sebelum Labeling):** Pertahankan `NEGATION_WORDS`, `AMPLIFIER_WORDS`, `DOWNTONER_WORDS`, dan `CONTRAST_CONJUNCTIONS` dari stopword removal, serta tambahkan bentuk kata dasar (*stemmed*) ke `domain_overrides.csv` & `domain_phrases.csv` (mis. `bantu=+3`, `guna`, `buka`, `fungsi`, `tambah`, `tidak bisa guna`, `tidak fungsi`, dll.) dan kecualikan `berkurang` dari stemming ke `kurang`.