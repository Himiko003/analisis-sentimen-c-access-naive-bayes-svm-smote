# Phase 3 — InSet Lexicon Labeling & Advanced Preprocessing Report

**Tanggal Laporan:** 2026-12-05  
**Status:** Selesai & Terverifikasi (Menunggu Review Sebelum Phase 4)

---

## 1. Executive Summary

Phase 3 telah diselesaikan sesuai proposal skripsi terbaru sebagai rujukan otoritatif dan mempertahankan seluruh arsitektur modular Phase 1–2. Pelabelan sentimen menggunakan **InSet Lexicon** resmi (`fajri91/InSet`, 3.607 entri positif & 6.606 entri negatif; 9.071 entri unik gabungan) tanpa bobot domain kustom. Pada **1.809 ulasan** hasil Phase 2, diperoleh distribusi label referensi evaluasi: **Positif = 360 (19,90%)**, **Negatif = 1.349 (74,57%)**, dan **Netral = 100 (5,53%)**, dengan cakupan leksikon **97,79%**.

Preprocessing lanjutan dijalankan **setelah** pelabelan menggunakan **NLTK Indonesian stopwords** (757 kata) + 5 stopword domain (`aplikasi`, `caccess`, `access`, `commuter`, `kci`) dengan melindungi kata negasi (`tidak`, `bukan`, `belum`, `jangan`), dilanjutkan **Sastrawi stemming** (`v1.0.1`). Seluruh label dan skor sentimen tetap terjaga `100%` identik. Ditemukan **5 ulasan** dengan `final_text` kosong (`[525, 1328, 1345, 1348, 1490]`), seluruhnya tetap dipertahankan dan ditandai `empty_text_flag=True` untuk keputusan peneliti sebelum Phase 4. Seluruh **28 automated tests** lulus (`OK`).

---

## 2. Proposal Sections Referenced

- **Section 2.2.7:** Text Processing (Cleaning, Case Folding, Tokenizing, Normalization, Stopword Removal dengan menjaga negasi, Stemming).
- **Section 2.2.8 & 2.2.9:** Lexicon-Based Sentiment Analysis & Pelabelan Sentimen (InSet Lexicon, 3 kelas: positif, negatif, netral).
- **Section 3.5 & Table 4:** Preprocessing (domain stopwords `aplikasi`, `caccess`, `access`, `commuter`, `kci`; proteksi `tidak`, `bukan`, `belum`, `jangan`; Sastrawi stemming).
- **Section 3.6 & Table 5:** Pelabelan Sentimen ($S(d) = \sum w_i$; $S(d)>0 \rightarrow$ Positif, $S(d)<0 \rightarrow$ Negatif, $S(d)=0 \rightarrow$ Netral).

---

## 3. Files Created and Modified

### File Baru
- `data/lexicon/positive_lexicon.csv` & `data/lexicon/negative_lexicon.csv` — File InSet Lexicon terverifikasi.
- `src/labeling/lexicon.py` — Loader, validator, deteksi duplikat/konflik, dan generator `lexicon_manifest.json`.
- `src/labeling/sentiment.py` — Perhitungan skor polaritas, penanganan negasi, explainability, dan persistensi laporan.
- `src/preprocessing/advanced.py` — Stopword removal NLTK + domain, proteksi kata negasi, dan stemming Sastrawi.
- `tests/test_labeling.py` — Unit tests loader leksikon, scoring, negasi, zero polarity, dan integritas label.
- `docs/reports/PHASE_3_REPORT.md` — Laporan implementasi Phase 3 ini.

### File Diperbarui
- `src/config/settings.py` — Path Phase 3 (`lexicon_manifest_file`, `labeled_dataset_file`, `labeling_report_file`, `final_preprocessed_file`, `advanced_preprocessing_report_file`) & `ProposedLabelingConfig`.
- `src/labeling/__init__.py` & `src/preprocessing/__init__.py` — Ekspor modul Phase 3.
- `src/artifacts/manager.py` — Pembacaan manifest/laporan Phase 3 & deteksi *stale artifact* untuk pelabelan dan preprocessing lanjutan.
- `src/ui/pages/sentiment_labeling.py` — Halaman Pelabelan Sentimen lengkap (Bahasa Indonesia).
- `src/ui/pages/preprocessing_advanced.py` — Halaman Preprocessing Lanjutan lengkap (Bahasa Indonesia).
- `src/ui/pages/overview.py` — Integrasi statistik nyata Phase 3 pada Dashboard Overview.
- `tests/test_data.py` & `tests/test_preprocessing.py` — Isolasi `_make_temp_paths` lengkap & unit tests preprocessing lanjutan.
- `README.md`, `docs/METHODOLOGY.md`, `docs/IMPLEMENTATION_PLAN.md` — Pembaruan dokumentasi.

---

## 4. Actual Input Dataset Statistics

- **File Input:** `data/interim/initial_preprocessed_dataset.csv`
- **SHA-256 Input:** `3863356b46c25db64fbfb9b36dbc85ba17054f5ea33c6f32042589b67c301702`
- **Jumlah Baris:** `1,809` ulasan (`empty_before_count = 0`, `empty_after_count = 2`)
- **Kolom Tersedia:** `content`, `score`, `date`, `cleaned_text`, `casefolded_text`, `tokens`, `normalized_text`

---

## 5. Investigation of the Two Previously Empty Reviews

Dua ulasan yang menjadi kosong pada Phase 2 telah diinspeksi dari dataset aktual:

1. **Indeks `1328`** (`date = 2024-09-17 14:19:16`, `score = 1`):
   - `content`: `'👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎👎'`
   - `cleaned_text`: `""` | `normalized_text`: `""`
   - **Penyebab:** Hanya berisi karakter emoji non-alfabet sehingga terhapus saat `clean_text`.
2. **Indeks `1348`** (`date = 2024-08-20 17:08:20`, `score = 5`):
   - `content`: `"' ' ' '"`
   - `cleaned_text`: `""` | `normalized_text`: `""`
   - **Penyebab:** Hanya berisi tanda kutip tunggal dan spasi sehingga terhapus saat `clean_text`.

**Dampak & Penanganan:**
- Pada pelabelan leksikon: kedua baris menerima `sentiment_score = 0.0`, `sentiment_label = "Netral"`, `lexicon_match_status = "empty_text"`, dan `empty_text_flag = True` (dibedakan dari ulasan non-kosong tanpa kecocokan leksikon maupun ulasan dengan kecocokan leksikon yang berjumlah nol).
- Baris tetap dipertahankan (tidak dihapus diam-diam) dan ditandai untuk keputusan kelayakan pemodelan sebelum Phase 4.

---

## 6. InSet Lexicon Source and Provenance

- **Nama:** InSet Lexicon (*Indonesia Sentiment Lexicon*)
- **Referensi Ilmiah:** Fajri Koto & Gemala Y. Rahmaningtyas, *"InSet Lexicon: Evaluation of a Word List for Indonesian Sentiment Analysis in Microblogs"*, IEEE IALP 2017.
- **Repository Sumber:** `fajri91/InSet` (`https://github.com/fajri91/InSet`), commit upstream `9cb9d2971c575d64f4f0ed13c35048095f072a5b` (`2019-08-05T23:59:58Z`).
- **Tanggal Akuisisi ke Workspace:** `2026-12-05`
- **File & SHA-256:**
  - `data/lexicon/positive_lexicon.csv` — SHA-256: `94604191bda91f99c3eaf85ac4912e242cb1e127435b9e530cca6327354e92b6`
  - `data/lexicon/negative_lexicon.csv` — SHA-256: `41cb8d244b7fcf31fa6cceaead1716ef8648ed6d33517e3bb0ac758ea9823e71`
- **Modifikasi Bobot Domain:** Tidak ada (`custom_domain_overrides_applied: false`).

---

## 7. Lexicon Validation Results

- **Entri Positif:** `3,607` baris (`3,607` unik, `0` duplikat internal).
- **Entri Negatif:** `6,606` baris (`6,606` unik, `0` duplikat internal).
- **Validasi Tipe Data:** Seluruh kolom `word` terisi dan seluruh kolom `weight` numerik valid.
- **Konflik Lintas File (Overlap):** Ditemukan **`1,142`** kata yang muncul di daftar positif maupun negatif secara bersamaan (misalnya `bagus`: `+2` & `-4`; `membantu`: `+4` & `-4`; `maaf`: `+2` & `-3`).
- **Kebijakan Penanganan Konflik (*Proposed Technical Default*):** `sum_weights` (`weight_pos + weight_neg`), menghasilkan **`9,071`** entri unik gabungan tanpa menambahkan bobot kustom.

---

## 8. Sentiment Labeling Algorithm

1. Membaca `normalized_text` per baris dari `initial_preprocessed_dataset.csv`.
2. Memecah menjadi token kata terurut (`score_tokens`).
3. Menjumlahkan bobot polaritas InSet Lexicon setelah penyesuaian negasi (`S(d) = sum(final_contribution)`).
4. Mengklasifikasikan sesuai Proposal Tabel 5:
   - `S(d) > 0` $\rightarrow$ **Positif**
   - `S(d) < 0` $\rightarrow$ **Negatif**
   - `S(d) == 0` $\rightarrow$ **Netral** (mencakup baik skor nol dari kecocokan seimbang maupun tanpa kecocokan leksikon; cakupan leksikon dicatat terpisah).
5. Menyimpan jejak `matched_terms` berformat JSON deterministik sehingga $\sum \text{final\_contribution} = S(d)$ selalu terpenuhi.
6. Label bersifat **lexicon-derived reference labels**, bukan anotasi manual manusia, dan **tidak** menggunakan rating bintang.

---

## 9. Negation Handling Rules and Technical Assumptions

Parameter teknis berikut ditandai sebagai **usulan teknis awal** (*proposed technical defaults*) karena proposal mewajibkan penanganan negasi namun belum merinci panjang jendela negasinya:
- **Kata Negasi Dikenali:** `tidak`, `bukan`, `belum`, `jangan` (bentuk tidak baku seperti `gak`, `ga`, `gk`, `blm`, `jgn`, `bkn` sudah dinormalisasi pada Phase 2).
- **Jendela Negasi (`negation_window`):** `2` token ke depan.
- **Batas Klausa:** Direset pada konjungsi kontras (`tapi`, `tetapi`, `namun`, `melainkan`, `sedangkan`, `padahal`) atau tanda baca.
- **Pembalikan & Negasi Berulang:** Jumlah negasi aktif ganjil membalik tanda bobot (`-1 * w`); jumlah genap (mis. `tidak tidak bagus`) saling meniadakan (`+1 * w`).
- **Kontribusi Token Negasi:** Token negasi yang memodifikasi kata berpolaritas berkontribusi `0.0` agar bobotnya di `negative_lexicon.csv` (mis. `tidak = -5`) tidak dihitung ganda; jika tidak ada kata berpolaritas pada jendela, token negasi memakai bobot standalonenya (bila ada di InSet).

---

## 10. Example Polarity Calculations

Dihitung langsung menggunakan bobot InSet Lexicon aktual terverifikasi (`sum_weights`) dan aturan negasi di atas:

| Teks Uji Ilustratif | Rincian Kontribusi Token | Skor Total | Label | Catatan |
| :--- | :--- | :---: | :---: | :--- |
| `bagus` | `bagus`: `-2.0` (`+2` di pos, `-4` di neg) | `-2.0` | Negatif | Dampak overlap InSet mentah |
| `tidak bagus` | `tidak`: `0.0` (cue), `bagus`: `+2.0` (dibalik dari `-2.0`) | `+2.0` | Positif | Pembalikan tanda dari `-2.0` |
| `tidak buruk` | `tidak`: `0.0` (cue), `buruk`: `+5.0` (dibalik dari `-5.0`) | `+5.0` | Positif | Negasi tidak dihitung ganda |
| `belum berhasil` | `belum`: `0.0` (cue), `berhasil`: `-3.0` (dibalik dari `+3.0`) | `-3.0` | Negatif | `belum` membalik `+3.0` |
| `bukan masalah` | `bukan`: `0.0` (cue), `masalah`: `+4.0` (dibalik dari `-4.0`) | `+4.0` | Positif | `bukan` membalik `-4.0` |
| `jangan digunakan` | `jangan`: `-3.0` (standalone, `digunakan` OOV) | `-3.0` | Negatif | Fallback bobot InSet `jangan` |

---

## 11. Actual Sentiment Distribution

Dari **`1,809`** ulasan pada `data/interim/labeled_dataset.csv`:

| Kategori Sentimen | Jumlah | Persentase (Denominator = 1.809) |
| :--- | :---: | :---: |
| **Positif** (`S(d) > 0`) | `360` | `19.90%` |
| **Negatif** (`S(d) < 0`) | `1,349` | `74.57%` |
| **Netral** (`S(d) == 0`) | `100` | `5.53%` |
| **Total** | **`1,809`** | **`100.00%`** |

---

## 12. Lexicon Coverage Statistics

- **Ulasan dengan kecocokan leksikon (`matched`):** `1,769` (**`97.79%`** dari 1.809 baris; **`97.90%`** dari 1.807 ulasan non-kosong).
- **Ulasan non-kosong tanpa kecocokan leksikon (`no_lexicon_match`):** `38` (`2.10%`).
- **Ulasan teks kosong dari Phase 2 (`empty_text`):** `2`.
- **Statistik Negasi:** `589` ulasan mengalami penyesuaian negasi dengan total `775` penyesuaian.

---

## 13. Zero-Polarity Analysis

Total kategori **Netral (`S(d) == 0`) = `100` ulasan**, terdiri atas:
1. **Skor nol dengan kecocokan leksikon seimbang (`zero_polarity_with_matches`):** `60` ulasan.
2. **Skor nol non-kosong tanpa kecocokan leksikon (`zero_polarity_without_matches`):** `38` ulasan.
3. **Skor nol karena teks kosong pasca-preprocessing awal (`zero_polarity_empty_text`):** `2` ulasan.

---

## 14. Stopword Configuration

- **Sumber NLTK:** `nltk 3.9.2` Indonesian stopwords (`757` kata unik).
- **Stopword Domain (Proposal Bab 3.5):** `aplikasi`, `caccess`, `access`, `commuter`, `kci` (`5` kata).
- **Kata Negasi Dilindungi:** `tidak`, `bukan`, `belum`, `jangan` (`4` kata dikeluarkan dari set stopword efektif).
- **Jumlah Stopword Efektif:** `758` kata (`(757 | 5) - 4`, karena sebagian kata negasi ada di daftar NLTK).
- **Dampak:** `9,274` token dihapus pada `1,625` ulasan.

---

## 15. Sastrawi Stemming Configuration

- **Pustaka:** `Sastrawi` versi `1.0.1` (`StemmerFactory().create_stemmer()`).
- **Kata Negasi Dilindungi:** `tidak`, `bukan`, `belum`, `jangan` (dilewati dari stemming).
- **Caching:** Cache token per eksekusi (`2,556` token unik di-stem).
- **Dampak:** `2,244` kemunculan token berubah bentuk pada `1,068` ulasan (`75.6352` detik).

---

## 16. Before-and-After Preprocessing Examples

Sampel aktual dari `data/processed/final_preprocessed_dataset.csv`:

- **Baris 0** (`Negatif`, skor `-3.0`):
  - `content`: `Kenapa jadi tambah jelek....tlg perbaiki lagi`
  - `normalized_text`: `kenapa jadi tambah jelek tlg perbaiki lagi`
  - `stopword_removed_text`: `jelek tlg perbaiki`
  - `final_text`: `jelek tlg baik`
- **Baris 3** (`Negatif`, skor `-11.0`):
  - `content`: `tidak bisa msuk aplikasi ini cara gmana dh dowlaond berpa kli tetap gbisa`
  - `normalized_text`: `tidak bisa msuk aplikasi ini cara gmana dh dowlaond berpa kli tetap tidak bisa`
  - `stopword_removed_text`: `tidak msuk gmana dh dowlaond berpa kli tidak`
  - `final_text`: `tidak msuk gmana dh dowlaond berpa kli tidak` *(kata negasi `tidak` dipertahankan; `aplikasi` dihapus sebagai stopword domain)*
- **Baris 11** (`Negatif`, skor `-39.0`):
  - `stopword_removed_text`: menghapus `aplikasinya`/`access`/`karena`/`dan`/`yang` sambil mempertahankan kata `tidak`.
  - `final_text`: `jelek banget aplikasi tidak kayak kai mesenin tiket kereta bandara anak istri tidak pakai barcode tiket baru otomatis detik tidak discreen shot pakai enak pakai kai mesenin tiket kereta bandara orang ui nya jelek kayak murah payah kai mundur`

---

## 17. Final Dataset Statistics

- **File Output:** `data/processed/final_preprocessed_dataset.csv`
- **Jumlah Baris Masuk & Keluar:** `1,809` $\rightarrow$ `1,809` (tidak ada baris dihapus).
- **Pelestarian Label Sentimen:** `sentiment_labels_preserved = true` (Positif `360`, Negatif `1,349`, Netral `100` sebelum & sesudah identik).
- **Teks Kosong Sebelum Lanjutan:** `2` | **Setelah Lanjutan:** `5`.

---

## 18. Empty Final Text Investigation

Lima ulasan dengan `final_text == ""` (`empty_text_flag = True`) pada `final_preprocessed_dataset.csv`:

| Indeks | `content` | `normalized_text` | `final_text` | Skor & Label | Penyebab |
| :---: | :--- | :--- | :--- | :---: | :--- |
| `525` | `sudah lebih baik dari sebelumnya` | `sudah lebih baik dari sebelumnya` | `""` | `1.0` (`Positif`) | Semua kata ada di NLTK stopword Indonesia |
| `1328` | `👎👎👎...` | `""` | `""` | `0.0` (`Netral`) | Hanya emoji (kosong sejak Phase 2) |
| `1345` | `Baik` | `baik` | `""` | `2.0` (`Positif`) | Kata `baik` termasuk dalam NLTK stopword Indonesia |
| `1348` | `' ' ' '` | `""` | `""` | `0.0` (`Netral`) | Hanya tanda kutip/spasi (kosong sejak Phase 2) |
| `1490` | `Sudah lebih baik` | `sudah lebih baik` | `""` | `4.0` (`Positif`) | Semua kata ada di NLTK stopword Indonesia |

**Implikasi untuk Phase 4:** Pada transformasi TF-IDF, 5 baris ini akan menghasilkan vektor fitur nol (`all-zero vector`). Seluruh 5 baris tetap disimpan dan ditandai `empty_text_flag=True` agar peneliti dapat memutuskan kebijakan kelayakan modeling sebelum Phase 4.

---

## 19. Generated Artifacts and Checksums

| Artifact | Path | SHA-256 |
| :--- | :--- | :--- |
| Lexicon Manifest | `artifacts/configs/lexicon_manifest.json` | *(metadata provenance & conflict policy)* |
| Labeled Dataset | `data/interim/labeled_dataset.csv` | `11e0cbf69a984d9566141eff717c2083aba018d3440d90d8ceacfadf6a1528b0` |
| Labeling Report | `artifacts/metrics/labeling_report.json` | *(1.809 rows, Pos=360, Neg=1.349, Neu=100)* |
| Final Preprocessed Dataset | `data/processed/final_preprocessed_dataset.csv` | `6e039c81259d59557bc8b8b3f64ff6de4bf88669d82d41902e74255e2265b251` |
| Advanced Preprocessing Report | `artifacts/metrics/advanced_preprocessing_report.json` | *(9.274 stopwords removed, 2.244 stemmed, 5 empty)* |

---

## 20. UI Implementation Summary

- **`src/ui/pages/sentiment_labeling.py`:** Bahasa Indonesia; menampilkan status input & InSet Lexicon, aturan negasi usulan, aksi pelabelan eksplisit, metrik & grafik batang distribusi sentimen (Hijau/Merah/Abu-abu), diagnostik cakupan leksikon terpisah, inspeksi perhitungan polaritas per ulasan, serta unduhan CSV/JSON.
- **`src/ui/pages/preprocessing_advanced.py`:** Bahasa Indonesia; menampilkan status NLTK/Sastrawi, stopword domain & negasi terlindungi, aksi preprocessing lanjutan, ringkasan hasil, peringatan teks kosong, perbandingan sebelum-sesudah per ulasan, tabel pratinjau, serta unduhan CSV/JSON.
- **`src/ui/pages/overview.py`:** Terintegrasi dengan `ArtifactManager` untuk menampilkan kemajuan nyata Phase 1–3 (`5/7` tahap tersedia), sambil mempertahankan *empty state* jujur untuk Phase 4–5.

---

## 21. Commands Executed

```powershell
python -c "from src.labeling.sentiment import run_sentiment_labeling; from src.preprocessing.advanced import run_advanced_preprocessing; run_sentiment_labeling(); run_advanced_preprocessing()"
python -m compileall app.py src tests
python -m unittest discover -s tests -v
```

---

## 22. Actual Automated Test Results

- `python -m compileall app.py src tests` $\rightarrow$ exit code `0`.
- `python -m unittest discover -s tests -v` $\rightarrow$ **28 tests ran in `4.203s` — `OK` (28 passed, 0 failed)**:
  - `tests/test_data.py`: 7 tests lulus.
  - `tests/test_foundation.py`: 6 tests (termasuk rendering seluruh 8 halaman Streamlit via `AppTest`) lulus.
  - `tests/test_labeling.py`: 5 tests (loader, validasi, duplikat, konflik, negasi, negasi berulang, zero polarity, rating independence, stale detection) lulus.
  - `tests/test_preprocessing.py`: 10 tests (initial + advanced preprocessing, proteksi negasi, Sastrawi stemming, pelestarian label, empty flag, stale detection) lulus.

---

## 23. Known Limitations

1. **Overlap Entri InSet Lexicon Mentah (`1,142` kata):** Menggunakan InSet murni (`fajri91/InSet`) tanpa bobot kustom menyebabkan beberapa kata umum (seperti `bagus` yang bernilai `+2` di positif dan `-4` di negatif) memiliki bobot gabungan negatif (`-2`).
2. **Stopword NLTK Menghapus Kata Sentimen Pendek (`baik`, `sudah`, `lebih`):** Menyebabkan 3 ulasan positif pendek (`525`, `1345`, `1490`) menjadi kosong pasca-preprocessing lanjutan.
3. **Waktu Stemming Sastrawi:** Pemrosesan 1.809 ulasan (2.556 token unik) memakan waktu `~75.6` detik.

---

## 24. Researcher Decisions Required Before Phase 4

1. **Kelayakan Modeling untuk 5 Ulasan `final_text` Kosong (`empty_text_flag == True`):** Apakah pada Phase 4 kelima ulasan tersebut tetap disertakan pada stratified split 80:20 & TF-IDF, atau dikecualikan sebelum splitting/training (dengan pencatatan *data lineage*)?
2. **Peninjauan Overlap InSet Lexicon Mentah (Opsional):** Apakah tetap mempertahankan `fajri91/InSet` murni dengan kebijakan `sum_weights`, atau peneliti ingin mengevaluasi kebijakan konflik lain (mis. `drop_conflicts` / pengecualian stopword tertentu seperti `baik`) sebelum eksperimen final?

---

## 25. Phase 3 Acceptance Criteria Checklist

- [x] Proposal terbaru menjadi rujukan otoritatif.
- [x] File InSet Lexicon resmi terverifikasi dan `lexicon_manifest.json` tersedia.
- [x] Skor polaritas, negasi, dan 3 kelas sentimen terimplementasi tanpa rating bintang.
- [x] Cakupan leksikon dan kasus skor nol dilaporkan terpisah.
- [x] Dua teks kosong Phase 2 & tiga teks kosong Phase 3 diinvestigasi dan ditandai `empty_text_flag=True`.
- [x] Stopword NLTK + 5 stopword domain diterapkan dengan mempertahankan `tidak`, `bukan`, `belum`, `jangan`.
- [x] Stemming Sastrawi (`1.0.1`) diterapkan dan label sentimen dipertahankan utuh `100%`.
- [x] Artifact Phase 3 dan laporan JSON dihasilkan dengan checksum terverifikasi.
- [x] Halaman Pelabelan Sentimen, Preprocessing Lanjutan, dan Overview berfungsi.
- [x] Seluruh 28 automated tests lulus (`OK`).
- [x] Tidak ada implementasi Phase 4–5 (split, TF-IDF, SMOTE, training, evaluasi).

---

## 26. Phase 4 Readiness Assessment

- **Kesiapan Implementasi Teknis:** **SIAP** secara arsitektur dan artifact (`data/processed/final_preprocessed_dataset.csv` tersedia dengan `reconciliation` lengkap).
- **Kesiapan Keputusan Modeling:** **MENUNGGU KONFIRMASI PENELITI** terkait perlakuan 5 baris `empty_text_flag == True` (dan catatan overlap InSet / kata `baik` di stopword NLTK pada Bagian 24) sebelum mengeksekusi stratified split 80:20, TF-IDF, SMOTE, dan pelatihan 4 skenario di Phase 4.
