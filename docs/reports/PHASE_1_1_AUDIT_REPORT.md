# Phase 1.1 — Methodology Alignment & Foundation Audit Report

**Tanggal Audit:** 2026-12-05  
**Lingkup:** Audit kesesuaian metodologi proposal terbaru, integritas dataset mentah (`raw_dataset.csv`), keselarasan konfigurasi & dokumentasi Phase 1, serta kesiapan menuju Phase 2.

---

## 1. Executive Summary

Audit Phase 1.1 telah dilakukan secara *read-only* terhadap dokumen proposal terbaru dan dataset mentah `raw_dataset.csv`, serta membandingkannya dengan seluruh artefak Phase 1 (`AGENTS.md`, `docs/*.md`, `src/config/settings.py`, `src/ui/pages/*.py`, dan `tests/test_foundation.py`).

**Temuan Utama:**
1. **Struktur & Fondasi Phase 1 Valid:** Arsitektur modular `src/`, 8 halaman Streamlit dengan `st.Page` + `st.navigation`, `ArtifactManager`, *empty states* jujur, dan seluruh 6 smoke test berjalan tanpa error.
2. **Koreksi Skema Dataset Terkonfirmasi:** Kolom tanggal pada `raw_dataset.csv` dan Tabel 3 proposal adalah `date` (bukan `at`), serta terdapat kolom `score`. `src/config/settings.py` telah diperbarui (`date_column = "date"`, `score_column = "score"`).
3. **Koreksi Cakupan Metrik & Stopword Domain:** Dokumentasi (`docs/METHODOLOGY.md`, `docs/PRD.md`, `docs/IMPLEMENTATION_PLAN.md`) dan deskripsi halaman evaluasi telah diselaraskan untuk mencakup metrik per-kelas, macro, weighted, distribusi kelas sebelum/sesudah SMOTE, waktu eksekusi training, serta stopword khusus domain pada proposal (`aplikasi`, `caccess`, `access`, `commuter`, `kci`).
4. **Dua Konflik Metodologi Terdeteksi (Memerlukan Keputusan Peneliti):**
   - **Konflik A (Stemming):** Proposal BAB III mencantumkan *stemming* Sastrawi, sedangkan keputusan sebelumnya menyatakan *tanpa stemming*.
   - **Konflik B (Sampel *Unlabeled* / Skor Nol):** Proposal BAB III Tabel 5 mengategorikan seluruh `S(d) = 0` sebagai `Netral` untuk pemodelan, sedangkan aturan audit mensyaratkan pembedaan antara *matched-zero neutral* dan *unlabeled* (tanpa kecocokan leksikon) serta pengecualian *unlabeled* dari training.

---

## 2. Research Proposal Sections Inspected

Dokumen yang diinspeksi (read-only):
- `C:\Tugas\Semester 7\Seminar Proposal\Proposal\Andhika Razan W_20230801117_Proposal Draft_Analisis Sentimen Ulasan Pengguna Aplikasi C-Access pada Google Play Store Menggunakan Perbandingan Algoritma Naive Bayes dan Support Vector Machine dengan SMOTE.docx` (diperbarui `2026-12-05 15:40:32`).

Bagian yang diperiksa:
- **BAB I — Tujuan dan Manfaat Penelitian** (paragraf `[117]`–`[123]`) dan **Lingkup Tugas Akhir / Batasan Masalah** (`[124]`–`[135]`).
- **BAB I — Kerangka Berpikir** (`[136]`–`[144]`).
- **BAB III — Rencana Penelitian & Skenario Pengujian** (`[390]`–`[405]`).
- **BAB III — Teknik Pengumpulan Data & Tabel 3** (`[406]`–`[464]`).
- **BAB III — Preprocessing & Tabel 4** (`[465]`–`[501]`).
- **BAB III — Pelabelan Sentimen (InSet Lexicon) & Tabel 5** (`[502]`–`[523]`).
- **BAB III — Pembagian Data (80:20 Stratified), TF-IDF, dan SMOTE** (`[524]`–`[537]`).
- **BAB III — Evaluasi Model & Perancangan Dashboard** (`[579]`–`[611]`).

---

## 3. Methodology Comparison Table

| Aspek Metodologi | Proposal Terbaru (`.docx`) | Dokumentasi & Config Phase 1 (Setelah Audit) | Keputusan Sebelumnya (Prompt 1.1) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Package Name & Sumber** | `com.kci.access`, Google Play Store (`google-play-scraper`, ID) | `com.kci.access` di `settings.py` | Sama | **Selaras** |
| **Periode Penelitian** | Tahun 2024–2026 (`1.888` awal $\rightarrow$ `1.881` periode) | `2024–2026` di `settings.py` | Sama | **Selaras** |
| **Skema Kolom Dataset** | `Content`, `Score`, `Date` (`[409]`–`[412]`) | `content`, `score`, `date` (diperbaiki dari `at`) | — | **Diperbaiki** |
| **Preprocessing Awal** | Cleaning, Case Folding, Tokenizing, Normalisasi sebelum pelabelan | Sama (Phase 2) | Light initial cleaning sebelum labeling | **Selaras** |
| **Pelabelan Sentimen** | InSet Lexicon + penanganan negasi (`S(d) > 0`, `< 0`, `= 0`), tanpa rating bintang | InSet Lexicon, membedakan *matched-zero neutral* vs *unlabeled* | Tidak pakai rating; bedakan *neutral* vs *unlabeled* | **Konflik B** |
| **Stopword Removal** | NLTK Indonesia + stopword domain (`aplikasi`, `caccess`, `access`, `commuter`, `kci`), pertahankan kata negasi | Diperbarui di `METHODOLOGY.md` sesuai proposal | Pertahankan kata negasi | **Selaras** |
| **Stemming** | Sastrawi (`[481]`–`[482]`, Tabel 4) setelah pelabelan | Dicatat di `METHODOLOGY.md` dengan penanda konflik | **Tanpa stemming** (*No stemming*) | **Konflik A** |
| **Split Data & TF-IDF** | Stratified 80:20; TF-IDF fit hanya pada train | `train_size=0.80`, `test_size=0.20`, `stratify=True`, train-only fit | Sama | **Selaras** |
| **SMOTE** | Hanya pada train set setelah TF-IDF; tidak pada test set | Sama | Sama | **Selaras** |
| **4 Skenario Model** | NB, NB+SMOTE, SVM, SVM+SMOTE pada test set identik | Sama | Sama | **Selaras** |
| **Hyperparameter Model** | Tidak dirinci nilai spesifik di proposal | Ditandai sebagai *proposed defaults* (`ProposedModelConfig`) | Tandai sebagai *proposed defaults* | **Selaras** |
| **Metrik Evaluasi** | Accuracy, Macro Precision/Recall, Macro F1 (utama), Confusion Matrix | Ditambah per-class & weighted metrics, distribusi SMOTE, waktu training | Seluruh metrik evaluasi lengkap | **Diperbaiki** |

---

## 4. Confirmed Research Decisions

Keputusan berikut telah terkonfirmasi konsisten antara proposal terbaru, `AGENTS.md`, dan dokumentasi Phase 1:
1. **Objek & Periode:** Ulasan aplikasi C-Access (`com.kci.access`) periode **2024–2026**.
2. **Integritas Label:** Rating bintang (`score`) **tidak** digunakan sebagai label sentimen; pelabelan menggunakan **InSet Lexicon** sebagai label referensi evaluasi.
3. **Urutan Pipeline Teks:** *Initial preprocessing* (cleaning, case folding, tokenizing, normalisasi) dilakukan **sebelum** pelabelan leksikon; *main preprocessing* (stopword removal NLTK + domain stopwords dengan mempertahankan kata negasi) dilakukan **setelah** pelabelan leksikon.
4. **Anti-Data-Leakage:** Stratified train-test split **80:20** dengan *random seed* terkonfigurasi (`42` sebagai *proposed default*); TF-IDF di-fit hanya pada data latih; SMOTE diterapkan hanya pada data latih setelah TF-IDF; keempat skenario diuji pada data uji yang identik.
5. **Empat Skenario & Metrik Utama:** NB tanpa SMOTE, NB dengan SMOTE, SVM tanpa SMOTE, SVM dengan SMOTE; **Macro F1-score** sebagai metrik pembanding utama karena ketidakseimbangan kelas, dilengkapi Accuracy, per-class & Macro/Weighted Precision/Recall/F1, Confusion Matrix, distribusi kelas sebelum/sesudah SMOTE, dan waktu eksekusi training.

---

## 5. Unresolved Methodology Conflicts *(RESOLVED BY RESEARCHER)*

> **Status Pembaruan:** Kedua konflik di bawah ini telah **diselesaikan oleh peneliti** dengan menetapkan **proposal skripsi terbaru** sebagai rujukan utama dan otoritatif:
> 1. **Konflik A — RESOLVED:** Menggunakan **stemming Sastrawi** pada preprocessing lanjutan (Phase 3), sesuai proposal BAB III.
> 2. **Konflik B — RESOLVED:** Mengklasifikasikan seluruh ulasan berskor nol (`S(d) = 0`) sebagai **Netral** sesuai Tabel 5 proposal terbaru, tanpa mengecualikan sampel yang tidak memiliki kecocokan leksikon (cakupan leksikon dicatat terpisah untuk transparansi).

Catatan historis audit:

Dua konflik berikut **tidak** diputuskan secara sepihak dan memerlukan konfirmasi peneliti sebelum implementasi Phase 3:

1. **Konflik A — Penggunaan Stemming (Sastrawi vs Tanpa Stemming):**
   - **Proposal BAB III (`[143]`, `[481]`–`[482]`, Tabel 4):** Secara eksplisit menggunakan *stemming* **Sastrawi** pada tahap preprocessing lanjutan.
   - **Keputusan Sebelumnya (Audit Brief Section 2):** Menyatakan *"No stemming."*
   - **Dampak:** Mengubah representasi fitur TF-IDF pada Phase 3–4.
2. **Konflik B — Perlakuan Sampel `S(d) = 0` vs *Unlabeled*:**
   - **Proposal BAB III Tabel 5 (`[510]`–`[523]`):** Mengategorikan seluruh ulasan dengan `S(d) = 0` sebagai **Netral** dan mengikutsertakannya dalam pemodelan 3 kelas.
   - **Aturan Audit (Section 2 & 4):** Mewajibkan pembedaan antara *matched-zero neutral* (cocok entri leksikon dengan jumlah skor 0) dan *unlabeled* (tidak ada token yang cocok di leksikon), serta mengecualikan sampel *unlabeled* dari pelatihan model.
   - **Dampak:** Mengubah jumlah sampel berlabel, distribusi kelas sebelum SMOTE, dan komposisi data latih/uji.

---

## 6. Actual Dataset Audit Statistics

Audit *read-only* dilakukan pada:
`C:\Tugas\Semester 7\Seminar Proposal\Projek\Skripsi_Analisis_Sentimen_CAccess_NaiveBayes_SVM_Smote\data\raw_dataset.csv`

| Metrik Audit | Nilai Aktual | Catatan |
| :--- | :--- | :--- |
| **Total baris** | `1,888` | Sesuai referensi historis (`1,888`) |
| **Nama kolom** | `['content', 'score', 'date']` | Kolom tanggal bernama `date` |
| **Missing `content` (`NaN`)** | `0` | Tidak ada nilai null |
| **Empty/whitespace `content`** | `0` | Tidak ada string kosong |
| **Exact duplicate `content`** | `72` | Baris duplikat di luar kemunculan pertama |
| **Unique `content` (keseluruhan)** | `1,816` | Sesuai referensi historis (`1,816`) |
| **Tanggal ulasan paling awal** | `2023-12-22 14:51:19` | Terdapat ulasan akhir tahun 2023 |
| **Tanggal ulasan paling akhir** | `2026-11-26 16:19:07` | Sesuai cakupan akhir 2026 |
| **Jumlah ulasan per tahun (1.888 baris)** | `2023: 7`, `2024: 797`, `2025: 744`, `2026: 340` | Periode 2024–2026 = `1,881` baris |
| **Jumlah ulasan unik per tahun (1.816 unik)** | `2023: 7`, `2024: 766`, `2025: 711`, `2026: 332` | Periode 2024–2026 unik = `1,809` baris |

**Penjelasan Angka:**
- Filter periode **2024–2026** dari 1.888 baris menyaring 7 ulasan tahun 2023 sehingga menghasilkan **1.881 baris** (sesuai angka pada proposal `[464]` dan `[535]`).
- Deduplikasi berdasarkan `content` pada 1.888 baris menghasilkan **1.816 ulasan unik** (sesuai referensi historis 1.816), sedangkan kombinasi filter periode 2024–2026 + deduplikasi `content` menghasilkan **1.809 ulasan unik**. Urutan kedua langkah ini perlu dicatat eksplisit pada *data lineage* di Phase 2.

---

## 7. Dataset Integrity Checksum

- **File:** `..\Skripsi_Analisis_Sentimen_CAccess_NaiveBayes_SVM_Smote\data\raw_dataset.csv`
- **SHA-256:** `beff30fc1eccaf101e721039749b0da7ed11c9cc746cb797013af84581c012c8`
- **Status:** Tidak dimodifikasi, tidak ditimpa, dan tidak dilakukan crawling ulang.

---

## 8. Documentation Corrections

Koreksi terkonfirmasi yang telah diterapkan:
1. **`src/config/settings.py`:** Memperbaiki `date_column` dari `"at"` menjadi `"date"` dan menambahkan `score_column = "score"`.
2. **`docs/METHODOLOGY.md`:** Menambahkan stopword domain dari proposal (`aplikasi`, `caccess`, `access`, `commuter`, `kci`), pembedaan 4 kategori pada pelabelan leksikon (positif, negatif, *matched-zero neutral*, *unlabeled*), daftar lengkap metrik evaluasi, serta bagian khusus konflik metodologi untuk ditinjau peneliti.
3. **`docs/PRD.md`:** Menyelaraskan `FR-07` dengan seluruh metrik evaluasi (per-class, macro, weighted, distribusi SMOTE, waktu eksekusi).
4. **`docs/IMPLEMENTATION_PLAN.md`:** Menyelaraskan deliverables Phase 3 dan Phase 5 dengan temuan audit.
5. **`src/ui/pages/evaluation_comparison.py`:** Memperbarui deskripsi subjudul halaman agar mencantumkan seluruh metrik evaluasi yang direncanakan.
6. **`tests/test_foundation.py`:** Menambahkan assertion untuk `score_column == "score"` dan `date_column == "date"`.

---

## 9. Files Modified

- `src/config/settings.py`
- `docs/METHODOLOGY.md`
- `docs/PRD.md`
- `docs/IMPLEMENTATION_PLAN.md`
- `src/ui/pages/evaluation_comparison.py`
- `tests/test_foundation.py`
- `docs/reports/PHASE_1_1_AUDIT_REPORT.md` *(dokumen baru)*

---

## 10. Actual Test Results

1. **Bytecode Compilation (`python -m compileall app.py src tests`):**
   - Exit code: `0` (seluruh file `app.py`, `src/`, dan `tests/` terkompilasi tanpa error sintaks).
2. **Automated Smoke Tests (`python -m unittest discover -s tests -v`):**
   - Total dijalankan: **6 tests** (termasuk 8 subtests halaman Streamlit) dalam **`2.542s`**.
   - Hasil: **OK (6 passed, 0 failed)**:
     - `test_all_packages_importable` — `ok`
     - `test_artifact_manager_reports_empty_state_honestly` — `ok`
     - `test_research_config_matches_methodology` — `ok`
     - `test_all_eight_pages_render_without_exception` (8 halaman via `AppTest`) — `ok`
     - `test_app_entry_point_runs_without_exception` — `ok`
     - `test_navigation_registry_has_eight_unique_pages` — `ok`

---

## 11. Updated Implementation Roadmap

Roadmap 5 fase pada [docs/IMPLEMENTATION_PLAN.md](file:///c:/Tugas/Semester%207/Seminar%20Proposal/Projek/new/docs/IMPLEMENTATION_PLAN.md) dipertahankan karena telah mencakup seluruh batas fase, dependensi, dan kriteria penerimaan:
- **Phase 1 (Selesai) & Phase 1.1 (Selesai):** Fondasi arsitektur, dokumentasi, dan audit keselarasan metodologi.
- **Phase 2:** Akuisisi/pemuatan dataset ke `data/raw/`, validasi periode `2024–2026`, pemeriksaan null & duplikat `content` dengan *data lineage*, serta *initial preprocessing*.
- **Phase 3:** Pelabelan InSet Lexicon + negasi (dengan pembedaan *matched-zero neutral* vs *unlabeled* sesuai keputusan konflik) dan *main preprocessing* (NLTK + domain stopwords + pertahankan negasi; opsi Sastrawi stemming sesuai konfirmasi final).
- **Phase 4:** Stratified split 80:20, TF-IDF (train-only fit), SMOTE (train-only setelah TF-IDF), dan pelatihan 4 skenario model.
- **Phase 5:** Evaluasi lengkap (Accuracy, per-class/Macro/Weighted Precision/Recall/F1, Confusion Matrix, distribusi SMOTE, waktu training), visualisasi, dan integrasi akhir.

---

## 12. Phase 2 Readiness Assessment

- **Kesiapan Teknis:** **SIAP (Ready for Phase 2)**. Seluruh fondasi modul, konfigurasi skema kolom aktual (`content`, `score`, `date`), logging, artifact manager, UI skeleton 8 halaman, dan smoke test telah terverifikasi.
- **Catatan Pra-Phase 3:** Phase 2 dapat langsung dikerjakan setelah disetujui, karena dua konflik metodologi yang ditemukan (Konflik A: Stemming Sastrawi vs Tanpa Stemming; Konflik B: Perlakuan sampel *unlabeled*) berada pada cakupan **Phase 3** dan tidak menghambat implementasi Phase 2 (validasi dataset & preprocessing awal).
