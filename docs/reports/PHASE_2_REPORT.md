# Phase 2 — Dataset Management & Initial Preprocessing Report

**Tanggal Laporan:** 2026-12-05  
**Status:** Selesai & Terverifikasi (Menunggu Review Sebelum Phase 3)

---

## 1. Executive Summary

Phase 2 telah diselesaikan dengan mempertahankan seluruh arsitektur modular Phase 1, design system, dan 8 halaman navigasi Streamlit. Seluruh konflik metodologi dari Phase 1.1 telah diselesaikan oleh peneliti dengan menetapkan proposal skripsi terbaru sebagai rujukan utama dan otoritatif (menggunakan stemming Sastrawi di Phase 3 dan mengklasifikasikan `S(d) == 0` sebagai Netral dengan pencatatan cakupan leksikon terpisah).

Dataset asli (`raw_dataset.csv`, 1.888 baris) telah disalin *byte-for-byte* ke `data/raw/raw_dataset.csv` dengan verifikasi SHA-256 yang identik. Pipeline seleksi deterministik menghasilkan **1.809 ulasan valid** (`data/interim/validated_dataset.csv`) dengan rekonsiliasi data lineage `100%` valid (`artifacts/metrics/dataset_audit.json`). Pipeline preprocessing awal menghasilkan `data/interim/initial_preprocessed_dataset.csv` (1.809 baris) beserta laporan `artifacts/metrics/initial_preprocessing_report.json`. Seluruh 18 automated tests (`unittest`) lulus tanpa error.

---

## 2. Files Created and Modified

### File Baru
- `data/raw/raw_dataset.csv` — Salinan *byte-for-byte* dataset asli.
- `data/lexicon/slang_dict.csv` — Kamus normalisasi kata tidak baku terverifikasi (93 entri).
- `src/data/loader.py` — Validasi CSV, encoding, skema kolom, tanggal, skor, dan SHA-256.
- `src/data/selection.py` — Seleksi deterministik periode 2024–2026, deduplikasi eksak, dan laporan *data lineage*.
- `src/data/crawler.py` — Crawler opsional `google-play-scraper` (`com.kci.access`) dengan ekspor CSV terpisah.
- `src/preprocessing/initial.py` — *Cleaning*, *case folding*, *tokenizing*, normalisasi slang, dan pelaporan.
- `tests/test_data.py` — Unit tests loader, selection, lineage, dan mocked crawler.
- `tests/test_preprocessing.py` — Unit tests preprocessing awal, negasi, kamus hilang, dan *stale detection*.
- `docs/reports/PHASE_2_REPORT.md` — Laporan implementasi Phase 2 ini.

### File Diperbarui
- `AGENTS.md`, `docs/METHODOLOGY.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/reports/PHASE_1_1_AUDIT_REPORT.md`, `README.md` — Pembaruan resolusi konflik metodologi dan status Phase 2.
- `src/config/settings.py` — Penambahan path `slang_dict_file`, `dataset_audit_file`, `initial_preprocessing_report_file`, serta parameter keputusan final peneliti.
- `src/data/__init__.py` & `src/preprocessing/__init__.py` — Ekspor modul Phase 2.
- `src/artifacts/manager.py` — Pembacaan laporan JSON dan deteksi *stale artifact* berbasis checksum.
- `src/ui/pages/dataset_crawling.py` — Implementasi penuh halaman Dataset & Crawling.
- `src/ui/pages/preprocessing_initial.py` — Implementasi penuh halaman Preprocessing Awal.
- `src/ui/pages/overview.py` — Integrasi status & metrik nyata Phase 2 dari `ArtifactManager`.

---

## 3. Dataset Source and Checksum Verification

- **Sumber:** `..\Skripsi_Analisis_Sentimen_CAccess_NaiveBayes_SVM_Smote\data\raw_dataset.csv`
- **Tujuan di Workspace:** `data/raw/raw_dataset.csv`
- **SHA-256 Sumber & Tujuan:** `beff30fc1eccaf101e721039749b0da7ed11c9cc746cb797013af84581c012c8` (identik *byte-for-byte*).

---

## 4. Dataset Validation Results

Hasil inspeksi `load_raw_dataset(data/raw/raw_dataset.csv)`:
- **Total baris awal:** `1,888`
- **Kolom terdeteksi:** `['content', 'score', 'date']`
- **Missing `content` (`NaN`):** `0`
- **Empty/whitespace `content`:** `0`
- **Invalid `date`:** `0`
- **Invalid `score` (di luar 1–5):** `0`
- **Rentang tanggal awal:** `2023-12-22 14:51:19` s.d. `2026-11-26 16:19:07`

---

## 5. Dataset Selection and Row Reconciliation

Urutan seleksi deterministik (`keep_first_original_order`):
1. **Dataset awal:** `1,888` baris
2. **Missing `content`:** `-0` $\rightarrow$ `1,888`
3. **Empty/whitespace `content`:** `-0` $\rightarrow$ `1,888`
4. **Invalid `date`:** `-0` $\rightarrow$ `1,888`
5. **Invalid `score`:** `-0` $\rightarrow$ `1,888`
6. **Filter periode (`2024-01-01` s.d. `2026-12-31`):** `-7` (ulasan tahun 2023) $\rightarrow$ `1,881`
7. **Deduplikasi eksak pada `content`:** `-72` $\rightarrow$ **`1,809`**

- **Status Rekonsiliasi (`reconciliation_valid`):** `True` (`1888 - (0 + 0 + 0 + 0 + 7 + 72) == 1809`).
- **Kebijakan Retensi Duplikat:** `keep_first_original_order` (mempertahankan kemunculan pertama sesuai urutan dataset asli).

---

## 6. Actual Final Dataset Count

- **Jumlah akhir dataset tervalidasi:** **`1,809` ulasan**
- **Rentang tanggal valid:** `2024-01-01 19:41:10` s.d. `2026-11-26 16:19:07`
- **Distribusi per tahun:** `2024: 766`, `2025: 711`, `2026: 332`
- **Distribusi rating bintang (metadata, bukan label sentimen):** `1: 1253`, `2: 133`, `3: 75`, `4: 40`, `5: 308`

---

## 7. Initial Preprocessing Methodology

Dilaksanakan melalui `src/preprocessing/initial.py` secara konservatif sebelum pelabelan leksikon:
1. **`clean_text`:** Menghapus URL, `@username`, angka, tanda baca/simbol non-alfabet, dan spasi berlebih sambil mempertahankan kata negasi dan ekspresi sentimen.
2. **`case_fold`:** Mengubah seluruh huruf menjadi huruf kecil (*lowercase*).
3. **`tokenize_text`:** Pemecahan token berbasis spasi, diserialisasi deterministik ke JSON array (`tokens`).
4. **`normalize_tokens`:** Pemetaan kata tidak baku menggunakan `data/lexicon/slang_dict.csv` tanpa menghapus *stopwords* dan tanpa *stemming*.

---

## 8. Before-and-After Review Examples

Sampel aktual dari `data/interim/initial_preprocessed_dataset.csv`:

- **Baris 0:**
  - `content`: `Kenapa jadi tambah jelek....tlg perbaiki lagi`
  - `cleaned_text`: `Kenapa jadi tambah jelek tlg perbaiki lagi`
  - `casefolded_text`: `kenapa jadi tambah jelek tlg perbaiki lagi`
  - `tokens`: `["kenapa", "jadi", "tambah", "jelek", "tlg", "perbaiki", "lagi"]`
  - `normalized_text`: `kenapa jadi tambah jelek tlg perbaiki lagi`
- **Baris 3:**
  - `content`: `tidak bisa msuk aplikasi ini cara gmana dh dowlaond berpa kli tetap gbisa`
  - `cleaned_text`: `tidak bisa msuk aplikasi ini cara gmana dh dowlaond berpa kli tetap gbisa`
  - `normalized_text`: `tidak bisa msuk aplikasi ini cara gmana dh dowlaond berpa kli tetap tidak bisa` *(kata negasi `tidak` dipertahankan; `gbisa` dinormalisasi menjadi `tidak bisa`)*
- **Baris 11 (terdapat angka `30` & emoji):**
  - `cleaned_text` menghapus tanda baca, angka `30`, dan emoji `👎` sambil mempertahankan frasa sentimen dan kata negasi `gak` $\rightarrow$ `tidak`.

---

## 9. Normalization Dictionary Status

- **File:** `data/lexicon/slang_dict.csv`
- **Status:** Tersedia dan diterapkan (`available = True`, `applied = True`)
- **Jumlah Entri:** `93` pasangan `slang,standard`
- **SHA-256:** `51ee843374aa78f1a6ea686b4e611c7ffd7d38fabc4da49d2a9e6ca72bb61cd0`
- **Total term dinormalisasi pada 1.809 ulasan:** `2,448` term (pada `1,121` baris).
- *(Catatan: Apabila kamus tidak ditemukan, sistem secara eksplisit menandai `applied = False`, tidak memalsukan kamus, dan mempertahankan `casefolded_text`.)*

---

## 10. Generated Artifacts

| Artifact | Path | Checksum / Ringkasan |
| :--- | :--- | :--- |
| Validated Dataset | `data/interim/validated_dataset.csv` | `1,809` baris; SHA-256: `06410976fed63917008d201fdb0999d4910256b915cdf60d2f0f9319d384c2a8` |
| Dataset Audit Report | `artifacts/metrics/dataset_audit.json` | Lineage lengkap & `reconciliation_valid: true` |
| Initial Preprocessed Dataset | `data/interim/initial_preprocessed_dataset.csv` | `1,809` baris, 7 kolom; SHA-256: `3863356b46c25db64fbfb9b36dbc85ba17054f5ea33c6f32042589b67c301702` |
| Initial Preprocessing Report | `artifacts/metrics/initial_preprocessing_report.json` | `empty_before=0`, `empty_after=2`, `normalized_terms=2448`, `time=0.0807s` |

---

## 11. UI Implementation Details

- **`src/ui/pages/dataset_crawling.py`:** Sumber dataset (Utama, Impor CSV terpisah, Crawling opsional dengan konfirmasi eksplisit), metrik ringkas, tabel *data lineage*, grafik distribusi tahun & rating bintang (dengan keterangan eksplisit bahwa rating bukan label sentimen), pratinjau berpaginasi & pencarian, serta unduhan CSV/JSON.
- **`src/ui/pages/preprocessing_initial.py`:** Status kamus normalisasi, aksi eksekusi preprocessing awal, deteksi *stale artifact*, perbandingan detail per ulasan, tabel pratinjau berpaginasi, dan unduhan CSV/JSON.
- **`src/ui/pages/overview.py`:** Menampilkan jumlah ulasan valid dan hasil preprocessing awal dari `ArtifactManager`, sambil mempertahankan *empty state* jujur untuk Phase 3–5.

---

## 12. Commands Executed

```powershell
python -c "from src.data.selection import run_dataset_selection; from src.preprocessing.initial import run_initial_preprocessing; run_dataset_selection(); run_initial_preprocessing()"
python -m compileall app.py src tests
python -m unittest discover -s tests -v
```

---

## 13. Actual Automated Test Results

- `python -m compileall app.py src tests` $\rightarrow$ exit code `0`.
- `python -m unittest discover -s tests -v` $\rightarrow$ **18 tests ran in `4.515s` — `OK` (18 passed, 0 failed)**:
  - `tests/test_data.py`: 7 tests (loader valid/missing/empty/bad columns/dirty values, selection & reconciliation, mocked crawler pagination & error).
  - `tests/test_preprocessing.py`: 5 tests (cleaning, case folding & negation preservation, phrase normalization, missing slang dictionary, deterministic & stale detection).
  - `tests/test_foundation.py`: 6 tests (imports, config, artifact empty states, 8-page registry, `app.py` & semua 8 halaman Streamlit via `AppTest`).

---

## 14. Known Limitations

1. **Teks Kosong Pasca-Cleaning (`empty_after_count = 2`):** Terdapat 2 ulasan yang hanya berisi karakter non-alfabet/angka/tanda baca (misalnya `12345` atau tanda kutip/emoji) sehingga menjadi string kosong setelah `clean_text`. Baris tersebut tetap dipertahankan dan dicatat dalam laporan agar tidak ada penghapusan diam-diam.
2. **Cakupan Kamus Slang (`93` entri):** Singkatan di luar 93 entri pada `slang_dict.csv` (misalnya `msuk`, `gmana`, `dowlaond`) belum ternormalisasi pada tahap ini karena kamus tidak dimodifikasi secara sepihak.

---

## 15. Unresolved Methodology Conflicts

**Tidak ada konflik tersisa.** Kedua konflik dari Phase 1.1 (penggunaan *stemming* Sastrawi dan klasifikasi `S(d) == 0` sebagai Netral) telah **diselesaikan oleh peneliti** sesuai proposal terbaru.

---

## 16. Phase 2 Acceptance Criteria Checklist

- [x] Dataset asli tersedia di `data/raw/raw_dataset.csv` dengan SHA-256 terverifikasi.
- [x] Validasi skema, periode 2024–2026, dan deduplikasi deterministik berfungsi (`1,888 -> 1,809`).
- [x] Laporan *data lineage* (`dataset_audit.json`) tereconciliasi penuh.
- [x] Crawler opsional tersedia dengan konfirmasi eksplisit dan ekspor terpisah.
- [x] Preprocessing awal konservatif & laporan (`initial_preprocessing_report.json`) tersedia.
- [x] Halaman Dataset & Crawling, Preprocessing Awal, dan Dashboard Overview terintegrasi.
- [x] Seluruh 18 automated tests lulus (`OK`).
- [x] Tidak ada fitur Phase 3–5 (labeling, stemming, TF-IDF, SMOTE, training, evaluasi) yang diimplementasikan.

---

## 17. Phase 3 Readiness Assessment

**SIAP (Ready for Phase 3).** Input bersih untuk Phase 3 (`data/interim/initial_preprocessed_dataset.csv`) dan keputusan metodologi final (InSet Lexicon `S(d) == 0 -> Netral` dengan pencatatan cakupan leksikon, NLTK + domain stopwords dengan mempertahankan negasi, serta Sastrawi stemming) sudah tersedia dan terverifikasi.
