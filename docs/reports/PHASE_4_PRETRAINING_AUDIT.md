# Phase 4 — Pre-Training Audit Report

**Tanggal Audit:** 2026-12-05  
**Status Audit:** Lulus & Terverifikasi (Siap Melanjutkan Implementasi Phase 4)

---

## 1. Tujuan Audit

Audit pra-pelatihan (*pre-training audit*) ini dilakukan sebelum implementasi dan eksekusi pelatihan model pada Phase 4 untuk memastikan:
1. Kelayakan dataset pemodelan (*modeling eligibility*) terkait 5 baris ber-`final_text` kosong.
2. Integritas sumber, rekonsiliasi jumlah entri, kebijakan tumpang tindih (`sum_weights`), batas klausa negasi, dan cakupan frasa multi-kata pada **InSet Lexicon**.

---

## 2. Empty Final Text Resolution (`final_preprocessed_dataset.csv`)

Inspeksi terhadap `data/processed/final_preprocessed_dataset.csv`:
- **Total baris awal (Phase 3):** `1,809`
- **Distribusi sentimen sebelum eksklusi:** `Negatif = 1,349`, `Positif = 360`, `Netral = 100`
- **Baris dengan `final_text` kosong / null / whitespace-only:** `5` baris

| Indeks / ID | `content` | `normalized_text` | `sentiment_label` | `sentiment_score` | Alasan Eksklusi |
| :---: | :--- | :--- | :---: | :---: | :--- |
| `525` | `sudah lebih baik dari sebelumnya` | `sudah lebih baik dari sebelumnya` | `Positif` | `1.0` | Seluruh token terhapus oleh NLTK Indonesian stopwords |
| `1328` | `👎👎👎...` | *(kosong)* | `Netral` | `0.0` | Hanya berisi emoji (kosong sejak Phase 2 cleaning) |
| `1345` | `Baik` | `baik` | `Positif` | `2.0` | Token `baik` terhapus oleh NLTK Indonesian stopwords |
| `1348` | `' ' ' '` | *(kosong)* | `Netral` | `0.0` | Hanya berisi tanda kutip & spasi (kosong sejak Phase 2 cleaning) |
| `1490` | `Sudah lebih baik` | `sudah lebih baik` | `Positif` | `4.0` | Seluruh token terhapus oleh NLTK Indonesian stopwords |

**Kebijakan Kelayakan Modeling (Tambahan Keputusan Teknis Kualitas Data):**
- Karena proposal skripsi tidak merinci penanganan teks yang menjadi kosong setelah preprocessing lanjutan, ditetapkan kebijakan teknis: mengeksklusikan **hanya** 5 baris ber-`final_text` kosong tersebut sebelum *train-test splitting* (`data/processed/modeling_dataset.csv`), karena baris kosong akan menghasilkan vektor TF-IDF nol murni tanpa informasi fitur kata.
- Seluruh artefak Phase 1–3 (`raw_dataset.csv`, `validated_dataset.csv`, `initial_preprocessed_dataset.csv`, `labeled_dataset.csv`, `final_preprocessed_dataset.csv`) tetap dipertahankan utuh tanpa perubahan label.
- **Tidak ada** ulasan non-kosong yang dikecualikan meskipun tidak memiliki kecocokan leksikon (`38` ulasan tetap dipertahankan sebagai `Netral`).
- **Jumlah dataset pemodelan (`modeling_dataset.csv`):** **`1,804`** ulasan (`1,809 - 5`).
- **Distribusi sentimen setelah eksklusi:** `Negatif = 1,349`, `Positif = 357`, `Netral = 98`.
- **Pengamatan tambahan:** Pada `1,804` baris layak modeling, seluruh `content` asli unik (`0` duplikat `content`), namun terdapat `125` baris yang memiliki `final_text` identik dengan baris lain setelah stopword removal & stemming — hal ini akan diaudit pada saat *stratified split* antara train dan test set.

---

## 3. InSet Lexicon Integrity Audit

### 3.1 Rekonsiliasi Jumlah Entri (Upstream GitHub vs Lokal)

Perbandingan langsung antara repository resmi `fajri91/InSet` (commit `9cb9d2971c575d64f4f0ed13c35048095f072a5b`, file `positive.tsv` & `negative.tsv` ber-header `word\tweight`) dengan file lokal (`data/lexicon/positive_lexicon.csv` & `negative_lexicon.csv`):

| Tahap / File | Positif | Negatif | Catatan Rekonsiliasi |
| :--- | :---: | :---: | :--- |
| **Upstream Mentah (`positive.tsv` / `negative.tsv`)** | `3,609` | `6,609` | Header `word\tweight`, `0` entri `word` kosong/null |
| **Normalisasi Huruf Kecil + Deduplikasi Internal** | `-2` | `-3` | Penjelasan rinci di bawah |
| **File Lokal (`positive_lexicon.csv` / `negative_lexicon.csv`)** | **`3,607`** | **`6,606`** | Set kata unik identik 100% dengan upstream (*case-insensitive*) |
| **Tumpang Tindih Lintas File (*Cross-File Overlap*)** | \multicolumn{2}{c|}{`1,142` kata} | Kata muncul di daftar positif maupun negatif |
| **Total Entri Unik Gabungan (`3.607 + 6.606 - 1.142`)** | \multicolumn{2}{c|}{**`9,071`**} | Dihitung oleh `load_inset_lexicon` |

**Rincian Duplikat & Konflik Internal Upstream (5 Pasangan):**
1. **`positive.tsv` (2 duplikat *case-insensitive*, tanpa konflik bobot):**
   - `'karena Allah'` (`+2`) & `'karena allah'` (`+2`) $\rightarrow$ dipertahankan `1` entri (`+2`).
   - `'hamba Allah'` (`+3`) & `'hamba allah'` (`+3`) $\rightarrow$ dipertahankan `1` entri (`+3`).
2. **`negative.tsv` (3 duplikat *case-insensitive* dengan konflik bobot internal):**
   - `'gila'` (`-4` dan `-5`) $\rightarrow$ dipertahankan kemunculan pertama (`-4`).
   - `'iri'` (`-4` dan `-5`) $\rightarrow$ dipertahankan kemunculan pertama (`-4`).
   - `'anda'` (`-1`) dan `'Anda'` (`-4`) $\rightarrow$ dipertahankan kemunculan pertama (`-1`).

### 3.2 Verifikasi Kebijakan Konflik `sum_weights`

- Pada `src/labeling/lexicon.py`, ketika suatu token muncul di daftar positif maupun negatif (`1,142` kata), `sum_weights` menghitung `float(pos_entries[term] + neg_entries[term])`.
- Setiap file telah melalui deduplikasi internal terlebih dahulu (`0` duplikat internal pada file lokal), sehingga tidak terjadi *double counting* atau *silent overwriting*.
- **Status:** `sum_weights` dipertahankan sebagai **pilihan implementasi teknis terdokumentasi**, dan **tidak** diklaim sebagai aturan resmi dari penulis asli InSet.

### 3.3 Verifikasi Batas Klausa, Negasi, dan Entri Multi-Kata

1. **Batas Tanda Baca vs Batas Klausa:**
   - Pada Phase 2, fungsi `clean_text` menghapus seluruh tanda baca sebelum masuk ke Phase 3. Oleh karena itu, ketika `run_sentiment_labeling` memproses `normalized_text`, token tanda baca (`,`, `.`, `!`, dll.) **tidak lagi tersedia** di teks input.
   - Pembatasan ruang lingkup negasi pada data aktual hanya bertumpu pada **konjungsi kontras leksikal** (`tapi`, `tetapi`, `namun`, `melainkan`, `sedangkan`, `padahal`) serta batas `negation_window = 2`. Hal ini dicatat secara jujur tanpa mengklaim pemotongan berbasis tanda baca terjadi pada `normalized_text` aktual.
2. **Entri Leksikon Multi-Kata (*Multi-Word Entries*):**
   - File `positive_lexicon.csv` memuat **`238`** entri multi-kata (mis. `jalan terbuka`, `kasih sayang`), dan `negative_lexicon.csv` memuat **`500`** entri multi-kata (mis. `putus tali gantung`, `tidak segan`).
   - Implementasi Phase 3 saat ini menggunakan pencocokan token unigram (`normalized_text.split()`), yang selaras dengan deskripsi Proposal Bagian 3.6 (*"mencocokkan setiap token dalam teks ulasan"*). Akibatnya, entri multi-kata di InSet tidak dicocokkan sebagai frasa gabungan.
   - Kondisi ini merupakan keterbatasan metode token unigram yang terdokumentasi dan **bukan** cacat implementasi diam-diam; logika Phase 3 tidak diubah sebelum pelatihan.

---

## 4. Kesimpulan Kelayakan Pra-Pelatihan

- Tidak ditemukan cacat implementasi material (*material implementation defect*) yang menghalangi Phase 4.
- Seluruh proses Phase 4 (eksklusi 5 teks kosong ke `modeling_dataset.csv`, stratified split 80:20, TF-IDF train-only, SMOTE train-only, pelatihan 4 skenario, dan evaluasi) **layak dilanjutkan**.
