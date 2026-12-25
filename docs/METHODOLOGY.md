# Metodologi Penelitian

Dokumen ini merangkum 18 tahapan metodologi penelitian yang wajib diikuti secara ketat oleh seluruh modul aplikasi.

---

## 1. Alur Tahapan Metodologi (18 Langkah)

1. **Pengumpulan Data:** Mengumpulkan ulasan pengguna aplikasi **C-Access** dari Google Play Store.
2. **Target Aplikasi:** Menggunakan *package name* resmi `com.kci.access`.
3. **Dataset Awal:** Dataset awal berdasarkan pemeriksaan sebelumnya berjumlah **1.888 ulasan** (akan divalidasi ulang secara programatik saat dimuat).
4. **Seleksi Periode Penelitian:** Memfilter ulasan pada rentang tahun **2024–2026**. Jumlah yang diharapkan berdasarkan pemeriksaan sebelumnya adalah **1.881 ulasan** — wajib divalidasi ulang dari dataset aktual.
5. **Pemeriksaan Kualitas Data:** Memeriksa dan menangani data kosong (*null*/kosong) serta duplikasi berdasarkan atribut `content`.
6. **Preprocessing Awal:**
   - *Cleaning* (penghapusan URL, mention, simbol, angka tidak relevan, spasi berlebih).
   - *Case folding* (konversi ke huruf kecil).
   - *Tokenizing* (pemecahan teks menjadi token kata).
   - Normalisasi kata tidak baku / *slang* ke bentuk baku bahasa Indonesia.
7. **Pelabelan Sentimen (Lexicon-Based):** Menggunakan **InSet Lexicon** (Indonesia Sentiment Lexicon).
8. **Perhitungan Skor Polaritas:** Menghitung total bobot leksikon pada setiap ulasan dengan mekanisme **penanganan kata negasi** (membalik atau memodifikasi polaritas kata setelah kata negasi).
9. **Kategorisasi Sentimen & Penanganan Kasus Skor Nol (Keputusan Final Peneliti):**
   - `S(d) > 0` $\rightarrow$ **Positif**
   - `S(d) < 0` $\rightarrow$ **Negatif**
   - `S(d) == 0` $\rightarrow$ **Netral** (sesuai Tabel 5 proposal terbaru). Ulasan berskor nol tidak dikecualikan dari dataset meskipun tidak memiliki kecocokan entri leksikon; namun, cakupan kecocokan leksikon (*lexicon coverage*: *matched-zero* vs *unmatched-zero*) dicatat terpisah untuk transparansi penelitian.
   *(Catatan: Rating bintang Play Store tidak digunakan sebagai dasar label).*
10. **Preprocessing Lanjutan (Keputusan Final Peneliti):**
    - *Stopword removal* menggunakan korpus **NLTK** ditambah stopword khusus domain (`aplikasi`, `caccess`, `access`, `commuter`, `kci` sesuai proposal BAB III) dengan **mempertahankan kata negasi** agar makna sentimen tidak hilang.
    - *Stemming* menggunakan **Sastrawi** (sesuai proposal BAB III dan konfirmasi final peneliti).
11. **Pembagian Data (*Data Splitting*):** *Stratified train-test split* dengan rasio **80:20** (80% data latih, 20% data uji) berdasarkan distribusi kelas sentimen.
12. **Ekstraksi Fitur:** Pembobotan kata menggunakan **TF-IDF** (*fit* hanya pada data latih, *transform* pada data latih dan data uji).
13. **Penanganan Ketidakseimbangan Kelas:** Penerapan **SMOTE** (*Synthetic Minority Over-sampling Technique*) **hanya pada data latih setelah transformasi TF-IDF**. Data uji tidak disentuh oleh SMOTE.
14. **Pelatihan Model (4 Skenario):**
    - Skenario 1: **Naive Bayes tanpa SMOTE**
    - Skenario 2: **Naive Bayes dengan SMOTE**
    - Skenario 3: **Support Vector Machine (SVM) tanpa SMOTE**
    - Skenario 4: **Support Vector Machine (SVM) dengan SMOTE**
15. **Pengujian Konsisten:** Pengujian keempat skenario menggunakan **data uji yang sama persis**.
16. **Metrik Evaluasi:**
    - *Accuracy*
    - *Per-class Precision, Recall, dan F1-score*
    - *Macro Precision, Macro Recall, dan Macro F1-score*
    - *Weighted Precision, Weighted Recall, dan Weighted F1-score*
    - *Confusion Matrix*
    - Distribusi kelas sebelum dan sesudah SMOTE
    - Waktu eksekusi pelatihan (*training execution time*)
17. **Metrik Pembanding Utama:** **Macro F1-score** dijadikan metrik utama dalam membandingkan performa antar algoritma dan dampak SMOTE (karena sensitif terhadap keseimbangan performa di seluruh kelas).
18. **Visualisasi & Analisis:** Penyajian grafik perbandingan skenario, distribusi kelas sebelum/sesudah SMOTE, *confusion matrix*, dan analisis temuan eksperimen.

---

## 2. Parameter Usulan (*Proposed Defaults*)

Parameter teknis berikut bersifat **usulan awal** untuk mendukung implementasi terstruktur dan dapat disesuaikan pada fase eksperimen setelah validasi pembimbing/skripsi:

| Komponen | Parameter Usulan | Status |
| :--- | :--- | :--- |
| Random State | `42` | Usulan awal |
| Negation Window (InSet) | `2` token (reset pada konjungsi kontras/tanda baca) | Usulan teknis awal |
| InSet Cross-File Conflict Policy | `sum_weights` (`weight_pos + weight_neg`) | Usulan teknis awal |
| TF-IDF `ngram_range` | `(1, 1)` atau `(1, 2)` | Usulan awal |
| TF-IDF `max_features` | `None` / `5000` (dapat dikonfigurasi) | Usulan awal |
| Naive Bayes | `MultinomialNB(alpha=1.0)` | Usulan awal |
| Support Vector Machine | `SVC(kernel='linear', C=1.0, random_state=42)` | Usulan awal |
| SMOTE `k_neighbors` | `5`, `sampling_strategy='auto'`, `random_state=42` | Usulan awal |

---

## 3. Keterbatasan Metode Pelabelan Otomatis

1. **Label Referensi Evaluasi:** Label yang dihasilkan oleh InSet Lexicon berperan sebagai **label referensi evaluasi**, bukan *ground truth* absolut yang diverifikasi oleh anotator manusia.
2. **Ulasan Skor Nol (`S(d) == 0`) vs *Unlabeled*:** Ulasan dapat memperoleh skor nol karena bobot kata positif dan negatif saling meniadakan (*matched-zero neutral*), atau karena tidak ada satu pun token yang cocok dengan entri leksikon (*unlabeled / out-of-vocabulary*). Keduanya wajib dibedakan secara eksplisit dalam pelaporan.
3. **Sarkasme & Konteks Implisit:** Pendekatan *lexicon-based* memiliki keterbatasan dalam menangkap sarkasme atau keluhan implisit yang tidak mengandung kata emosional eksplisit.

---

## 4. Resolusi Konflik Metodologi (Resolved by Researcher)

Kedua konflik metodologi yang diidentifikasi pada audit Phase 1.1 telah **diputuskan secara resmi oleh peneliti** dengan menjadikan **proposal skripsi terbaru sebagai rujukan utama dan otoritatif**:

1. **Penggunaan Stemming Sastrawi — RESOLVED:** Menggunakan **stemming Sastrawi** pada tahap preprocessing lanjutan (Phase 3), sesuai proposal BAB III.
2. **Perlakuan Ulasan Berskor Nol (`S(d) = 0`) — RESOLVED:** Seluruh ulasan dengan `S(d) == 0` diklasifikasikan sebagai **Netral** sesuai Tabel 5 proposal terbaru dan **tidak dikecualikan** dari pelatihan/evaluasi meskipun tidak memiliki kecocokan leksikon. Cakupan leksikon (*lexicon coverage*) dicatat terpisah untuk transparansi penelitian.
