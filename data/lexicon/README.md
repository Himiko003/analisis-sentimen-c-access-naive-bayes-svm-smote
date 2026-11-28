# Dokumentasi Sumber Lexicon Sentimen Bahasa Indonesia

## 1. Sumber Utama: InSet Lexicon (Indonesia Sentiment Lexicon)
- **File**: `positive_lexicon.csv` (3.607 entri) dan `negative_lexicon.csv` (6.606 entri)
- **Sumber**: Repository resmi GitHub `fajri91/InSet` (`positive.tsv` dan `negative.tsv`)
- **Referensi Ilmiah**:
  Fajri Koto dan Gemala Y. Rahmaningtyas, *"InSet Lexicon: Evaluation of a Word List for Indonesian Sentiment Analysis in Microblogs"*, IEEE 21st International Conference on Asian Language Processing (IALP), 2017.
- **Ketentuan Penggunaan / Lisensi**:
  Repository `fajri91/InSet` tidak menyertakan file `LICENSE` eksplisit. Kamus ini dipublikasikan untuk keperluan riset dan akademik dengan mencantumkan sitasi/atribusi kepada penulis dan repository sumber.

## 2. Penyesuaian Domain (`domain_overrides.csv`)
Berisi penyesuaian eksplisit untuk kata-kata domain ulasan aplikasi seluler yang overlap di InSet mentah atau belum tercakup (seperti `keren`, `payah`, `kacau`, `akurat`, `mantap`, `bagus`, `lambat`, `kecewa`), lengkap dengan alasan dan verifikasi pada dataset asli.

## 3. Eksklusi Kata Non-Sentimen (`non_sentiment_exclusions.csv`)
Berisi daftar kata fungsi, pronomina, konjungsi, serta kata benda/kerja layanan netral domain C-Access (seperti `aplikasi`, `yang`, `dari`, `kereta`, `saldo`, `top`, `up`) yang di InSet mentah memiliki bobot polaritas namun bukan kata sentimen pada ulasan aplikasi.

## 4. Aturan Frasa Domain (`domain_phrases.csv`)
Berisi frasa keluhan negatif (seperti `tidak bisa digunakan`, `tidak bisa login`, `gagal login`, `tidak masuk`) dan frasa layanan netral (`top up`, `isi saldo`, `cek jadwal`) yang dicocokkan sebelum unigram untuk mencegah *double scoring*.

## 5. Kamus Slang & Variasi Bahasa (`slang_dict.csv`)
Berisi pemetaan kata tidak baku/singkatan yang terverifikasi pada dataset asli (`g -> tidak`, `mantab -> mantap`, `baguss -> bagus`, `mmbntu -> membantu`, `leled -> lambat`, `ngelag -> lag`, `topup -> top up`, dll.). Pemetaan `top -> bagus` telah dihapus karena merusak frasa `top up`.
