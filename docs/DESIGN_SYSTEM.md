# Design System — Modern Academic Analytics Dashboard

Dokumen ini mendefinisikan standar visual dan komponen UI untuk seluruh halaman Streamlit agar konsisten, bersih, dan layak dipresentasikan sebagai dashboard penelitian akademik.

---

## 1. Konsep Visual

- **Tema:** Modern Academic Analytics Dashboard
- **Karakteristik:** Profesional, terstruktur, berfokus pada keterbacaan data dan ketertelusuran proses penelitian.
- **Orientasi:** *Desktop-first* dengan tata letak responsif berbasis grid Streamlit (`columns`, `container`).
- **Aturan Kebersihan UI:**
  - Hindari penggunaan emoji berlebihan.
  - Hindari elemen dekoratif yang tidak berkaitan dengan penelitian.
  - Gunakan *empty state* yang informatif apabila tahapan penelitian belum menghasilkan artifact.
  - Jangan menampilkan metrik atau grafik dummy yang menyerupai hasil eksperimen aktual.

---

## 2. Palet Warna (*Color Tokens*)

| Token | Hex | Penggunaan |
| :--- | :--- | :--- |
| `navy_primary` | `#0F172A` | Teks utama, sidebar gelap/judul utama, header penting |
| `navy_secondary` | `#1E293B` | Subjudul, elemen penekanan sekunder |
| `blue_accent` | `#1D4ED8` | Aksen primer, tombol utama, tautan aktif, indikator progres |
| `blue_soft` | `#EFF6FF` | Latar belakang *callout* informasi, *badge* fase aktif |
| `white_surface` | `#FFFFFF` | Latar belakang kartu (*card*), kontainer konten |
| `slate_bg` | `#F8FAFC` | Latar belakang halaman utama (*app background*) |
| `slate_border` | `#CBD5E1` | Garis tepi kartu, tabel, dan pemisah (*divider*) |
| `slate_muted` | `#64748B` | Teks sekunder, keterangan, timestamp, *empty state* |
| `status_success` | `#0F766E` | Status tahap selesai (*Completed*) |
| `sentiment_positive` | `#16A34A` | Kategori Sentimen Positif pada grafik |
| `sentiment_negative` | `#DC2626` | Kategori Sentimen Negatif pada grafik |
| `sentiment_neutral` | `#64748B` | Kategori Sentimen Netral pada grafik |
| `status_warning` | `#B45309` | Peringatan metodologi / catatan keterbatasan |
| `status_pending` | `#475569` | Status tahap belum dijalankan (*Not Started*) |

---

## 3. Tipografi & Hierarki

- **Font Family:** Sans-serif modern (`Inter`, `-apple-system`, `BlinkMacSystemFont`, `Segoe UI`, `sans-serif`) dan Monospace (`JetBrains Mono`, `Consolas`, `monospace`) untuk angka metrik, path file, dan kode.
- **Skala Ukuran:**
  - **Page Title:** `1.75rem` (28px), `font-weight: 700`, warna `navy_primary`.
  - **Section Heading:** `1.15rem` (18px), `font-weight: 600`, warna `navy_secondary`.
  - **Card Title / Label:** `0.875rem` (14px), `font-weight: 600`, warna `navy_secondary`.
  - **Body Text:** `0.95rem` (15px), `line-height: 1.6`, warna `#334155`.
  - **Caption / Metadata:** `0.8rem` (13px), warna `slate_muted`.

---

## 4. Komponen Reusable (`src/ui/components.py`)

1. **`render_page_header(title, subtitle, stage_label, status)`**
   Menampilkan judul halaman, deskripsi singkat tujuan tahap penelitian, serta *badge* status tahap (`Belum Dijalankan`, `Dalam Pengembangan`, `Tersedia`).
2. **`render_empty_state(title, description, next_action, expected_artifacts)`**
   Menampilkan kartu *empty state* terstruktur apabila hasil/artifact suatu tahap belum tersedia, menjelaskan mengapa data belum ada dan apa yang akan tampil setelah dijalankan.
3. **`render_section_card(title, body_html)` / `section_container()`**
   Kontainer putih dengan border `1px solid #CBD5E1`, *border-radius* `10px`, dan padding konsisten.
4. **`render_methodology_notice(title, message, variant)`**
   Kotak informasi (*callout*) untuk mengingatkan aturan integritas penelitian (misalnya: pelabelan menggunakan InSet Lexicon bukan rating, SMOTE hanya pada data latih).
5. **`render_pipeline_tracker(stages)`**
   Daftar ringkas status 8 tahap penelitian pada Dashboard Overview.

---

## 5. Daftar Halaman (8 Halaman)

1. **Dashboard Overview** — Ringkasan status pipeline penelitian, metrik kesiapan artifact, dan catatan integritas penelitian.
2. **Dataset & Crawling** — Akuisisi ulasan Play Store (`com.kci.access`), validasi periode 2024–2026, cek null & duplikat `content`.
3. **Preprocessing Awal** — Cleaning, case folding, tokenizing, normalisasi kata tidak baku.
4. **Pelabelan Sentimen** — Perhitungan skor polaritas InSet Lexicon + negasi (positif, negatif, netral).
5. **Preprocessing Lanjutan** — Stopword removal NLTK (pertahankan kata negasi) & stemming Sastrawi.
6. **Training & Experiment** — Stratified split 80:20, TF-IDF, SMOTE pada data latih, training 4 skenario.
7. **Evaluation & Comparison** — Perbandingan metrik Accuracy, Macro Precision/Recall/F1, dan Confusion Matrix.
8. **Visualization** — Grafik perbandingan skenario, distribusi sentimen, efek SMOTE, dan analisis kata.
