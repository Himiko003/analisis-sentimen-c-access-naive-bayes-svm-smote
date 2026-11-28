import streamlit as st

from utils.dashboard_ui import apply_academic_theme, render_page_header

st.set_page_config(
    page_title="Sentiment Analysis C-Access",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_academic_theme()

render_page_header(
    title="Analisis Sentimen Ulasan Aplikasi C-Access",
    subtitle=(
        "Platform penelitian analisis sentimen ulasan pengguna aplikasi C-Access "
        "menggunakan algoritma Naive Bayes dan Support Vector Machine (SVM) dengan SMOTE."
    ),
    dataset_name="Ulasan Aplikasi C-Access (Google Play Store)",
)

st.markdown(
    """
    Gunakan menu pada **sidebar** untuk menavigasi tahapan penelitian secara berurutan:
    1. **Dashboard** — Ringkasan status dataset, progres pipeline, dan ikhtisar hasil eksperimen.
    2. **Crawling** — Pengumpulan ulasan pengguna aplikasi C-Access dari Google Play Store.
    3. **Preprocessing** — Unified Preprocessing satu tahap (cleaning, normalisasi slang, stopword selektif, tanpa stemming).
    4. **Annotation (Lexicon Labeling)** — Pelabelan sentimen otomatis berbasis kamus polaritas (`negatif`, `netral`, `positif`) pada teks hasil preprocessing.
    5. **Training** — TF-IDF, split 80:20 stratified, SMOTE pada data training, dan pelatihan 4 skenario model.
    6. **Prediction** — Pengujian prediksi sentimen menggunakan model tersimpan.
    7. **Visualization** — Analisis mendalam performa model, dampak SMOTE, confusion matrix, dan classification report.
    8. **Dataset** — Inspeksi data mentah, data anotasi, dan data hasil preprocessing.
    """
)

st.markdown("---")

c1, c2, c3 = st.columns(3)
with c1:
    st.info("**Tahap Data**\n\nCrawling, Unified Preprocessing, dan Lexicon-Based Labeling ulasan C-Access.")
with c2:
    st.info("**Tahap Eksperimen**\n\nTF-IDF, Stratified Split, SMOTE (train-only), Naive Bayes & SVM.")
with c3:
    st.success("**Tahap Evaluasi**\n\nDashboard ringkasan dan visualisasi perbandingan 4 skenario.")
