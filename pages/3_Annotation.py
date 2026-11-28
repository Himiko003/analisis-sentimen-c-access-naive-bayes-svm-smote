"""Halaman Lexicon-Based Sentiment Labeling."""

import os

import pandas as pd
import streamlit as st

from utils.annotation import (
    LABELED_DATA_PATH,
    RAW_DATA_PATH,
    atomic_save_csv,
    deduplicate_raw_dataset,
)
from utils.dashboard_ui import (
    apply_academic_theme,
    build_sentiment_distribution_chart,
    render_empty_state,
    render_page_header,
)
from utils.lexicon import (
    LEXICON_SOURCE_INFO,
    get_lexicon_summary,
    label_dataframe_with_lexicon,
    load_lexicon_weights,
    load_slang_dictionary,
    score_review_lexicon,
)
from utils.preprocessing import VALID_SENTIMENTS
from utils.unified_preprocessing import unified_preprocess_dataframe, unified_preprocess_text

st.set_page_config(
    page_title="Lexicon Labeling | Analisis Sentimen C-Access",
    page_icon="🏷️",
    layout="wide",
)

apply_academic_theme()

render_page_header(
    title="Lexicon-Based Sentiment Labeling",
    subtitle=(
        "Pelabelan sentimen otomatis menggunakan kamus polaritas Bahasa Indonesia "
        "dengan penanganan negasi, intensifier, dan normalisasi slang."
    ),
    dataset_name="Ulasan Aplikasi C-Access",
)

st.info(
    "**Metodologi Pelabelan:** Label sentimen (`negatif`, `netral`, `positif`) dihasilkan "
    "**secara otomatis** berdasarkan skor polaritas kata pada teks ulasan (`content`). "
    "Rating Google Play (`score`) **tidak digunakan** sebagai sumber label dan hanya disimpan sebagai metadata."
)

# ============================================================
# INFORMASI SUMBER LEXICON & ATURAN SCORING
# ============================================================
with st.expander("Informasi Sumber Lexicon & Aturan Scoring", expanded=False):
    c_src, c_rule = st.columns(2, gap="large")
    with c_src:
        st.markdown(
            f"""
            **Sumber Kamus Sentimen:**
            - **Lexicon Utama:** {LEXICON_SOURCE_INFO['name']}
            - **Peneliti:** {LEXICON_SOURCE_INFO['authors']} ({LEXICON_SOURCE_INFO['reference']})
            - **Repository:** {LEXICON_SOURCE_INFO['repository']}
            - **Lisensi / Ketentuan:** {LEXICON_SOURCE_INFO['license_note']}
            - **Penyesuaian Domain:** `{LEXICON_SOURCE_INFO['domain_overrides']}`
            - **Kamus Slang:** `{LEXICON_SOURCE_INFO['slang_dict']}`
            """
        )
    with c_rule:
        st.markdown(
            """
            **Aturan Perhitungan Skor:**
            - `Score > 0` → **Positif** (`2`)
            - `Score = 0` → **Netral** (`1`)
            - `Score < 0` → **Negatif** (`0`)
            - **Negation Handling:** Kata negasi (*tidak, bukan, belum, kurang, tak, tanpa*) membalik polaritas kata pada jendela klausa yang sama.
            - **Intensifier:** Penguat naik (*sangat, amat, terlalu, banget, sekali*) mengali bobot `1.3x–1.5x`; penguat turun (*cukup, agak, lumayan*) mengali `0.5x`.
            - **No Lexicon Match:** Review tanpa kata sentimen diberi status `unlabeled` (tidak otomatis menjadi `netral` dan tidak langsung masuk dataset training).
            """
        )

# ============================================================
# CEK DATASET SUMBER & PROSES LABELING
# ============================================================
if not os.path.exists(RAW_DATA_PATH):
    render_empty_state(
        title="Dataset Mentah Belum Tersedia",
        description=f"File `{RAW_DATA_PATH}` tidak ditemukan.",
        next_step="Lakukan pengumpulan data terlebih dahulu pada halaman Crawling.",
    )
    st.stop()

raw_df = pd.read_csv(RAW_DATA_PATH)
dedup_df, dedup_stats = deduplicate_raw_dataset(raw_df)

col_btn, col_info = st.columns([1.2, 2.0])
with col_btn:
    run_labeling = st.button(
        "Jalankan Lexicon-Based Labeling",
        type="primary",
        use_container_width=True,
    )
with col_info:
    st.caption(
        f"Sumber: `{RAW_DATA_PATH}` ({dedup_stats['raw_count']:,} baris mentah → "
        f"{dedup_stats['dedup_count']:,} ulasan unik setelah deduplikasi)."
    )

if run_labeling:
    with st.spinner("Menjalankan Unified Preprocessing & Lexicon-Based Labeling..."):
        prepped_df, _ = unified_preprocess_dataframe(dedup_df)
        weights = load_lexicon_weights()
        slang = load_slang_dictionary()
        labeled_df = label_dataframe_with_lexicon(
            prepped_df, lexicon_weights=weights, slang_dict=slang, text_column="preprocessed_text"
        )
        atomic_save_csv(labeled_df, LABELED_DATA_PATH)

        # Seleksi data berlabel valid langsung dari hasil unified preprocessing (tanpa preprocessing kedua)
        valid_mask = (
            labeled_df["sentiment"].fillna("").astype(str).str.strip().str.lower().isin(VALID_SENTIMENTS)
            & (labeled_df["preprocessed_text"].fillna("").astype(str).str.strip() != "")
        )
        model_ready_df = labeled_df[valid_mask].copy().reset_index(drop=True)
        atomic_save_csv(model_ready_df, "data/dataset_preprocessing.csv")
    st.success(
        f"Lexicon-Based Labeling selesai! `{LABELED_DATA_PATH}` ({len(labeled_df):,} baris) dan "
        f"`data/dataset_preprocessing.csv` ({len(model_ready_df):,} data valid) berhasil disimpan."
    )

# ============================================================
# TAMPILKAN HASIL LABELING JIKA SUDAH TERSEDIA
# ============================================================
if os.path.exists(LABELED_DATA_PATH):
    current_df = pd.read_csv(
        LABELED_DATA_PATH,
        dtype={
            "review_id": str,
            "sentiment": str,
            "labeling_method": str,
            "labeling_status": str,
            "matched_positive_words": str,
            "matched_negative_words": str,
        },
    )
    summary = get_lexicon_summary(current_df)

    if summary["lexicon_labeled"] == 0:
        st.warning(
            f"File `{LABELED_DATA_PATH}` saat ini belum memiliki hasil `lexicon_based`. "
            "Klik tombol **Jalankan Lexicon-Based Labeling** di atas untuk memproses dataset."
        )
    else:
        st.markdown("### Statistik Hasil Lexicon-Based Labeling")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Review", f"{summary['total']:,}")
        m2.metric("Diproses Lexicon", f"{summary['lexicon_labeled']:,}")
        m3.metric("Dengan Match Lexicon", f"{summary['matched_reviews']:,}")
        m4.metric("Tanpa Match Lexicon", f"{summary['no_match_reviews']:,}")
        m5.metric("Balanced Neutral", f"{summary['balanced_neutral_reviews']:,}")
        match_pct = (summary["matched_reviews"] / summary["total"] * 100.0) if summary["total"] else 0.0
        m6.metric("Cakupan Match", f"{match_pct:.1f}%")

        st.markdown("---")
        c_chart, c_dl = st.columns([1.4, 1.0], gap="large")
        with c_chart:
            st.markdown("### Distribusi Label Hasil Lexicon")
            fig = build_sentiment_distribution_chart(
                {
                    "negatif": summary["negatif"],
                    "netral": summary["netral"],
                    "positif": summary["positif"],
                }
            )
            st.plotly_chart(fig, use_container_width=True)
        with c_dl:
            st.markdown("### Ekspor Dataset Hasil Labeling")
            st.write(
                f"- **Negatif:** {summary['negatif']:,}\n"
                f"- **Netral:** {summary['netral']:,} *(balanced neutral)*\n"
                f"- **Positif:** {summary['positif']:,}\n"
                f"- **Unlabeled (No Match):** {summary['no_match_reviews']:,}"
            )
            csv_bytes = current_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Download labeled_dataset.csv",
                data=csv_bytes,
                file_name="labeled_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown("### Preview Hasil Labeling & Kata Terdeteksi")
        preview_cols = [
            col
            for col in [
                "review_id",
                "content",
                "sentiment_score",
                "sentiment_label",
                "matched_positive_words",
                "matched_negative_words",
                "matched_word_count",
                "labeling_status",
                "labeling_method",
                "score",
            ]
            if col in current_df.columns
        ]
        st.dataframe(current_df[preview_cols].head(30), use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("### Simulasi Skor Sentimen (Uji Interaktif)")
sample_input = st.text_input(
    "Uji kalimat ulasan untuk melihat skor & kata lexicon yang terdeteksi",
    value="aplikasi bagus tapi sering error dan tidak cepat",
)
if sample_input.strip():
    sample_res = score_review_lexicon(sample_input)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Label", sample_res["sentiment_label"].capitalize())
    s2.metric("Skor", f"{sample_res['sentiment_score']:.2f}")
    s3.metric("Kata Positif", sample_res["matched_positive_words"] or "-")
    s4.metric("Kata Negatif", sample_res["matched_negative_words"] or "-")
