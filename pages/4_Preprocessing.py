"""Halaman Preprocessing — Satu tahap Lexicon-Safe Unified Preprocessing (tanpa stemming)."""

import os

import pandas as pd
import streamlit as st

from utils.annotation import LABELED_DATA_PATH, RAW_DATA_PATH, atomic_save_csv, deduplicate_raw_dataset
from utils.dashboard_ui import apply_academic_theme, render_empty_state, render_page_header
from utils.unified_preprocessing import get_protected_tokens, unified_preprocess_dataframe

st.set_page_config(
    page_title="Preprocessing | Analisis Sentimen C-Access",
    page_icon="🧹",
    layout="wide",
)

apply_academic_theme()

render_page_header(
    title="Unified Preprocessing Data (Tanpa Stemming)",
    subtitle=(
        "Satu tahap preprocessing terpadu sebelum Lexicon-Based Labeling: cleaning, case folding, "
        "normalisasi slang, dan stopword removal selektif (tanpa stemming Sastrawi)."
    ),
    dataset_name="Ulasan Aplikasi C-Access",
)

st.info(
    "**Metodologi Final:** Preprocessing hanya dijalankan **satu kali** sebelum Lexicon-Based Labeling "
    "dan **tidak ada preprocessing kedua** setelah labeling. Kata negasi, intensifier, downtoner, "
    "konjungsi kontras, seluruh kata lexicon, dan token domain phrases dilindungi dari stopword removal."
)

if not os.path.exists(RAW_DATA_PATH):
    render_empty_state(
        title="Dataset Mentah Belum Tersedia",
        description=f"File `{RAW_DATA_PATH}` tidak ditemukan.",
        next_step="Lakukan pengambilan data pada halaman Crawling terlebih dahulu.",
    )
    st.stop()

raw_df = pd.read_csv(RAW_DATA_PATH)
dedup_df, dedup_stats = deduplicate_raw_dataset(raw_df)

m1, m2, m3 = st.columns(3)
m1.metric("Baris Raw", f"{dedup_stats['raw_count']:,}")
m2.metric("Duplikat Dihapus", f"{dedup_stats['duplicates_removed']:,}")
m3.metric("Ulasan Unik Siap Preprocessing", f"{dedup_stats['dedup_count']:,}")

with st.expander("Perlindungan Token Lexicon (Stopword Selective)"):
    st.write(f"Total token dilindungi dari penghapusan stopword: **{len(get_protected_tokens()):,}** token.")

if st.button("Jalankan Unified Preprocessing", type="primary", use_container_width=True):
    with st.spinner("Menjalankan Lexicon-Safe Unified Preprocessing (tanpa stemming)..."):
        prepped_df, stats = unified_preprocess_dataframe(dedup_df)
        # Simpan/perbarui kolom preprocessed_text jika labeled_dataset.csv sudah ada
        if os.path.exists(LABELED_DATA_PATH):
            existing = pd.read_csv(LABELED_DATA_PATH, dtype={"review_id": str})
            if len(existing) == len(prepped_df):
                prepped_map = dict(zip(prepped_df["review_id"], prepped_df["preprocessed_text"]))
                clean_map = dict(zip(prepped_df["review_id"], prepped_df["clean_text"]))
                existing["clean_text"] = existing["review_id"].map(clean_map)
                existing["preprocessed_text"] = existing["review_id"].map(prepped_map)
                atomic_save_csv(existing, LABELED_DATA_PATH)

    st.success("Unified Preprocessing selesai! Lanjutkan ke halaman **Annotation (Lexicon Labeling)**.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Input", f"{stats['total_input']:,}")
    c2.metric("Teks Non-Kosong", f"{stats['non_empty_count']:,}")
    c3.metric("Teks Kosong", f"{stats['empty_count']:,}")

    st.dataframe(
        prepped_df[["review_id", "content", "clean_text", "preprocessed_text"]].head(20),
        use_container_width=True,
        hide_index=True,
    )
elif os.path.exists("data/dataset_preprocessing.csv"):
    existing_prep = pd.read_csv("data/dataset_preprocessing.csv")
    st.caption(
        f"File `data/dataset_preprocessing.csv` saat ini tersedia dengan **{len(existing_prep):,}** baris siap model."
    )
