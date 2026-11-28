"""Dashboard Utama — Ringkasan penelitian, dataset, dan hasil 4 skenario eksperimen."""

import pandas as pd
import streamlit as st

from utils.dashboard_ui import (
    DEFAULT_MODEL_DIR,
    apply_academic_theme,
    build_labeled_vs_unlabeled_chart,
    build_multi_metric_comparison_chart,
    build_scenarios_dataframe,
    build_sentiment_distribution_chart,
    determine_research_status,
    get_pipeline_stages_status,
    inspect_dataset_status,
    load_experiment_state,
    render_empty_state,
    render_experiment_status_banner,
    render_page_header,
    select_best_model,
)
from utils.lexicon import LEXICON_SOURCE_INFO

st.set_page_config(
    page_title="Dashboard | Analisis Sentimen C-Access",
    page_icon="📊",
    layout="wide",
)

apply_academic_theme()

# ============================================================
# LOAD ACTUAL DATA & ARTIFACT STATE (READ-ONLY)
# ============================================================
dataset_status = inspect_dataset_status()
experiment_state = load_experiment_state(model_dir=DEFAULT_MODEL_DIR)
research_status = determine_research_status(dataset_status, experiment_state)

# ============================================================
# A. RESEARCH OVERVIEW
# ============================================================
render_page_header(
    title="Sentiment Analysis Dashboard",
    subtitle=(
        "Analisis Sentimen Ulasan Pengguna Aplikasi C-Access Menggunakan Algoritma "
        "Naive Bayes dan Support Vector Machine dengan SMOTE."
    ),
    dataset_name="Ulasan Aplikasi C-Access (Google Play Store)",
    status_label=research_status["label"],
    status_tone=research_status["tone"],
)

if dataset_status.get("read_error"):
    st.error(f"Gagal membaca file dataset: {dataset_status['read_error']}")

if research_status["tone"] == "emerald":
    st.success(f"**Status Penelitian:** {research_status['label']} — {research_status['detail']}")
elif research_status["tone"] == "amber":
    st.warning(f"**Status Penelitian:** {research_status['label']} — {research_status['detail']}")
else:
    st.error(f"**Status Penelitian:** {research_status['label']} — {research_status['detail']}")

if experiment_state["available"]:
    render_experiment_status_banner(experiment_state["classification"])
elif experiment_state.get("error"):
    st.error(f"Gagal memuat artifact eksperimen: {experiment_state['error']}")

ro1, ro2, ro3 = st.columns(3)
ro1.info(
    "**Algoritma Klasifikasi**\n\nMultinomial Naive Bayes (`MultinomialNB`) & Support Vector Machine (`LinearSVC`)."
)
ro2.info(
    f"**Metode Pelabelan**\n\nLexicon-Based ({LEXICON_SOURCE_INFO['name']}) pasca Unified Preprocessing tanpa stemming."
)
ro3.info(
    "**Penanganan Ketidakseimbangan & Split**\n\nStratified Train-Test Split 80:20 (`random_state=42`) & SMOTE (`train-only`)."
)

st.markdown("---")

# ============================================================
# B. DATASET OVERVIEW (KPI + DISTRIBUTION)
# ============================================================
st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)

unique_reviews = (
    dataset_status["labeled_count"]
    if dataset_status["labeled_exists"]
    else dataset_status["raw_count"]
)

if unique_reviews == 0 and dataset_status["raw_count"] == 0:
    render_empty_state(
        title="Dataset Belum Tersedia",
        description="Belum ada ulasan yang tersimpan di folder data/.",
        next_step="Buka halaman Crawling untuk mengambil data ulasan aplikasi C-Access.",
    )
else:
    sent_counts = dataset_status["sentiment_counts"]
    valid_labeled_count = sum(sent_counts.values())
    unlabeled_count = dataset_status["no_match_reviews"]
    coverage_pct = (valid_labeled_count / unique_reviews * 100.0) if unique_reviews > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Review Raw", f"{dataset_status['raw_count']:,}")
    k2.metric("Review Unik", f"{unique_reviews:,}")
    k3.metric("Data Labeled", f"{valid_labeled_count:,}")
    k4.metric("Unlabeled", f"{unlabeled_count:,}")
    k5.metric("Coverage Labeling", f"{coverage_pct:.2f}%")

    col_dist, col_cov = st.columns(2, gap="large")
    with col_dist:
        st.markdown("**Distribusi Sentimen Dataset Final**")
        if dataset_status["has_labeled_sentiments"]:
            st.plotly_chart(
                build_sentiment_distribution_chart(sent_counts),
                use_container_width=True,
            )
            st.caption(
                f"Negatif: **{sent_counts['negatif']:,}** | "
                f"Positif: **{sent_counts['positif']:,}** | "
                f"Netral: **{sent_counts['netral']:,}**"
            )
        else:
            render_empty_state(
                title="Distribusi Sentimen Belum Tersedia",
                description="Belum terdapat ulasan berlabel sentimen.",
                next_step="Jalankan Lexicon-Based Labeling pada halaman Annotation.",
            )

    with col_cov:
        st.markdown("**Perbandingan Labeled vs Unlabeled**")
        st.plotly_chart(
            build_labeled_vs_unlabeled_chart(dataset_status),
            use_container_width=True,
        )
        st.caption(
            f"Dataset siap model (`data/dataset_preprocessing.csv`): "
            f"**{dataset_status['preprocessed_count']:,}** data berlabel valid (135 unlabeled dikecualikan)."
        )

st.markdown("---")

# ============================================================
# C. EXPERIMENT OVERVIEW, D. MODEL COMPARISON, & E. BEST MODEL
# ============================================================
st.markdown('<div class="section-title">Experiment Overview & Best Model</div>', unsafe_allow_html=True)

if not experiment_state["available"]:
    render_empty_state(
        title="Hasil Eksperimen Belum Tersedia",
        description=(
            "Artifact evaluasi model (`comparison_summary.json` dan `eval_*.json`) "
            "belum ditemukan pada folder `model/`."
        ),
        next_step="Jalankan pelatihan 4 skenario pada halaman Training.",
    )
else:
    summary = experiment_state["summary"]
    scenarios_df = build_scenarios_dataframe(summary)
    pipe_meta = summary.get("pipeline_metadata") or {}
    best_info = select_best_model(scenarios_df)
    best_f1 = best_info["best_f1_model"]
    best_acc = best_info["best_acc_model"]

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Jumlah Eksperimen", f"{len(scenarios_df)}")
    e2.metric("Test Samples", f"{int(pipe_meta.get('test_samples', 0)):,}")
    e3.metric(
        "Best Accuracy",
        f"{best_acc['Accuracy']:.2f}%",
        delta=best_acc["Model"],
    )
    e4.metric(
        "Best Macro F1",
        f"{best_f1['F1 Macro']:.2f}%",
        delta=best_f1["Model"],
    )

    col_cmp, col_best = st.columns([1.45, 1.0], gap="large")
    with col_cmp:
        st.markdown("**Perbandingan Metrik 4 Skenario**")
        fig_cmp = build_multi_metric_comparison_chart(
            scenarios_df,
            metrics=["Accuracy", "Precision Macro", "Recall Macro", "F1 Macro", "F1 Weighted"],
            title="Perbandingan Performa 4 Skenario (%)",
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

    with col_best:
        st.markdown("**Best Model (Berdasarkan F1 Macro Tertinggi)**")
        st.success(f"**Kandidat Terbaik:** {best_f1['Model']}")
        bm1, bm2 = st.columns(2)
        bm1.metric("Accuracy", f"{best_f1['Accuracy']:.2f}%")
        bm2.metric("F1 Macro", f"{best_f1['F1 Macro']:.2f}%")
        bm3, bm4 = st.columns(2)
        bm3.metric("Precision Macro", f"{best_f1['Precision Macro']:.2f}%")
        bm4.metric("Recall Macro", f"{best_f1['Recall Macro']:.2f}%")
        st.metric("F1 Weighted", f"{best_f1['F1 Weighted']:.2f}%")
        st.caption(
            "Pemilihan model terbaik didasarkan pada **F1 Macro** tertinggi karena distribusi kelas tidak seimbang "
            "(Negatif 1.252, Positif 388, Netral 41)."
        )

    display_cols = [
        "Model",
        "Accuracy",
        "Precision Macro",
        "Recall Macro",
        "F1 Macro",
        "F1 Weighted",
        "Training Time (s)",
    ]
    formatted_df = scenarios_df[display_cols].copy()
    for col in ["Accuracy", "Precision Macro", "Recall Macro", "F1 Macro", "F1 Weighted"]:
        formatted_df[col] = formatted_df[col].map(lambda v: f"{v:.2f}%")
    formatted_df["Training Time (s)"] = formatted_df["Training Time (s)"].map(lambda v: f"{v:.4f}")
    st.dataframe(formatted_df, use_container_width=True, hide_index=True)

with st.expander("Dataset & Research Pipeline Status (7 Tahap Aktual)", expanded=False):
    stages = get_pipeline_stages_status(dataset_status, experiment_state)
    st.dataframe(pd.DataFrame(stages), use_container_width=True, hide_index=True)
