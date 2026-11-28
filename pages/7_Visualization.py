"""Halaman Visualisasi — Analisis mendalam hasil penelitian, SMOTE, confusion matrix, dan sensitivity analysis."""

import pandas as pd
import streamlit as st

from utils.dashboard_ui import (
    DEFAULT_MODEL_DIR,
    SCENARIO_READABLE_NAMES,
    apply_academic_theme,
    build_confusion_matrix_figure,
    build_labeled_vs_unlabeled_chart,
    build_multi_metric_comparison_chart,
    build_per_class_metric_chart,
    build_scenarios_dataframe,
    build_sensitivity_comparison_chart,
    build_sentiment_distribution_chart,
    build_smote_distribution_chart,
    build_smote_impact_delta_chart,
    compute_sensitivity_comparison,
    compute_smote_impact,
    extract_per_class_dataframe,
    format_classification_report_df,
    generate_research_insights,
    get_scenario_eval_data,
    inspect_dataset_status,
    load_experiment_state,
    render_empty_state,
    render_experiment_status_banner,
    render_page_header,
)
from utils.experiments import SCENARIO_SPECS
from utils.lexicon import LEXICON_SOURCE_INFO

st.set_page_config(
    page_title="Visualization | Analisis Sentimen C-Access",
    page_icon="📈",
    layout="wide",
)

apply_academic_theme()

experiment_state = load_experiment_state(model_dir=DEFAULT_MODEL_DIR)
dataset_status = inspect_dataset_status()

status_label = "Artifact Tersedia" if experiment_state["available"] else "Belum Ada Eksperimen"
status_tone = "emerald" if experiment_state["classification"] == "research" else "amber"
if not experiment_state["available"]:
    status_tone = "red"

render_page_header(
    title="Visualisasi & Analisis Hasil Penelitian",
    subtitle=(
        "Evaluasi komprehensif performa Naive Bayes dan Support Vector Machine (SVM) "
        "dengan SMOTE pada ulasan pengguna aplikasi C-Access."
    ),
    dataset_name="Ulasan Aplikasi C-Access",
    status_label=status_label,
    status_tone=status_tone,
)

if experiment_state.get("error"):
    st.error(f"Terjadi kesalahan saat membaca artifact eksperimen: {experiment_state['error']}")
    st.stop()

if not experiment_state["available"]:
    render_empty_state(
        title="Artifact Eksperimen Belum Ditemukan",
        description=(
            "Halaman visualisasi membutuhkan hasil pelatihan dan evaluasi model yang tersimpan "
            "di folder `model/` (`comparison_summary.json` dan `eval_*.json`)."
        ),
        next_step="Jalankan pelatihan 4 skenario pada halaman Training.",
    )
    st.stop()

render_experiment_status_banner(experiment_state["classification"])

summary = experiment_state["summary"]
scenarios_df = build_scenarios_dataframe(summary)
smote_impact_df = compute_smote_impact(summary)
per_class_df = extract_per_class_dataframe(summary, model_dir=DEFAULT_MODEL_DIR)

with st.expander("Metodologi Pelabelan & Sumber Data", expanded=False):
    st.markdown(
        f"""
        - **Metode Pelabelan:** Lexicon-Based Sentiment Labeling (`lexicon_based`) pasca Unified Preprocessing (tanpa stemming)
        - **Sumber Lexicon:** {LEXICON_SOURCE_INFO['name']} — {LEXICON_SOURCE_INFO['authors']} ({LEXICON_SOURCE_INFO['reference']})
        - **Aturan Scoring:** `Score > 0` → Positif, `Score = 0` (dengan match) → Netral, `Score < 0` → Negatif, `No Match` → Unlabeled (dikecualikan)
        - **Dataset Aktual:** {dataset_status['raw_count']:,} raw → {dataset_status['labeled_count']:,} unik → {sum(dataset_status['sentiment_counts'].values()):,} berlabel valid ({dataset_status['no_match_reviews']:,} unlabeled)
        """
    )

# ============================================================
# SECTION 1: DATASET DISTRIBUTION
# ============================================================
st.markdown('<div class="section-title">1. Dataset Distribution</div>', unsafe_allow_html=True)

if dataset_status["has_labeled_sentiments"]:
    s1_left, s1_right = st.columns(2, gap="large")
    with s1_left:
        st.markdown("**Distribusi Sentimen Dataset Final**")
        st.plotly_chart(
            build_sentiment_distribution_chart(dataset_status["sentiment_counts"]),
            use_container_width=True,
        )
    with s1_right:
        st.markdown("**Rasio Labeled vs Unlabeled (Imbalance Context)**")
        st.plotly_chart(
            build_labeled_vs_unlabeled_chart(dataset_status),
            use_container_width=True,
        )
else:
    st.info("Distribusi sentimen dataset belum tersedia.")

st.markdown("---")

# ============================================================
# SECTION 2: MODEL PERFORMANCE COMPARISON
# ============================================================
st.markdown('<div class="section-title">2. Model Performance Comparison</div>', unsafe_allow_html=True)

s2_c1, s2_c2 = st.columns(2, gap="large")
with s2_c1:
    st.plotly_chart(
        build_multi_metric_comparison_chart(
            scenarios_df,
            metrics=["Accuracy", "F1 Macro", "F1 Weighted"],
            title="Accuracy, F1 Macro, dan F1 Weighted",
        ),
        use_container_width=True,
    )
with s2_c2:
    st.plotly_chart(
        build_multi_metric_comparison_chart(
            scenarios_df,
            metrics=["Precision Macro", "Recall Macro", "F1 Macro"],
            title="Precision Macro, Recall Macro, dan F1 Macro",
        ),
        use_container_width=True,
    )

ranked_df = scenarios_df.sort_values("F1 Macro", ascending=False).reset_index(drop=True)
ranked_df.insert(0, "Peringkat (F1 Macro)", range(1, len(ranked_df) + 1))
table_cols = [
    "Peringkat (F1 Macro)",
    "Model",
    "Accuracy",
    "Precision Macro",
    "Recall Macro",
    "F1 Macro",
    "Precision Weighted",
    "Recall Weighted",
    "F1 Weighted",
    "Training Time (s)",
]
disp_ranked = ranked_df[table_cols].copy()
for pct_col in [
    "Accuracy",
    "Precision Macro",
    "Recall Macro",
    "F1 Macro",
    "Precision Weighted",
    "Recall Weighted",
    "F1 Weighted",
]:
    disp_ranked[pct_col] = disp_ranked[pct_col].map(lambda v: f"{v:.2f}%")
disp_ranked["Training Time (s)"] = disp_ranked["Training Time (s)"].map(lambda v: f"{v:.4f}")
st.dataframe(disp_ranked, use_container_width=True, hide_index=True)

st.markdown("---")

# ============================================================
# SECTION 3: IMPACT OF SMOTE
# ============================================================
st.markdown('<div class="section-title">3. Impact of SMOTE (Percentage Points)</div>', unsafe_allow_html=True)

d_nb, d_svm = st.columns(2, gap="large")
with d_nb:
    st.plotly_chart(
        build_smote_impact_delta_chart(smote_impact_df, "Naive Bayes"),
        use_container_width=True,
    )
with d_svm:
    st.plotly_chart(
        build_smote_impact_delta_chart(smote_impact_df, "SVM (LinearSVC)"),
        use_container_width=True,
    )

disp_impact = smote_impact_df.copy()
disp_impact["Tanpa SMOTE (%)"] = disp_impact["Tanpa SMOTE (%)"].map(lambda v: f"{v:.2f}%")
disp_impact["Dengan SMOTE (%)"] = disp_impact["Dengan SMOTE (%)"].map(lambda v: f"{v:.2f}%")
disp_impact["Delta (pp)"] = disp_impact["Delta (pp)"].map(lambda v: f"{v:+.2f} pp")
st.dataframe(disp_impact, use_container_width=True, hide_index=True)

smote_info = summary.get("smote_info") or {}
pipeline_meta = summary.get("pipeline_metadata") or {}
before_train = smote_info.get("before_smote", {})
after_train = smote_info.get("after_smote", {})
test_dist = (pipeline_meta.get("class_distribution") or {}).get("test", {})

if before_train and after_train and test_dist:
    with st.expander("Distribusi Sampel Training (Sebelum vs Sesudah SMOTE) & Testing Asli", expanded=False):
        st.info(
            "SMOTE diterapkan **hanya pada data training** (`applied_on: train_only`), "
            "sedangkan data testing tetap asli tanpa oversampling."
        )
        st.plotly_chart(
            build_smote_distribution_chart(before_train, after_train, test_dist),
            use_container_width=True,
        )

st.markdown("---")

# ============================================================
# SECTION 4: CONFUSION MATRIX (2x2 GRID)
# ============================================================
st.markdown('<div class="section-title">4. Confusion Matrix (4 Skenario)</div>', unsafe_allow_html=True)
st.caption("Urutan kelas konsisten: Negatif → Netral → Positif (Baris = Actual, Kolom = Predicted).")

scenario_keys = list(SCENARIO_SPECS.keys())
row1 = st.columns(2, gap="large")
row2 = st.columns(2, gap="large")
grid_slots = [row1[0], row1[1], row2[0], row2[1]]

for slot, skey in zip(grid_slots, scenario_keys):
    ev = get_scenario_eval_data(summary, skey, model_dir=DEFAULT_MODEL_DIR)
    with slot:
        st.plotly_chart(
            build_confusion_matrix_figure(
                ev["confusion_matrix"],
                title=SCENARIO_READABLE_NAMES.get(skey, skey),
                height=320,
            ),
            use_container_width=True,
        )

st.markdown("---")

# ============================================================
# SECTION 5: PER-CLASS PERFORMANCE
# ============================================================
st.markdown('<div class="section-title">5. Per-Class Performance</div>', unsafe_allow_html=True)

tab_f1, tab_rec, tab_prec, tab_tbl = st.tabs(
    ["F1-Score per Kelas", "Recall per Kelas", "Precision per Kelas", "Tabel Classification Report"]
)
with tab_f1:
    st.plotly_chart(build_per_class_metric_chart(per_class_df, "F1-Score"), use_container_width=True)
with tab_rec:
    st.plotly_chart(build_per_class_metric_chart(per_class_df, "Recall"), use_container_width=True)
with tab_prec:
    st.plotly_chart(build_per_class_metric_chart(per_class_df, "Precision"), use_container_width=True)
with tab_tbl:
    rep_key = st.selectbox(
        "Pilih Model untuk Classification Report Lengkap",
        options=scenario_keys,
        format_func=lambda k: SCENARIO_READABLE_NAMES.get(k, k),
    )
    rep_eval = get_scenario_eval_data(summary, rep_key, model_dir=DEFAULT_MODEL_DIR)
    st.dataframe(
        format_classification_report_df(rep_eval.get("classification_report", {})),
        use_container_width=True,
        hide_index=True,
    )

st.markdown("---")

# ============================================================
# SECTION 6: SENSITIVITY ANALYSIS (PENDUKUNG)
# ============================================================
st.markdown('<div class="section-title">6. Sensitivity Analysis (Analisis Robustness Tambahan)</div>', unsafe_allow_html=True)

if experiment_state["classification"] == "research":
    try:
        sens = compute_sensitivity_comparison(model_dir=DEFAULT_MODEL_DIR)
        st.info(
            f"**Catatan Metodologis:** Sensitivity analysis merupakan pengujian ketahanan (*robustness*) tambahan "
            f"dan **bukan pengganti hasil penelitian utama**. Pengujian membandingkan evaluasi pada Main Test Set "
            f"(**{sens['main_test_count']:,}** sampel) dengan Non-Overlap Subset (**{sens['non_overlap_count']:,}** sampel, "
            f"mengeluarkan {sens['affected_count']} sampel uji yang `preprocessed_text`-nya muncul di data training)."
        )
        sens_df = sens["comparison_df"]

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.plotly_chart(build_sensitivity_comparison_chart(sens_df, "Accuracy"), use_container_width=True)
        with sc2:
            st.plotly_chart(build_sensitivity_comparison_chart(sens_df, "F1 Macro"), use_container_width=True)
        with sc3:
            st.plotly_chart(build_sensitivity_comparison_chart(sens_df, "F1 Weighted"), use_container_width=True)

        disp_sens = sens_df.drop(columns=["scenario_key"]).copy()
        for c in disp_sens.columns:
            if c != "Model":
                disp_sens[c] = disp_sens[c].map(lambda v: f"{v:.2f}%")
        st.dataframe(disp_sens, use_container_width=True, hide_index=True)

        preserved = all(sens["ranking_preserved"].values())
        if preserved:
            st.success(
                "Ranking keempat model **TIDAK BERUBAH** pada `Accuracy`, `F1 Macro`, maupun `F1 Weighted`."
            )
        else:
            st.warning(f"Status konsistensi ranking: {sens['ranking_preserved']}")
    except Exception as exc:
        st.warning(f"Sensitivity analysis tidak dapat dihitung pada dataset saat ini: {exc}")
else:
    st.info("Sensitivity analysis hanya ditampilkan untuk artifact eksperimen penelitian (`research`).")

st.markdown("---")

# ============================================================
# SECTION 7: RESEARCH INTERPRETATION
# ============================================================
st.markdown('<div class="section-title">7. Research Interpretation</div>', unsafe_allow_html=True)

insights = generate_research_insights(scenarios_df, smote_impact_df, per_class_df)
for item in insights:
    st.markdown(f"- {item}")

with st.expander("Detail Teknis & Reproducibility Artifact", expanded=False):
    detail_key = st.selectbox(
        "Pilih Skenario untuk Detail Parameter",
        options=scenario_keys,
        format_func=lambda k: SCENARIO_READABLE_NAMES.get(k, k),
        key="detail_scenario_select",
    )
    detail_ev = get_scenario_eval_data(summary, detail_key, model_dir=DEFAULT_MODEL_DIR)
    dl, dr = st.columns(2, gap="large")
    with dl:
        st.markdown("**Parameter Model**")
        st.json(detail_ev.get("model_params", {}))
        st.markdown("**Parameter SMOTE**")
        st.json(detail_ev.get("smote_params") or {"use_smote": False})
    with dr:
        st.markdown("**Konfigurasi TF-IDF & Split**")
        st.json(
            {
                "split_ratio": pipeline_meta.get("split_ratio"),
                "random_state": pipeline_meta.get("random_state"),
                "stratified": pipeline_meta.get("stratified"),
                "tfidf_num_features": pipeline_meta.get("tfidf_num_features"),
                "tfidf_config": pipeline_meta.get("tfidf_config"),
            }
        )
        st.markdown("**Versi Library**")
        st.json(summary.get("library_versions", {}))
