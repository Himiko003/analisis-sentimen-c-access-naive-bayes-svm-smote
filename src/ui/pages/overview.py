"""Page 1: Dashboard Overview (Final Research Summary)."""

import pandas as pd
import streamlit as st

from src.artifacts.manager import ArtifactManager
from src.config.settings import get_research_config
from src.ui.components import (
    render_empty_state,
    render_info_cards,
    render_methodology_notice,
    render_page_header,
    render_pipeline_tracker,
)
from src.visualization.charts import (
    build_sentiment_distribution_df,
    create_scenario_comparison_chart,
)


def render() -> None:
    """Render the finalized Dashboard Overview page from verified artifacts."""
    config = get_research_config()
    manager = ArtifactManager()
    statuses = manager.get_pipeline_statuses()
    summary = manager.get_summary_counts()
    audit = manager.get_dataset_audit()
    lbl_report = manager.get_labeling_report()
    mod_audit = manager.get_modeling_data_audit()
    exp_sum = manager.get_experiment_summary()
    comparison = manager.get_evaluation_comparison()
    has_exp = manager.has_complete_experiment_artifacts()
    is_exp_stale = manager.is_experiment_stale()

    run_caption = (
        f"Run aktif: {exp_sum['run_id']} ({exp_sum['completed_timestamp'][:19].replace('T', ' ')} UTC)"
        if has_exp and exp_sum is not None
        else "Belum ada eksperimen selesai"
    )

    render_page_header(
        title="Dashboard Overview",
        subtitle=f"{config.title} — {run_caption}",
        phase_label="Phase 5 — Final Dashboard",
        status_label=(
            "Kedaluwarsa (Stale)"
            if is_exp_stale
            else f"{summary['available_stages']}/{summary['total_stages']} Tahap Tersedia"
        ),
        is_ready=has_exp and not is_exp_stale,
    )

    # 7.2 Primary Metrics (4 clean cards)
    orig_val = f"{audit['original_row_count']:,} ulasan" if audit is not None else "Belum Tersedia"
    orig_cap = (
        f"Valid periode {config.data.period_start_year}–{config.data.period_end_year} unik: {audit['final_row_count']:,}"
        if audit is not None
        else f"Target periode {config.data.period_start_year}–{config.data.period_end_year}"
    )

    mod_val = (
        f"{mod_audit['eligible_modeling_rows']:,} ulasan"
        if mod_audit is not None
        else "Belum Tersedia"
    )
    mod_cap = (
        f"Eksklusi teks kosong: {mod_audit['excluded_empty_final_text_count']} dari {mod_audit['total_input_rows']:,}"
        if mod_audit is not None
        else "Menunggu persiapan dataset pemodelan"
    )

    if has_exp and comparison is not None:
        rows_tbl = comparison["summary_table"]
        best_acc_row = max(rows_tbl, key=lambda r: r["accuracy"])
        best_f1_ids = comparison["best_scenario_ids"]
        best_f1_names = [r["scenario_name"] for r in rows_tbl if r["scenario_id"] in best_f1_ids]
        acc_val = f"{best_acc_row['accuracy']:.4f}"
        acc_cap = f"Accuracy tertinggi: {best_acc_row['scenario_name']}"
        f1_val = f"{comparison['best_macro_f1']:.4f}"
        f1_cap = f"Macro F1-score tertinggi: {', '.join(best_f1_names)}"
    else:
        acc_val = "Belum Tersedia"
        acc_cap = "Menunggu eksperimen Phase 4"
        f1_val = "Belum Tersedia"
        f1_cap = "Menunggu eksperimen Phase 4"

    render_info_cards(
        [
            ("Dataset Asli", orig_val, orig_cap),
            ("Dataset Pemodelan", mod_val, mod_cap),
            ("Accuracy Tertinggi", acc_val, acc_cap),
            ("Macro F1-Score Tertinggi", f1_val, f1_cap),
        ]
    )

    render_methodology_notice(
        title="Prinsip Integritas & Kejujuran Evaluasi",
        message=(
            "Rating bintang tidak digunakan sebagai label sentimen. Label diperoleh dari InSet Lexicon "
            "sebagai label referensi evaluasi (bukan ground truth manusia). Model dengan Accuracy tertinggi "
            "dibedakan secara tegas dari model terbaik menurut metrik utama Macro F1-score."
        ),
        variant="info",
    )

    # 7.3 Dataset and Sentiment Distribution
    if audit is not None and lbl_report is not None:
        st.subheader("Ringkasan Dataset & Distribusi Sentimen")
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Alur Seleksi Dataset**")
            sel_rows = [
                {"Tahap": "Dataset Awal (raw_dataset.csv)", "Jumlah": f"{audit['original_row_count']:,}"},
                {"Tahap": f"Seleksi Periode {config.data.period_start_year}–{config.data.period_end_year} & Deduplikasi", "Jumlah": f"{audit['final_row_count']:,}"},
                {"Tahap": "Dataset Berlabel InSet Lexicon", "Jumlah": f"{lbl_report['output_row_count']:,}"},
            ]
            if mod_audit is not None:
                sel_rows.append(
                    {"Tahap": "Dataset Layak Pemodelan (Non-Kosong)", "Jumlah": f"{mod_audit['eligible_modeling_rows']:,}"}
                )
            st.dataframe(pd.DataFrame(sel_rows), use_container_width=True, hide_index=True)

        with c_right:
            dist_source_label = (
                f"Dataset Berlabel InSet Lexicon ({lbl_report['output_row_count']:,} ulasan)"
            )
            st.markdown(f"**Distribusi Kelas — {dist_source_label}**")
            dist_df = build_sentiment_distribution_df(lbl_report["sentiment_distribution"])
            st.dataframe(
                dist_df[["Sentimen", "Jumlah", "Persentase"]],
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                f"Ketidakseimbangan kelas: mayoritas Negatif ({dist_df.loc[dist_df['Sentimen']=='Negatif', 'Persentase'].iloc[0]:.2f}%), "
                f"minoritas Netral ({dist_df.loc[dist_df['Sentimen']=='Netral', 'Persentase'].iloc[0]:.2f}%)."
            )

    # 7.4 Model Comparison & 7.5 SMOTE Impact
    if has_exp and comparison is not None:
        st.subheader("Perbandingan Model & Dampak SMOTE")
        comp_rows = [
            {
                "Skenario": r["scenario_name"],
                "Accuracy": round(r["accuracy"], 4),
                "Macro Precision": round(r["macro_precision"], 4),
                "Macro Recall": round(r["macro_recall"], 4),
                "Macro F1-Score": round(r["macro_f1"], 4),
                "Status Utama": "Terbaik (Macro F1)" if r["scenario_id"] in comparison["best_scenario_ids"] else "",
            }
            for r in comparison["summary_table"]
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
        st.plotly_chart(
            create_scenario_comparison_chart(
                comparison,
                selected_metrics=["Accuracy", "Macro F1-Score"],
                title="Perbandingan Accuracy vs Macro F1-Score Keempat Skenario",
            ),
            use_container_width=True,
        )

        pw = comparison["pairwise_comparisons"]
        nb_imp = pw["nb_smote_impact"]["metric_differences_pp"]
        svm_imp = pw["svm_smote_impact"]["metric_differences_pp"]
        render_info_cards(
            [
                (
                    "Dampak SMOTE — Naive Bayes",
                    f"Macro F1 {nb_imp['macro_f1']:+.2f} pp",
                    f"Accuracy {nb_imp['accuracy']:+.2f} pp | Macro Recall {nb_imp['macro_recall']:+.2f} pp",
                ),
                (
                    "Dampak SMOTE — SVM",
                    f"Macro F1 {svm_imp['macro_f1']:+.2f} pp",
                    f"Accuracy {svm_imp['accuracy']:+.2f} pp | Macro Recall {svm_imp['macro_recall']:+.2f} pp",
                ),
            ]
        )
    else:
        render_empty_state(
            title="Hasil Eksperimen Belum Tersedia",
            description=(
                f"Saat ini {summary['available_stages']} dari {summary['total_stages']} tahap pipeline "
                "telah tersedia. Jalankan Training & Experiment pada Phase 4 untuk melihat perbandingan model."
            ),
            next_action="Buka halaman Training & Experiment lalu klik 'Jalankan Semua Eksperimen'.",
            expected_output="Tabel perbandingan 4 skenario, grafik Macro F1-score, dan ringkasan dampak SMOTE.",
        )

    # 7.6 Research Pipeline Status
    st.subheader("Status Pipeline Penelitian")
    render_pipeline_tracker(statuses)
