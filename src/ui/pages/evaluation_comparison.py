"""Page 7: Evaluation & Comparison (4 Skenario, Confusion Matrix, Dampak SMOTE)."""

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.artifacts.manager import ArtifactManager
from src.config.settings import LABEL_ORDER, SCENARIO_DEFINITIONS
from src.ui.components import (
    render_empty_state,
    render_info_cards,
    render_methodology_notice,
    render_page_header,
)


def render() -> None:
    """Render the Evaluation & Comparison page from saved artifacts without retraining."""
    manager = ArtifactManager()
    has_exp = manager.has_complete_experiment_artifacts()
    is_stale = manager.is_experiment_stale()
    comparison = manager.get_evaluation_comparison()
    exp_sum = manager.get_experiment_summary()
    exp_cfg = manager.get_experiment_config()

    status_label = (
        "Kedaluwarsa (Stale)"
        if is_stale
        else ("Tersedia" if has_exp else "Belum Tersedia")
    )

    render_page_header(
        title="Evaluation & Comparison",
        subtitle=(
            "Evaluasi kinerja 4 skenario model menggunakan data uji yang identik dengan "
            "metrik Accuracy, per-class & Macro/Weighted Precision/Recall/F1-score, "
            "Confusion Matrix, dan analisis dampak SMOTE."
        ),
        phase_label="Phase 4",
        status_label=status_label,
        is_ready=has_exp and not is_stale,
    )

    render_methodology_notice(
        title="Kejujuran Label Referensi & Metrik Pembanding Utama",
        message=(
            "Seluruh metrik mengukur kesesuaian prediksi model terhadap label referensi berbasis "
            "InSet Lexicon (bukan ground truth anotator manusia). Macro F1-score adalah metrik "
            "pembanding utama karena memberikan bobot setara pada seluruh kelas termasuk kelas minoritas."
        ),
        variant="info",
    )

    if not has_exp or comparison is None or exp_sum is None:
        render_empty_state(
            title="Hasil Evaluasi Model Belum Tersedia",
            description=(
                "Belum ada hasil eksperimen tersimpan yang lengkap. Halaman ini membaca hasil "
                "dari artifacts/ tanpa melatih ulang model."
            ),
            next_action="Buka halaman Training & Experiment lalu jalankan keempat skenario eksperimen.",
            expected_output=(
                "Tabel perbandingan 4 skenario, detail classification report & confusion matrix, "
                "analisis dampak SMOTE, inspeksi prediksi data uji, dan unduhan laporan."
            ),
        )
        return

    if is_stale:
        render_methodology_notice(
            title="Peringatan Artifact Kedaluwarsa",
            message=(
                "Data atau konfigurasi upstream berubah sejak hasil evaluasi ini dibuat. "
                "Jalankan ulang eksperimen pada halaman Training & Experiment."
            ),
            variant="warning",
        )

    summary_table = comparison["summary_table"]
    best_ids = comparison["best_scenario_ids"]
    best_names = [r["scenario_name"] for r in summary_table if r["scenario_id"] in best_ids]

    st.subheader("1. Perbandingan Utama Keempat Skenario")
    render_info_cards(
        [
            ("Sampel Data Uji", f"{comparison['test_sample_count']:,}", "Identik untuk semua skenario"),
            ("Metrik Utama", "Macro F1-Score", "Rata-rata F1 tanpa bobot kelas"),
            (
                "Skenario Terbaik" if not comparison["is_tie"] else "Skenario Terbaik (Seri)",
                ", ".join(best_names),
                f"Macro F1 = {comparison['best_macro_f1']:.4f}",
            ),
            ("Run ID Aktif", exp_sum["run_id"], f"Total waktu: {exp_sum['timings']['total_experiment_seconds']}s"),
        ]
    )

    comp_df = pd.DataFrame(
        [
            {
                "Skenario": row["scenario_name"],
                "Accuracy": round(row["accuracy"], 4),
                "Macro Precision": round(row["macro_precision"], 4),
                "Macro Recall": round(row["macro_recall"], 4),
                "Macro F1-Score": round(row["macro_f1"], 4),
                "Weighted F1": round(row["weighted_f1"], 4),
                "Train (s)": row["train_time_seconds"],
                "Prediksi (s)": row["predict_time_seconds"],
                "Terbaik (Macro F1)": "Terbaik" if row["scenario_id"] in best_ids else "",
            }
            for row in summary_table
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("2. Detail Evaluasi per Skenario")
    scenario_map = {sname: sid for sid, sname, _, _ in SCENARIO_DEFINITIONS}
    selected_name = st.selectbox("Pilih Skenario", options=list(scenario_map.keys()))
    selected_id = scenario_map[selected_name]

    cls_rep = manager.get_scenario_classification_report(selected_id)
    cm_data = manager.get_scenario_confusion_matrix(selected_id)
    pred_df = manager.get_scenario_predictions(selected_id)

    if cls_rep and cm_data:
        c_left, c_right = st.columns([1.15, 1])
        with c_left:
            per_cls_rows = [
                {
                    "Kelas": lbl,
                    "Precision": round(cls_rep["per_class"][lbl]["precision"], 4),
                    "Recall": round(cls_rep["per_class"][lbl]["recall"], 4),
                    "F1-Score": round(cls_rep["per_class"][lbl]["f1_score"], 4),
                    "Support": cls_rep["per_class"][lbl]["support"],
                }
                for lbl in LABEL_ORDER
            ]
            m = cls_rep["metrics"]
            per_cls_rows.extend(
                [
                    {
                        "Kelas": "Macro Avg",
                        "Precision": round(m["macro_precision"], 4),
                        "Recall": round(m["macro_recall"], 4),
                        "F1-Score": round(m["macro_f1"], 4),
                        "Support": cls_rep["test_sample_count"],
                    },
                    {
                        "Kelas": "Weighted Avg",
                        "Precision": round(m["weighted_precision"], 4),
                        "Recall": round(m["weighted_recall"], 4),
                        "F1-Score": round(m["weighted_f1"], 4),
                        "Support": cls_rep["test_sample_count"],
                    },
                ]
            )
            st.markdown(f"**Classification Report — {selected_name}**")
            st.dataframe(pd.DataFrame(per_cls_rows), use_container_width=True, hide_index=True)
            st.caption(
                f"Accuracy: `{m['accuracy']:.4f}` | Sampel uji: `{cls_rep['test_sample_count']}` | "
                f"Training: `{cls_rep['timing']['train_time_seconds']}s` | "
                f"Prediksi: `{cls_rep['timing']['predict_time_seconds']}s`"
            )

        with c_right:
            labels = cm_data["labels"]
            cm_mat = cm_data["matrix"]
            fig_cm = px.imshow(
                cm_mat,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Label Prediksi", y="Label Referensi", color="Jumlah"),
                title=f"Confusion Matrix — {selected_name}",
            )
            fig_cm.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                margin=dict(t=45, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("3. Analisis Dampak SMOTE (Selisih Poin Persentase)")
    pw = comparison["pairwise_comparisons"]
    impact_rows = []
    for key in ("nb_smote_impact", "svm_smote_impact", "nb_vs_svm_no_smote", "nb_vs_svm_with_smote"):
        item = pw[key]
        d = item["metric_differences_pp"]
        pc = item["per_class_differences_pp"]
        impact_rows.append(
            {
                "Perbandingan": item["comparison"],
                "Delta Accuracy (pp)": f"{d['accuracy']:+.2f}",
                "Delta Macro Prec (pp)": f"{d['macro_precision']:+.2f}",
                "Delta Macro Recall (pp)": f"{d['macro_recall']:+.2f}",
                "Delta Macro F1 (pp)": f"{d['macro_f1']:+.2f}",
                "Recall Netral (pp)": f"{pc['Netral']['recall_pp']:+.2f}",
                "F1 Netral (pp)": f"{pc['Netral']['f1_score_pp']:+.2f}",
                "Recall Positif (pp)": f"{pc['Positif']['recall_pp']:+.2f}",
                "F1 Positif (pp)": f"{pc['Positif']['f1_score_pp']:+.2f}",
            }
        )
    st.dataframe(pd.DataFrame(impact_rows), use_container_width=True, hide_index=True)
    st.caption(comparison["statistical_note"])

    st.subheader("4. Inspeksi Prediksi Data Uji")
    if pred_df is not None:
        p1, p2 = st.columns([3, 1])
        with p1:
            q_pred = st.text_input("Cari teks ulasan pada prediksi", placeholder="Kata kunci...")
        with p2:
            only_errors = st.checkbox("Hanya Prediksi Salah")

        filtered_pred = pred_df
        if q_pred:
            filtered_pred = filtered_pred[
                filtered_pred["content"].astype(str).str.contains(q_pred, case=False, na=False)
                | filtered_pred["final_text"].astype(str).str.contains(q_pred, case=False, na=False)
            ]
        if only_errors:
            filtered_pred = filtered_pred[~filtered_pred["is_correct"]]

        page_size = 20
        total_p = len(filtered_pred)
        total_pages = max(1, (total_p + page_size - 1) // page_size)
        page_num = st.number_input("Halaman Prediksi", min_value=1, max_value=total_pages, value=1, step=1)
        start_i = (page_num - 1) * page_size
        st.caption(f"Menampilkan {min(start_i + 1, total_p)}–{min(start_i + page_size, total_p)} dari {total_p:,} sampel uji.")
        display_df = filtered_pred.iloc[start_i : start_i + page_size].copy()
        display_df["Status"] = display_df["is_correct"].map({True: "Benar", False: "Salah"})
        st.dataframe(
            display_df[["content", "final_text", "reference_label", "predicted_label", "Status"]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("5. Unduh Artifact Evaluasi")
    dl1, dl2, dl3, dl4, dl5 = st.columns(5)
    with dl1:
        st.download_button(
            "Comparison JSON",
            data=json.dumps(comparison, indent=2, ensure_ascii=False),
            file_name="evaluation_comparison.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl2:
        if cls_rep:
            st.download_button(
                "Report Skenario JSON",
                data=json.dumps(cls_rep, indent=2, ensure_ascii=False),
                file_name=f"classification_report_{selected_id}.json",
                mime="application/json",
                use_container_width=True,
            )
    with dl3:
        if cm_data:
            st.download_button(
                "Confusion Matrix JSON",
                data=json.dumps(cm_data, indent=2, ensure_ascii=False),
                file_name=f"confusion_matrix_{selected_id}.json",
                mime="application/json",
                use_container_width=True,
            )
    with dl4:
        if pred_df is not None:
            st.download_button(
                "Prediksi CSV",
                data=pred_df.to_csv(index=False).encode("utf-8"),
                file_name=f"predictions_{selected_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with dl5:
        if exp_cfg:
            st.download_button(
                "Config Eksperimen JSON",
                data=json.dumps(exp_cfg, indent=2, ensure_ascii=False),
                file_name="experiment_config.json",
                mime="application/json",
                use_container_width=True,
            )
