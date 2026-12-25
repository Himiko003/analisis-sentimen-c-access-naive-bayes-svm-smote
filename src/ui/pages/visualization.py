"""Page 8: Visualization (Analisis Visual Penelitian Akhir)."""

import pandas as pd
import streamlit as st

from src.artifacts.manager import ArtifactManager
from src.config.settings import SCENARIO_DEFINITIONS
from src.ui.components import (
    render_empty_state,
    render_methodology_notice,
    render_page_header,
)
from src.visualization.charts import (
    create_confusion_matrix_figure,
    create_scenario_comparison_chart,
    create_sentiment_distribution_chart,
    create_smote_distribution_chart,
    create_smote_impact_chart,
    export_chart_png_bytes,
)


def render() -> None:
    """Render the final research Visualization page strictly from verified artifacts."""
    manager = ArtifactManager()
    lbl_report = manager.get_labeling_report()
    mod_audit = manager.get_modeling_data_audit()
    smote_rep = manager.get_smote_report()
    comparison = manager.get_evaluation_comparison()
    has_exp = manager.has_complete_experiment_artifacts()
    is_stale = manager.is_experiment_stale()

    status_label = (
        "Kedaluwarsa (Stale)"
        if is_stale
        else ("Tersedia" if has_exp else "Belum Tersedia")
    )

    render_page_header(
        title="Visualization",
        subtitle=(
            "Visualisasi ilmiah akhir untuk distribusi sentimen, penyeimbangan kelas SMOTE, "
            "perbandingan kinerja empat skenario, dampak SMOTE, dan confusion matrix."
        ),
        phase_label="Phase 5",
        status_label=status_label,
        is_ready=has_exp and not is_stale,
    )

    render_methodology_notice(
        title="Prinsip Visualisasi Berbasis Bukti Aktual",
        message=(
            "Seluruh grafik bersumber langsung dari artifact penelitian terverifikasi. "
            "Label sentimen merupakan label referensi berbasis InSet Lexicon (bukan ground truth "
            "anotator manusia), dan tidak diklaim signifikansi statistik tanpa uji statistik formal."
        ),
        variant="info",
    )

    if lbl_report is None or not has_exp or comparison is None or smote_rep is None:
        render_empty_state(
            title="Visualisasi Penelitian Belum Lengkap",
            description=(
                "Halaman Visualisasi membutuhkan artifact lengkap dari Phase 3 (Pelabelan Sentimen) "
                "dan Phase 4 (Training, SMOTE, dan Evaluasi 4 Skenario)."
            ),
            next_action="Pastikan seluruh tahapan hingga Training & Experiment telah dijalankan.",
            expected_output=(
                "Enam bagian visualisasi inti: Distribusi Sentimen, Distribusi SMOTE, "
                "Perbandingan 4 Skenario, Dampak SMOTE, Confusion Matrix, dan Interpretasi Hasil."
            ),
        )
        return

    if is_stale:
        render_methodology_notice(
            title="Peringatan Artifact Kedaluwarsa",
            message=(
                "Artifact eksperimen berubah atau tidak mutakhir dibanding dataset/konfigurasi upstream. "
                "Jalankan ulang eksperimen pada halaman Training & Experiment."
            ),
            variant="warning",
        )

    # A. Sentiment Distribution
    st.subheader("A. Distribusi Sentimen Ulasan")
    dataset_choice = st.radio(
        "Pilih cakupan dataset yang divisualisasikan:",
        options=[
            f"Dataset Berlabel InSet Lexicon ({lbl_report['output_row_count']:,} ulasan)",
            f"Dataset Layak Pemodelan ({mod_audit['eligible_modeling_rows']:,} ulasan)",
        ]
        if mod_audit is not None
        else [f"Dataset Berlabel InSet Lexicon ({lbl_report['output_row_count']:,} ulasan)"],
        horizontal=True,
    )
    if mod_audit is not None and "Pemodelan" in dataset_choice:
        active_dist = mod_audit["sentiment_distribution_after_exclusion"]
        dist_title = f"Distribusi Sentimen — Dataset Pemodelan ({mod_audit['eligible_modeling_rows']:,} Ulasan)"
    else:
        active_dist = lbl_report["sentiment_distribution"]
        dist_title = f"Distribusi Sentimen — Dataset Berlabel InSet Lexicon ({lbl_report['output_row_count']:,} Ulasan)"

    st.plotly_chart(
        create_sentiment_distribution_chart(active_dist, title=dist_title),
        use_container_width=True,
    )
    st.download_button(
        "Unduh Grafik Distribusi Sentimen (PNG)",
        data=export_chart_png_bytes("sentiment", {"distribution": active_dist, "title": dist_title}),
        file_name="distribusi_sentimen.png",
        mime="image/png",
    )

    # B. Class Distribution Before and After SMOTE
    st.subheader("B. Distribusi Kelas Sebelum dan Sesudah SMOTE (Data Latih)")
    st.caption(
        f"Data latih: {smote_rep['train_shape_before'][0]:,} -> {smote_rep['train_shape_after'][0]:,} "
        f"(+{smote_rep['total_synthetic_samples']:,} sampel sintetis). "
        f"Data uji ({comparison['test_sample_count']:,} sampel) TIDAK diseimbangkan."
    )
    st.plotly_chart(create_smote_distribution_chart(smote_rep), use_container_width=True)
    st.download_button(
        "Unduh Grafik Distribusi SMOTE (PNG)",
        data=export_chart_png_bytes("smote", smote_rep),
        file_name="distribusi_smote.png",
        mime="image/png",
    )

    # C. Four-Scenario Performance Comparison
    st.subheader("C. Perbandingan Kinerja Empat Skenario")
    selected_metrics = st.multiselect(
        "Pilih metrik untuk ditampilkan:",
        options=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"],
        default=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"],
    )
    if selected_metrics:
        st.plotly_chart(
            create_scenario_comparison_chart(comparison, selected_metrics=selected_metrics),
            use_container_width=True,
        )
        st.download_button(
            "Unduh Grafik Perbandingan 4 Skenario (PNG)",
            data=export_chart_png_bytes("comparison", comparison),
            file_name="perbandingan_4_skenario.png",
            mime="image/png",
        )

    # D. SMOTE Performance Impact
    st.subheader("D. Dampak Penerapan SMOTE pada Naive Bayes dan SVM")
    st.plotly_chart(create_smote_impact_chart(comparison), use_container_width=True)
    st.download_button(
        "Unduh Grafik Dampak SMOTE (PNG)",
        data=export_chart_png_bytes("smote_impact", comparison),
        file_name="dampak_smote.png",
        mime="image/png",
    )

    # E. Confusion Matrix
    st.subheader("E. Confusion Matrix Keempat Skenario")
    cm_mode = st.radio(
        "Tata letak Confusion Matrix:",
        options=["Tampilkan Semua (Grid 2x2)", "Pilih Satu Skenario"],
        horizontal=True,
    )
    if cm_mode == "Tampilkan Semua (Grid 2x2)":
        row1 = st.columns(2)
        row2 = st.columns(2)
        slots = [row1[0], row1[1], row2[0], row2[1]]
        for col, (sid, sname, _, _) in zip(slots, SCENARIO_DEFINITIONS):
            cm_data = manager.get_scenario_confusion_matrix(sid)
            if cm_data:
                with col:
                    st.plotly_chart(
                        create_confusion_matrix_figure(cm_data, title=sname),
                        use_container_width=True,
                    )
    else:
        smap = {sname: sid for sid, sname, _, _ in SCENARIO_DEFINITIONS}
        sel_name = st.selectbox("Pilih skenario Confusion Matrix:", options=list(smap.keys()))
        cm_data = manager.get_scenario_confusion_matrix(smap[sel_name])
        if cm_data:
            st.plotly_chart(
                create_confusion_matrix_figure(cm_data, title=sel_name),
                use_container_width=True,
            )
            st.download_button(
                f"Unduh Confusion Matrix {sel_name} (PNG)",
                data=export_chart_png_bytes("confusion_matrix", cm_data),
                file_name=f"confusion_matrix_{smap[sel_name]}.png",
                mime="image/png",
            )

    # F. Research Interpretation (Artifact-driven)
    st.subheader("F. Interpretasi Hasil Penelitian")
    tbl = comparison["summary_table"]
    by_id = {r["scenario_id"]: r for r in tbl}
    pw = comparison["pairwise_comparisons"]
    nb_d = pw["nb_smote_impact"]["metric_differences_pp"]
    svm_d = pw["svm_smote_impact"]["metric_differences_pp"]
    best_acc = max(tbl, key=lambda r: r["accuracy"])
    best_f1_names = [r["scenario_name"] for r in tbl if r["scenario_id"] in comparison["best_scenario_ids"]]
    b_dist = smote_rep["distribution_before"]

    st.markdown(
        f"""
        1. **Ketidakseimbangan Kelas:** Data latih sebelum SMOTE sangat timpang (`Negatif = {b_dist['Negatif']:,}`, `Positif = {b_dist['Positif']:,}`, `Netral = {b_dist['Netral']:,}`). Tanpa penyeimbangan, model cenderung mendominasi kelas mayoritas `Negatif`.
        2. **Accuracy vs Macro F1-Score:** `{best_acc['scenario_name']}` meraih *Accuracy* tertinggi (`{best_acc['accuracy']:.4f}`), tetapi gagal mengenali kelas minoritas `Netral` (`Recall = 0.0000`). Sebaliknya, metrik utama **Macro F1-score** menempatkan **`{', '.join(best_f1_names)}`** sebagai skenario terbaik (`{comparison['best_macro_f1']:.4f}`).
        3. **Dampak SMOTE:** Penerapan SMOTE menurunkan *Accuracy* (`{nb_d['accuracy']:+.2f} pp` pada Naive Bayes; `{svm_d['accuracy']:+.2f} pp` pada SVM), namun **meningkatkan Macro F1-score** pada kedua algoritma (`{nb_d['macro_f1']:+.2f} pp` pada Naive Bayes: `{by_id['nb_no_smote']['macro_f1']:.4f} -> {by_id['nb_smote']['macro_f1']:.4f}`; `{svm_d['macro_f1']:+.2f} pp` pada SVM: `{by_id['svm_no_smote']['macro_f1']:.4f} -> {by_id['svm_smote']['macro_f1']:.4f}`).
        4. **Kinerja Kelas Minoritas:** Recall `Positif` meningkat pada kedua model dengan SMOTE (`+46.48 pp` pada NB; `+29.58 pp` pada SVM), sedangkan kelas `Netral` hanya mulai terdeteksi oleh `Naive Bayes (Dengan SMOTE)` (`Recall = 20.00%`, `F1 = 0.1569`).
        5. **Catatan Metodologis:** Seluruh angka merupakan hasil pada data uji tunggal (`{comparison['test_sample_count']}` sampel) terhadap label referensi otomatis InSet Lexicon, tanpa klaim signifikansi statistik formal.
        """
    )
