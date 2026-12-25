"""Page 6: Training & Experiment (TF-IDF, Stratified Split, SMOTE, 4 Skenario)."""

import json

import joblib
import pandas as pd
import streamlit as st

from src.artifacts.manager import ArtifactManager
from src.config.settings import LABEL_ORDER, SCENARIO_DEFINITIONS, get_research_config
from src.models.trainer import PIPELINE_STAGE_NAMES, ProgressEvent, run_all_experiments
from src.ui.components import (
    render_empty_state,
    render_info_cards,
    render_methodology_notice,
    render_page_header,
)


def render() -> None:
    """Render the Training & Experiment page in Bahasa Indonesia."""
    config = get_research_config()
    manager = ArtifactManager()
    final_path = manager.paths.final_preprocessed_file
    has_exp = manager.has_complete_experiment_artifacts()
    is_stale = manager.is_experiment_stale()

    status_label = (
        "Kedaluwarsa (Stale)"
        if is_stale
        else ("Tersedia" if has_exp else "Belum Tersedia")
    )

    render_page_header(
        title="Training & Experiment",
        subtitle=(
            "Stratified train-test split (80:20), pembobotan TF-IDF (train-only), penerapan SMOTE "
            "(train-only setelah TF-IDF), dan pelatihan 4 skenario Naive Bayes serta SVM."
        ),
        phase_label="Phase 4",
        status_label=status_label,
        is_ready=has_exp and not is_stale,
    )

    render_methodology_notice(
        title="Jaminan Anti-Data-Leakage & Parameter Usulan",
        message=(
            "TF-IDF di-fit hanya pada data latih (kolom final_text saja). SMOTE diterapkan hanya pada "
            "matriks TF-IDF data latih. Keempat skenario diuji pada data uji yang identik. "
            "Hyperparameter model (random_state=42, MultinomialNB alpha=1.0, SVC kernel='linear' C=1.0, "
            "SMOTE k_neighbors=5) merupakan parameter baseline usulan yang terdokumentasi."
        ),
        variant="warning",
    )

    if not final_path.is_file():
        render_empty_state(
            title="Dataset Preprocessing Lanjutan Belum Tersedia",
            description=(
                "Tahap pelatihan membutuhkan data/processed/final_preprocessed_dataset.csv "
                "dari halaman Preprocessing Lanjutan (Phase 3)."
            ),
            next_action="Selesaikan Phase 2 dan Phase 3 terlebih dahulu.",
            expected_output=(
                "Ringkasan kelayakan dataset modeling, eksekusi 4 skenario pelatihan dengan progres langsung, "
                "serta inspeksi hasil split, TF-IDF, dan SMOTE."
            ),
        )
        return

    if is_stale:
        render_methodology_notice(
            title="Hasil Eksperimen Kedaluwarsa Terdeteksi",
            message=(
                "Dataset preprocessing lanjutan atau konfigurasi eksperimen berubah sejak run terakhir. "
                "Jalankan ulang eksperimen untuk memperbarui seluruh artifact."
            ),
            variant="warning",
        )

    df_final = pd.read_csv(final_path, encoding="utf-8")
    empty_mask = df_final["final_text"].isna() | (df_final["final_text"].astype(str).str.strip() == "")
    total_final_rows = int(len(df_final))
    excluded_empty_count = int(empty_mask.sum())
    eligible_count = total_final_rows - excluded_empty_count
    eligible_dist = df_final.loc[~empty_mask, "sentiment_label"].value_counts().to_dict()

    st.subheader("1. Ringkasan Kelayakan Dataset Input")
    render_info_cards(
        [
            ("Total Preprocessing Lanjutan", f"{total_final_rows:,}", final_path.name),
            ("Teks Kosong Dikecualikan", f"{excluded_empty_count:,}", "Hanya untuk dataset modeling"),
            ("Layak Pemodelan", f"{eligible_count:,}", "Siap split 80:20 stratified"),
            (
                "Distribusi Layak",
                f"Neg {eligible_dist.get('Negatif', 0)} | Pos {eligible_dist.get('Positif', 0)} | Net {eligible_dist.get('Netral', 0)}",
                "Seluruh non-kosong disertakan",
            ),
        ]
    )

    st.subheader("2. Konfigurasi Eksperimen Tetap & Terkontrol")
    cfg_col1, cfg_col2 = st.columns(2)
    with cfg_col1:
        st.markdown(
            f"""
            - **Split Data:** Stratified `{int(config.data.train_size*100)}:{int(config.data.test_size*100)}` (`random_state={config.proposed.random_state}`)
            - **TF-IDF (Baseline Usulan):** `ngram_range={config.proposed.tfidf_ngram_range}`, `max_features={config.proposed.tfidf_max_features}`, fitur=`final_text`
            - **SMOTE (Baseline Usulan):** `sampling_strategy='{config.proposed.smote_sampling_strategy}'`, `k_neighbors={config.proposed.smote_k_neighbors}`, `random_state={config.proposed.random_state}`
            """
        )
    with cfg_col2:
        st.markdown(
            f"""
            - **Naive Bayes:** `MultinomialNB(alpha={config.proposed.naive_bayes_alpha})`
            - **SVM:** `SVC(kernel='{config.proposed.svm_kernel}', C={config.proposed.svm_c}, random_state={config.proposed.random_state})`
            - **4 Skenario:** `nb_no_smote`, `nb_smote`, `svm_no_smote`, `svm_smote`
            """
        )

    st.subheader("3. Eksekusi Pipeline & Progres Langsung")
    allow_run = True
    button_label = "Jalankan Semua Eksperimen"
    if has_exp:
        summary_prev = manager.get_experiment_summary() or {}
        st.info(
            f"Hasil eksperimen tersimpan tersedia (`run_id={summary_prev.get('run_id', '-')}`, "
            f"Macro F1 terbaik={summary_prev.get('best_macro_f1', 0.0):.4f}). "
            "Menjalankan ulang akan menggantikan hasil utama aktif (riwayat run sebelumnya tetap disimpan di artifacts/runs/)."
        )
        confirm_rerun = st.checkbox(
            "Saya memahami bahwa eksekusi ulang akan memperbarui artifact eksperimen utama.",
            key="confirm_rerun_experiment",
        )
        allow_run = confirm_rerun
        button_label = "Jalankan Ulang Semua Eksperimen"

    if st.button(button_label, type="primary", disabled=not allow_run):
        progress_bar = st.progress(0.0, text="Memulai eksperimen...")
        status_placeholder = st.empty()
        stage_states = [
            {
                "No": idx,
                "Tahapan": name,
                "Status": "Menunggu",
                "Waktu (detik)": "-",
                "Keterangan": "",
            }
            for idx, name in enumerate(PIPELINE_STAGE_NAMES, start=1)
        ]
        status_placeholder.dataframe(pd.DataFrame(stage_states), use_container_width=True, hide_index=True)

        def _on_progress(event: ProgressEvent) -> None:
            idx = event.stage_index - 1
            stage_states[idx]["Status"] = event.status
            stage_states[idx]["Waktu (detik)"] = f"{event.elapsed_seconds:.3f}"
            stage_states[idx]["Keterangan"] = event.detail
            frac = (
                event.stage_index / event.total_stages
                if event.status == "Selesai"
                else max((event.stage_index - 1) / event.total_stages, 0.02)
            )
            progress_bar.progress(
                min(frac, 1.0),
                text=f"[{event.stage_index}/{event.total_stages}] {event.stage_name} — {event.status}",
            )
            status_placeholder.dataframe(
                pd.DataFrame(stage_states), use_container_width=True, hide_index=True
            )

        try:
            run_res = run_all_experiments(
                input_csv_path=final_path,
                data_config=config.data,
                model_config=config.proposed,
                paths=manager.paths,
                progress_callback=_on_progress,
            )
            st.success(
                f"Seluruh 4 skenario berhasil dijalankan (`{run_res.run_id}`) dalam "
                f"{run_res.summary['timings']['total_experiment_seconds']} detik! "
                f"Macro F1 terbaik: {run_res.comparison['best_macro_f1']:.4f}."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Eksekusi eksperimen gagal: {exc}")

    if not has_exp:
        render_empty_state(
            title="Belum Ada Hasil Eksperimen yang Tersimpan",
            description=(
                "Dataset final siap pemodelan sudah tersedia, namun pelatihan 4 skenario belum dijalankan."
            ),
            next_action="Klik tombol 'Jalankan Semua Eksperimen' di atas.",
            expected_output=(
                "Hasil split 80:20, metadata TF-IDF, distribusi SMOTE, dan 4 model terlatih "
                "yang dapat diinspeksi di halaman ini maupun dievaluasi di halaman Evaluation & Comparison."
            ),
        )
        return

    split_man = manager.get_split_manifest() or {}
    tfidf_meta = manager.get_tfidf_metadata() or {}
    smote_rep = manager.get_smote_report() or {}
    exp_sum = manager.get_experiment_summary() or {}

    st.subheader("4. Inspeksi Proses & Artifact Tersimpan")
    tab_split, tab_tfidf, tab_smote, tab_models = st.tabs(
        ["Pembagian Data (80:20)", "TF-IDF", "SMOTE (Train-Only)", "Pelatihan 4 Model"]
    )

    with tab_split:
        tr_dist = split_man.get("train_class_distribution", {})
        te_dist = split_man.get("test_class_distribution", {})
        render_info_cards(
            [
                ("Data Latih (80%)", f"{split_man.get('train_rows', 0):,}", f"Neg {tr_dist.get('Negatif',0)} | Net {tr_dist.get('Netral',0)} | Pos {tr_dist.get('Positif',0)}"),
                ("Data Uji (20%)", f"{split_man.get('test_rows', 0):,}", f"Neg {te_dist.get('Negatif',0)} | Net {te_dist.get('Netral',0)} | Pos {te_dist.get('Positif',0)}"),
                ("Overlap ID / Content", f"{split_man.get('overlapping_review_ids',0)} / {split_man.get('overlapping_original_content',0)}", "Terverifikasi bebas kebocoran"),
            ]
        )
        cross_audit = split_man.get("final_text_cross_subset_audit", {})
        st.caption(
            f"Audit final_text lintas subset: {cross_audit.get('test_rows_sharing_final_text_with_train', 0)} "
            "baris uji memiliki final_text identik dengan baris latih (content asli berbeda)."
        )
        train_df = pd.read_csv(manager.paths.train_dataset_file, encoding="utf-8")
        test_df = pd.read_csv(manager.paths.test_dataset_file, encoding="utf-8")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.download_button(
                "Train Dataset (CSV)",
                data=manager.paths.train_dataset_file.read_bytes(),
                file_name="train_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Test Dataset (CSV)",
                data=manager.paths.test_dataset_file.read_bytes(),
                file_name="test_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d3:
            st.download_button(
                "Modeling Dataset (CSV)",
                data=manager.paths.modeling_dataset_file.read_bytes(),
                file_name="modeling_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d4:
            st.download_button(
                "Split & Audit (JSON)",
                data=json.dumps(
                    {
                        "modeling_data_audit": manager.get_modeling_data_audit(),
                        "split_manifest": split_man,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                file_name="split_and_modeling_audit.json",
                mime="application/json",
                use_container_width=True,
            )
        q_split = st.text_input("Cari sampel pada data latih", placeholder="Kata kunci...")
        sample_tr = train_df[train_df["final_text"].astype(str).str.contains(q_split, case=False, na=False)] if q_split else train_df
        st.dataframe(
            sample_tr.head(20)[["review_id", "content", "final_text", "sentiment_label"]],
            use_container_width=True,
            hide_index=True,
        )

    with tab_tfidf:
        tr_shape = tfidf_meta.get("train_matrix_shape", [0, 0])
        te_shape = tfidf_meta.get("test_matrix_shape", [0, 0])
        render_info_cards(
            [
                ("Ukuran Kosakata", f"{tfidf_meta.get('vocabulary_size', 0):,}", "Fit hanya pada data latih"),
                ("Dimensi Matriks Latih", f"{tr_shape[0]} x {tr_shape[1]}", f"Density: {tfidf_meta.get('train_sparse_density', 0)}"),
                ("Dimensi Matriks Uji", f"{te_shape[0]} x {te_shape[1]}", f"All-zero test vectors: {tfidf_meta.get('test_all_zero_vectors', 0)}"),
            ]
        )
        vectorizer = joblib.load(manager.paths.tfidf_vectorizer_file)
        vocab_items = sorted(vectorizer.vocabulary_.items(), key=lambda x: x[0])
        q_vocab = st.text_input("Cari term pada kosakata TF-IDF", placeholder="Contoh: error, bagus, lambat...")
        filtered_vocab = [
            {"Term": term, "Index Kolom": idx}
            for term, idx in vocab_items
            if (not q_vocab or q_vocab.lower() in term)
        ]
        st.caption(f"Menampilkan maksimal 30 dari {len(filtered_vocab):,} term cocok.")
        st.dataframe(pd.DataFrame(filtered_vocab[:30]), use_container_width=True, hide_index=True)

        st.markdown("**Inspeksi Bobot TF-IDF untuk Sampel Data Uji**")
        sel_test_idx = st.number_input(
            "Pilih indeks baris data uji",
            min_value=0,
            max_value=max(0, len(test_df) - 1),
            value=0,
            step=1,
        )
        sel_row = test_df.iloc[int(sel_test_idx)]
        st.write(f"**Ulasan:** {sel_row['content']}")
        st.write(f"**final_text:** `{sel_row['final_text']}`")
        vec_row = vectorizer.transform([str(sel_row["final_text"])])
        inv_vocab = {v: k for k, v in vectorizer.vocabulary_.items()}
        weights_rows = sorted(
            [
                {"Term": inv_vocab[int(c)], "Bobot TF-IDF": round(float(v), 6)}
                for c, v in zip(vec_row.indices, vec_row.data)
            ],
            key=lambda x: -x["Bobot TF-IDF"],
        )
        st.dataframe(pd.DataFrame(weights_rows), use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh TF-IDF Metadata (JSON)",
            data=json.dumps(tfidf_meta, indent=2, ensure_ascii=False),
            file_name="tfidf_metadata.json",
            mime="application/json",
        )

    with tab_smote:
        before_d = smote_rep.get("distribution_before", {})
        after_d = smote_rep.get("distribution_after", {})
        syn_d = smote_rep.get("synthetic_samples_per_class", {})
        render_info_cards(
            [
                ("Latih Sebelum SMOTE", f"{smote_rep.get('train_shape_before', [0])[0]:,}", f"Neg {before_d.get('Negatif',0)} | Net {before_d.get('Netral',0)} | Pos {before_d.get('Positif',0)}"),
                ("Latih Sesudah SMOTE", f"{smote_rep.get('train_shape_after', [0])[0]:,}", f"Neg {after_d.get('Negatif',0)} | Net {after_d.get('Netral',0)} | Pos {after_d.get('Positif',0)}"),
                ("Sampel Sintetis Total", f"+{smote_rep.get('total_synthetic_samples', 0):,}", f"Netral +{syn_d.get('Netral',0)} | Positif +{syn_d.get('Positif',0)}"),
                ("Status Data Uji", "Tidak Diubah", f"Tetap {split_man.get('test_rows', 0):,} sampel asli"),
            ]
        )
        smote_table = pd.DataFrame(
            [
                {
                    "Kelas": lbl,
                    "Sebelum SMOTE": before_d.get(lbl, 0),
                    "Sampel Sintetis": syn_d.get(lbl, 0),
                    "Sesudah SMOTE": after_d.get(lbl, 0),
                }
                for lbl in LABEL_ORDER
            ]
        )
        st.dataframe(smote_table, use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh SMOTE Distribution Report (JSON)",
            data=json.dumps(smote_rep, indent=2, ensure_ascii=False),
            file_name="smote_report.json",
            mime="application/json",
        )

    with tab_models:
        timings = exp_sum.get("timings", {})
        train_t = timings.get("training_seconds", {})
        model_cs = exp_sum.get("model_checksums", {})
        rows_m = []
        for sid, sname, algo, use_smote in SCENARIO_DEFINITIONS:
            rows_m.append(
                {
                    "ID Skenario": sid,
                    "Nama Skenario": sname,
                    "Algoritma": algo,
                    "SMOTE": "Ya" if use_smote else "Tidak",
                    "Durasi Training (detik)": train_t.get(sid, 0.0),
                    "File Model": f"{sid}.joblib",
                    "SHA-256 (Awal)": str(model_cs.get(sid, ""))[:16] + "...",
                }
            )
        st.dataframe(pd.DataFrame(rows_m), use_container_width=True, hide_index=True)
        st.caption(
            f"Run ID Aktif: `{exp_sum.get('run_id', '-')}` | "
            f"Total waktu eksperimen: `{timings.get('total_experiment_seconds', 0.0)}s`"
        )
