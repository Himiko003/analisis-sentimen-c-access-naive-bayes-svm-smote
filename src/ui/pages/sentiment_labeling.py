"""Page 4: Pelabelan Sentimen (InSet Lexicon)."""

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.artifacts.manager import ArtifactManager
from src.config.settings import get_research_config
from src.labeling.lexicon import LexiconLoadError, load_inset_lexicon
from src.labeling.sentiment import run_sentiment_labeling
from src.ui.components import (
    render_empty_state,
    render_info_cards,
    render_methodology_notice,
    render_page_header,
)


def render() -> None:
    """Render the Sentiment Labeling page in Bahasa Indonesia."""
    config = get_research_config()
    manager = ArtifactManager()
    init_path = manager.paths.initial_preprocessed_file
    labeled_path = manager.paths.labeled_dataset_file
    report = manager.get_labeling_report()
    manifest = manager.get_lexicon_manifest()
    is_stale = manager.is_labeling_stale()
    exists = labeled_path.is_file() and report is not None

    status_label = (
        "Kedaluwarsa (Stale)"
        if is_stale
        else ("Tersedia" if exists else "Belum Tersedia")
    )

    render_page_header(
        title="Pelabelan Sentimen (InSet Lexicon)",
        subtitle=(
            "Pelabelan otomatis berbasis leksikon menggunakan InSet Lexicon dengan "
            "perhitungan skor polaritas dan penanganan kata negasi."
        ),
        phase_label="Phase 3",
        status_label=status_label,
        is_ready=exists and not is_stale,
    )

    render_methodology_notice(
        title="Prinsip Integritas & Keterbatasan Pelabelan Leksikon",
        message=(
            "Aturan klasifikasi sesuai proposal: S(d) > 0 (Positif), S(d) < 0 (Negatif), "
            "S(d) == 0 (Netral). Rating bintang tidak pernah digunakan sebagai label sentimen. "
            "Label hasil InSet Lexicon adalah label referensi evaluasi otomatis, bukan "
            "ground truth yang divalidasi anotator manusia."
        ),
        variant="warning",
    )

    if not init_path.is_file():
        render_empty_state(
            title="Dataset Preprocessing Awal Belum Tersedia",
            description=(
                "Tahap pelabelan sentimen membutuhkan data/interim/initial_preprocessed_dataset.csv "
                "dari halaman Preprocessing Awal."
            ),
            next_action="Selesaikan Preprocessing Awal terlebih dahulu sebelum menjalankan pelabelan.",
            expected_output=(
                "Distribusi kelas sentimen (Positif, Negatif, Netral), cakupan leksikon, "
                "statistik negasi, serta inspeksi skor polaritas per ulasan."
            ),
        )
        return

    if is_stale:
        render_methodology_notice(
            title="Artifact Pelabelan Kedaluwarsa",
            message=(
                "Dataset input, file InSet Lexicon, atau konfigurasi pelabelan telah berubah "
                "sejak pelabelan terakhir dijalankan. Jalankan ulang pelabelan sentimen."
            ),
            variant="warning",
        )

    lexicon_available = False
    lexicon_caption = "File leksikon belum ditemukan di data/lexicon/."
    loaded_lex = None
    try:
        loaded_lex = load_inset_lexicon(
            conflict_policy=config.labeling.conflict_policy,
            write_manifest=False,
            paths=manager.paths,
        )
        lexicon_available = True
        lexicon_caption = (
            f"{loaded_lex.manifest['source_repo']} | "
            f"Positif: {loaded_lex.manifest['files']['positive']['unique_entries']:,}, "
            f"Negatif: {loaded_lex.manifest['files']['negative']['unique_entries']:,}"
        )
    except LexiconLoadError as exc:
        lexicon_caption = str(exc)

    df_input_count = len(pd.read_csv(init_path, encoding="utf-8", usecols=["normalized_text"]))

    st.subheader("1. Status Input & Konfigurasi Pelabelan")
    render_info_cards(
        [
            ("Dataset Input", f"{df_input_count:,} ulasan", init_path.name),
            (
                "Kamus InSet Lexicon",
                "Tersedia" if lexicon_available else "Tidak Tersedia",
                lexicon_caption,
            ),
            (
                "Aturan Negasi (Usulan)",
                f"Window = {config.labeling.negation_window}",
                "Kata negasi: " + ", ".join(config.labeling.negation_words),
            ),
            (
                "Kebijakan Konflik InSet",
                config.labeling.conflict_policy,
                "Cakupan leksikon dicatat terpisah sebagai metrik diagnostik",
            ),
        ]
    )

    if st.button(
        "Jalankan Pelabelan Sentimen",
        type="primary",
        disabled=not lexicon_available,
    ):
        with st.spinner("Menghitung skor polaritas InSet Lexicon dan penanganan negasi..."):
            try:
                res = run_sentiment_labeling(
                    input_csv_path=init_path,
                    lexicon=loaded_lex,
                    data_config=config.data,
                    labeling_config=config.labeling,
                    paths=manager.paths,
                )
                dist = res.report["sentiment_distribution"]
                st.success(
                    f"Pelabelan selesai ({res.report['output_row_count']:,} ulasan): "
                    f"Positif={dist['Positif']:,}, Negatif={dist['Negatif']:,}, Netral={dist['Netral']:,}."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menjalankan pelabelan sentimen: {exc}")

    if not exists or report is None:
        render_empty_state(
            title="Data Berlabel Sentimen Belum Tersedia",
            description=(
                "Dataset preprocessing awal dan InSet Lexicon sudah siap, namun proses "
                "pelabelan sentimen belum dijalankan."
            ),
            next_action="Klik tombol 'Jalankan Pelabelan Sentimen' di atas.",
            expected_output=(
                "Distribusi sentimen Positif/Negatif/Netral, grafik batang distribusi, "
                "diagnostik cakupan leksikon, dan tabel inspeksi skor polaritas."
            ),
        )
        return

    df_labeled = pd.read_csv(labeled_path, encoding="utf-8")
    dist = report["sentiment_distribution"]
    pcts = report["sentiment_percentages"]
    cov = report["lexicon_coverage"]
    zero_bd = report["zero_polarity_breakdown"]
    neg_stats = report["negation_statistics"]

    st.subheader("2. Hasil Pelabelan Sentimen")
    render_info_cards(
        [
            ("Total Diproses", f"{report['output_row_count']:,}", f"Waktu: {report['processing_time_seconds']}s"),
            ("Positif (S > 0)", f"{dist['Positif']:,}", f"{pcts['Positif']}% dari {pcts['denominator']:,} ulasan"),
            ("Negatif (S < 0)", f"{dist['Negatif']:,}", f"{pcts['Negatif']}% dari {pcts['denominator']:,} ulasan"),
            ("Netral (S == 0)", f"{dist['Netral']:,}", f"{pcts['Netral']}% dari {pcts['denominator']:,} ulasan"),
        ]
    )

    chart_df = pd.DataFrame(
        [
            {
                "Sentimen": "Positif",
                "Jumlah": dist["Positif"],
                "Persentase": pcts["Positif"],
                "Label": f"{dist['Positif']:,} ({pcts['Positif']}%)",
            },
            {
                "Sentimen": "Negatif",
                "Jumlah": dist["Negatif"],
                "Persentase": pcts["Negatif"],
                "Label": f"{dist['Negatif']:,} ({pcts['Negatif']}%)",
            },
            {
                "Sentimen": "Netral",
                "Jumlah": dist["Netral"],
                "Persentase": pcts["Netral"],
                "Label": f"{dist['Netral']:,} ({pcts['Netral']}%)",
            },
        ]
    )
    fig = px.bar(
        chart_df,
        x="Sentimen",
        y="Jumlah",
        color="Sentimen",
        text="Label",
        title="Distribusi Sentimen Hasil Pelabelan InSet Lexicon",
        color_discrete_map={
            "Positif": "#16A34A",
            "Negatif": "#DC2626",
            "Netral": "#64748B",
        },
    )
    fig.update_layout(
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=45, b=20, l=20, r=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("3. Transparansi & Diagnostik Cakupan Leksikon")
    render_info_cards(
        [
            ("Cakupan Leksikon", f"{cov['coverage_percentage_all_rows']}%", f"{cov['reviews_with_lexicon_matches']:,} ulasan memiliki kecocokan"),
            ("Tanpa Kecocokan Leksikon", f"{cov['reviews_without_lexicon_matches']:,}", "Diklasifikasikan Netral (S=0) sesuai proposal"),
            ("Skor Nol dengan Kecocokan", f"{zero_bd['zero_polarity_with_matches']:,}", "Bobot positif & negatif saling meniadakan"),
            ("Penyesuaian Negasi", f"{neg_stats['reviews_with_negation_adjustments']:,} ulasan", f"Total {neg_stats['total_negation_adjustments']:,} penyesuaian negasi"),
        ]
    )
    if cov["empty_text_count"] > 0:
        render_methodology_notice(
            title="Peringatan Data Teks Kosong",
            message=(
                f"Terdapat {cov['empty_text_count']} ulasan dengan teks kosong pasca-preprocessing awal "
                "(ditandai empty_text_flag=True) yang memperoleh skor 0.0 (Netral)."
            ),
            variant="warning",
        )

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Unduh Labeled Dataset (CSV)",
            data=labeled_path.read_bytes(),
            file_name="labeled_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Unduh Labeling Report (JSON)",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name="labeling_report.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl3:
        if manifest is not None:
            st.download_button(
                "Unduh Lexicon Manifest (JSON)",
                data=json.dumps(manifest, indent=2, ensure_ascii=False),
                file_name="lexicon_manifest.json",
                mime="application/json",
                use_container_width=True,
            )

    st.subheader("4. Pratinjau & Inspeksi Perhitungan Polaritas")
    f1, f2 = st.columns([3, 1])
    with f1:
        query = st.text_input("Cari ulasan atau teks ternormalisasi", placeholder="Kata kunci...")
    with f2:
        lbl_filter = st.selectbox("Filter Sentimen", options=["Semua", "Positif", "Negatif", "Netral"])

    filtered = df_labeled
    if query:
        mask = (
            filtered["content"].astype(str).str.contains(query, case=False, na=False)
            | filtered["normalized_text"].astype(str).str.contains(query, case=False, na=False)
        )
        filtered = filtered[mask]
    if lbl_filter != "Semua":
        filtered = filtered[filtered["sentiment_label"] == lbl_filter]

    page_size = 20
    total_rows = len(filtered)
    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    page_num = st.number_input("Halaman Tabel", min_value=1, max_value=total_pages, value=1, step=1)
    start_i = (page_num - 1) * page_size
    st.caption(f"Menampilkan {min(start_i + 1, total_rows)}–{min(start_i + page_size, total_rows)} dari {total_rows:,} ulasan.")
    st.dataframe(
        filtered.iloc[start_i : start_i + page_size][
            ["content", "normalized_text", "sentiment_score", "sentiment_label", "matched_term_count"]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Inspeksi Rincian Skor Polaritas per Ulasan**")
    inspect_idx = st.number_input(
        "Pilih indeks baris dataset berlabel",
        min_value=0,
        max_value=max(0, len(df_labeled) - 1),
        value=0,
        step=1,
    )
    selected_row = df_labeled.iloc[int(inspect_idx)]
    st.write(f"**Ulasan Asli:** {selected_row['content']}")
    st.write(
        f"**Teks Ternormalisasi:** `{selected_row['normalized_text']}` | "
        f"**Skor:** `{selected_row['sentiment_score']}` | "
        f"**Label:** `{selected_row['sentiment_label']}`"
    )
    try:
        terms_detail = json.loads(str(selected_row["matched_terms"]))
    except Exception:
        terms_detail = []
    if terms_detail:
        st.dataframe(pd.DataFrame(terms_detail), use_container_width=True, hide_index=True)
    else:
        st.caption("Tidak ada token yang cocok dengan InSet Lexicon pada ulasan ini.")
