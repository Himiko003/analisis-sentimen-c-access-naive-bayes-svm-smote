"""Page 3: Preprocessing Awal."""

import json

import pandas as pd
import streamlit as st

from src.artifacts.manager import ArtifactManager
from src.config.settings import get_research_config
from src.preprocessing.initial import load_slang_dictionary, run_initial_preprocessing
from src.ui.components import (
    render_empty_state,
    render_info_cards,
    render_methodology_notice,
    render_page_header,
)


def render() -> None:
    """Render the Initial Preprocessing page."""
    config = get_research_config()
    manager = ArtifactManager()
    val_path = manager.paths.validated_dataset_file
    init_path = manager.paths.initial_preprocessed_file
    report = manager.get_initial_preprocessing_report()
    is_stale = manager.is_initial_preprocessing_stale()
    exists = init_path.is_file() and report is not None

    status_label = (
        "Kedaluwarsa (Stale)"
        if is_stale
        else ("Tersedia" if exists else "Belum Tersedia")
    )

    render_page_header(
        title="Preprocessing Awal",
        subtitle=(
            "Tahap pembersihan teks konservatif sebelum pelabelan InSet Lexicon: "
            "cleaning, case folding, tokenizing, dan normalisasi kata tidak baku."
        ),
        phase_label="Phase 2",
        status_label=status_label,
        is_ready=exists and not is_stale,
    )

    render_methodology_notice(
        title="Batasan Metodologi Preprocessing Awal",
        message=(
            "Preprocessing awal mempertahankan kata negasi (tidak, bukan, belum, jangan) dan "
            "tidak melakukan stopword removal, stemming, maupun pelabelan sentimen. "
            "Teks asli pada kolom content tetap dipertahankan."
        ),
        variant="info",
    )

    if not val_path.is_file():
        render_empty_state(
            title="Dataset Tervalidasi Belum Tersedia",
            description=(
                "Tahap Preprocessing Awal membutuhkan data/interim/validated_dataset.csv "
                "yang dihasilkan dari halaman Dataset & Crawling."
            ),
            next_action="Buka halaman Dataset & Crawling dan jalankan seleksi dataset terlebih dahulu.",
            expected_output=(
                "Kolom teks antara (cleaned_text, casefolded_text, tokens, normalized_text), "
                "perbandingan sebelum-sesudah, serta laporan preprocessing awal."
            ),
        )
        return

    if is_stale:
        render_methodology_notice(
            title="Artifact Kedaluwarsa Terdeteksi",
            message=(
                "Dataset tervalidasi atau kamus normalisasi berubah sejak preprocessing awal "
                "terakhir dijalankan. Jalankan ulang preprocessing awal."
            ),
            variant="warning",
        )

    _, dict_status = load_slang_dictionary(manager.paths.slang_dict_file)
    st.subheader("1. Konfigurasi & Status Kamus Normalisasi")
    render_info_cards(
        [
            ("Input Dataset", val_path.name, "Sumber: data/interim/"),
            ("Tahapan Aktif", "4 Tahap", "Cleaning, Case Folding, Tokenizing, Normalisasi"),
            (
                "Kamus Normalisasi",
                "Tersedia" if dict_status.available else "Tidak Tersedia",
                dict_status.message,
            ),
        ]
    )

    if st.button("Jalankan Preprocessing Awal", type="primary"):
        with st.spinner("Menjalankan cleaning, case folding, tokenizing, dan normalisasi..."):
            try:
                res = run_initial_preprocessing(
                    input_csv_path=val_path,
                    config=config.data,
                    paths=manager.paths,
                )
                st.success(
                    f"Preprocessing awal selesai: {res.report['output_row_count']:,} ulasan "
                    f"diproses dalam {res.report['processing_time_seconds']} detik."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menjalankan preprocessing awal: {exc}")

    if not exists or report is None:
        render_empty_state(
            title="Hasil Preprocessing Awal Belum Tersedia",
            description=(
                "Dataset tervalidasi sudah siap, namun pipeline preprocessing awal belum dijalankan."
            ),
            next_action="Klik tombol 'Jalankan Preprocessing Awal' di atas.",
            expected_output=(
                "Ringkasan statistik preprocessing, perbandingan teks sebelum dan sesudah, "
                "serta tabel hasil yang dapat dicari dan diunduh."
            ),
        )
        return

    df_init = pd.read_csv(init_path, encoding="utf-8")

    st.subheader("2. Ringkasan Hasil Preprocessing Awal")
    render_info_cards(
        [
            ("Baris Diproses", f"{report['output_row_count']:,}", f"Waktu: {report['processing_time_seconds']}s"),
            ("Teks Kosong (Sebelum -> Sesudah)", f"{report['empty_before_count']} -> {report['empty_after_count']}", "Tidak ada baris yang dihapus diam-diam"),
            ("Term Dinormalisasi", f"{report['normalized_terms_count']:,}", f"Baris berubah normalisasi: {report['changed_by_normalization']:,}"),
            ("Diubah Cleaning", f"{report['changed_by_cleaning']:,}", f"Diubah case folding: {report['changed_by_casefolding']:,}"),
        ]
    )

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Unduh Initial Preprocessed Dataset (CSV)",
            data=init_path.read_bytes(),
            file_name="initial_preprocessed_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Unduh Initial Preprocessing Report (JSON)",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name="initial_preprocessing_report.json",
            mime="application/json",
            use_container_width=True,
        )

    st.subheader("3. Perbandingan Sebelum dan Sesudah (Per Ulasan)")
    max_idx = max(0, len(df_init) - 1)
    selected_idx = st.number_input("Pilih indeks ulasan untuk inspeksi detail", min_value=0, max_value=max_idx, value=0, step=1)
    row = df_init.iloc[int(selected_idx)]
    comparison_df = pd.DataFrame(
        [
            {"Tahap": "Teks Asli (content)", "Hasil": str(row["content"])},
            {"Tahap": "1. Cleaning (cleaned_text)", "Hasil": str(row["cleaned_text"])},
            {"Tahap": "2. Case Folding (casefolded_text)", "Hasil": str(row["casefolded_text"])},
            {"Tahap": "3. Tokenizing (tokens)", "Hasil": str(row["tokens"])},
            {"Tahap": "4. Normalisasi (normalized_text)", "Hasil": str(row["normalized_text"])},
        ]
    )
    st.table(comparison_df)

    st.subheader("4. Pratinjau Tabel Hasil Preprocessing Awal")
    search_q = st.text_input("Cari kata pada normalized_text atau content", placeholder="Kata kunci...")
    filtered = df_init
    if search_q:
        mask = (
            filtered["content"].astype(str).str.contains(search_q, case=False, na=False)
            | filtered["normalized_text"].astype(str).str.contains(search_q, case=False, na=False)
        )
        filtered = filtered[mask]

    page_size = 20
    total_rows = len(filtered)
    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    page_num = st.number_input("Halaman Tabel", min_value=1, max_value=total_pages, value=1, step=1)
    start_i = (page_num - 1) * page_size
    st.caption(f"Menampilkan {min(start_i + 1, total_rows)}–{min(start_i + page_size, total_rows)} dari {total_rows:,} baris.")
    st.dataframe(
        filtered.iloc[start_i : start_i + page_size][
            ["content", "cleaned_text", "casefolded_text", "tokens", "normalized_text"]
        ],
        use_container_width=True,
        hide_index=True,
    )
