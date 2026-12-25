"""Page 5: Preprocessing Lanjutan (NLTK Stopword Removal + Sastrawi Stemming)."""

import json

import pandas as pd
import streamlit as st

from src.artifacts.manager import ArtifactManager
from src.config.settings import get_research_config
from src.preprocessing.advanced import (
    NLTKResourceError,
    get_sastrawi_version,
    load_stopword_resources,
    run_advanced_preprocessing,
)
from src.ui.components import (
    render_empty_state,
    render_info_cards,
    render_methodology_notice,
    render_page_header,
)


def render() -> None:
    """Render the Advanced Preprocessing page in Bahasa Indonesia."""
    config = get_research_config()
    manager = ArtifactManager()
    labeled_path = manager.paths.labeled_dataset_file
    final_path = manager.paths.final_preprocessed_file
    report = manager.get_advanced_preprocessing_report()
    is_stale = manager.is_advanced_preprocessing_stale()
    exists = final_path.is_file() and report is not None

    status_label = (
        "Kedaluwarsa (Stale)"
        if is_stale
        else ("Tersedia" if exists else "Belum Tersedia")
    )

    render_page_header(
        title="Preprocessing Lanjutan",
        subtitle=(
            "Penghapusan stopword bahasa Indonesia (NLTK + stopword domain C-Access) dengan "
            "mempertahankan kata negasi, dilanjutkan stemming bahasa Indonesia menggunakan Sastrawi."
        ),
        phase_label="Phase 3",
        status_label=status_label,
        is_ready=exists and not is_stale,
    )

    render_methodology_notice(
        title="Aturan Pemeliharaan Label & Kata Negasi",
        message=(
            "Stopword removal dan stemming Sastrawi dilakukan SETELAH pelabelan sentimen. "
            "Skor dan label sentimen dipertahankan tetap utuh tanpa dihitung ulang. "
            "Kata negasi (tidak, bukan, belum, jangan) wajib dipertahankan."
        ),
        variant="info",
    )

    if not labeled_path.is_file():
        render_empty_state(
            title="Dataset Berlabel Sentimen Belum Tersedia",
            description=(
                "Tahap Preprocessing Lanjutan membutuhkan data/interim/labeled_dataset.csv "
                "dari halaman Pelabelan Sentimen."
            ),
            next_action="Buka halaman Pelabelan Sentimen dan jalankan pelabelan InSet Lexicon terlebih dahulu.",
            expected_output=(
                "Dataset final siap latih di data/processed/final_preprocessed_dataset.csv, "
                "ringkasan token terhapus & stemming, serta perbandingan teks sebelum-sesudah."
            ),
        )
        return

    if is_stale:
        render_methodology_notice(
            title="Artifact Preprocessing Lanjutan Kedaluwarsa",
            message=(
                "Dataset berlabel atau konfigurasi stopword/stemming telah berubah. "
                "Jalankan ulang preprocessing lanjutan."
            ),
            variant="warning",
        )

    nltk_ready = False
    nltk_msg = ""
    try:
        sw_status = load_stopword_resources(
            domain_stopwords=config.labeling.domain_stopwords,
            protected_negations=config.labeling.negation_words,
        )
        nltk_ready = True
        nltk_msg = sw_status.message
    except NLTKResourceError as exc:
        nltk_msg = str(exc)

    sastrawi_ver = get_sastrawi_version()
    sastrawi_ready = sastrawi_ver != "not-installed"
    input_count = len(pd.read_csv(labeled_path, encoding="utf-8", usecols=["sentiment_label"]))

    st.subheader("1. Status Input & Konfigurasi Pipeline")
    render_info_cards(
        [
            ("Dataset Input", f"{input_count:,} ulasan", labeled_path.name),
            ("NLTK Stopwords", "Tersedia" if nltk_ready else "Tidak Tersedia", nltk_msg),
            ("Sastrawi Stemmer", f"v{sastrawi_ver}" if sastrawi_ready else "Tidak Tersedia", "Stemming bahasa Indonesia aktif"),
            ("Negasi Dilindungi", f"{len(config.labeling.negation_words)} kata", ", ".join(config.labeling.negation_words)),
        ]
    )

    st.caption(
        "**Stopword Domain C-Access (Proposal Bab 3.5):** "
        + ", ".join(config.labeling.domain_stopwords)
    )

    if st.button(
        "Jalankan Preprocessing Lanjutan",
        type="primary",
        disabled=not (nltk_ready and sastrawi_ready),
    ):
        with st.spinner("Menjalankan NLTK stopword removal dan Sastrawi stemming..."):
            try:
                res = run_advanced_preprocessing(
                    input_csv_path=labeled_path,
                    data_config=config.data,
                    labeling_config=config.labeling,
                    paths=manager.paths,
                )
                st.success(
                    f"Preprocessing lanjutan selesai: {res.report['output_row_count']:,} ulasan "
                    f"diproses dalam {res.report['processing_time_seconds']} detik."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menjalankan preprocessing lanjutan: {exc}")

    if not exists or report is None:
        render_empty_state(
            title="Hasil Preprocessing Lanjutan Belum Tersedia",
            description=(
                "Dataset berlabel dan pustaka NLTK/Sastrawi sudah siap, namun proses "
                "preprocessing lanjutan belum dijalankan."
            ),
            next_action="Klik tombol 'Jalankan Preprocessing Lanjutan' di atas.",
            expected_output=(
                "Ringkasan stopword terhapus, jumlah kata hasil stemming Sastrawi, "
                "inspeksi teks kosong, dan perbandingan sebelum-sesudah."
            ),
        )
        return

    df_final = pd.read_csv(final_path, encoding="utf-8")

    st.subheader("2. Ringkasan Hasil Preprocessing Lanjutan")
    render_info_cards(
        [
            ("Ulasan Diproses", f"{report['output_row_count']:,}", f"Waktu: {report['processing_time_seconds']}s"),
            ("Stopword Dihapus", f"{report['tokens_removed_count']:,} token", f"{report['reviews_affected_by_stopwords']:,} ulasan terdampak"),
            ("Term Di-stem Sastrawi", f"{report['terms_changed_by_stemming']:,} token", f"{report['reviews_affected_by_stemming']:,} ulasan terdampak"),
            (
                "Teks Akhir Kosong",
                f"{report['empty_text_after_advanced_count']:,}",
                f"Sebelum lanjutan: {report['empty_text_before_advanced_count']:,} (label tetap dipertahankan)",
            ),
        ]
    )

    if report["empty_text_after_advanced_count"] > 0:
        render_methodology_notice(
            title="Catatan Kualitas Data (Teks Akhir Kosong)",
            message=(
                f"Terdapat {report['empty_text_after_advanced_count']} ulasan dengan final_text kosong "
                "(indeks: "
                + ", ".join(map(str, report.get("empty_final_text_indices", [])))
                + "). Baris tetap dipertahankan dengan empty_text_flag=True untuk ditinjau sebelum pemodelan Phase 4."
            ),
            variant="warning",
        )

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Unduh Final Preprocessed Dataset (CSV)",
            data=final_path.read_bytes(),
            file_name="final_preprocessed_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Unduh Advanced Preprocessing Report (JSON)",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name="advanced_preprocessing_report.json",
            mime="application/json",
            use_container_width=True,
        )

    st.subheader("3. Perbandingan Sebelum dan Sesudah (Per Ulasan)")
    idx = st.number_input(
        "Pilih indeks ulasan untuk perbandingan detail",
        min_value=0,
        max_value=max(0, len(df_final) - 1),
        value=0,
        step=1,
    )
    row = df_final.iloc[int(idx)]
    comp_df = pd.DataFrame(
        [
            {"Tahap": "Ulasan Asli (content)", "Teks": str(row["content"])},
            {"Tahap": "Hasil Preprocessing Awal (normalized_text)", "Teks": str(row["normalized_text"])},
            {"Tahap": "Setelah Stopword Removal (stopword_removed_text)", "Teks": str(row["stopword_removed_text"])},
            {"Tahap": "Setelah Stemming Sastrawi (stemmed_text)", "Teks": str(row["stemmed_text"])},
            {"Tahap": "Teks Final (final_text)", "Teks": str(row["final_text"])},
            {"Tahap": "Label & Skor Sentimen (Dipertahankan)", "Teks": f"{row['sentiment_label']} (skor={row['sentiment_score']})"},
        ]
    )
    st.table(comp_df)

    st.subheader("4. Pratinjau Dataset Final Siap Latih")
    search_q = st.text_input("Cari kata pada final_text atau content", placeholder="Kata kunci...")
    filtered = df_final
    if search_q:
        mask = (
            filtered["content"].astype(str).str.contains(search_q, case=False, na=False)
            | filtered["final_text"].astype(str).str.contains(search_q, case=False, na=False)
        )
        filtered = filtered[mask]

    page_size = 20
    total_rows = len(filtered)
    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    page_num = st.number_input("Halaman Tabel", min_value=1, max_value=total_pages, value=1, step=1)
    start_i = (page_num - 1) * page_size
    st.caption(f"Menampilkan {min(start_i + 1, total_rows)}–{min(start_i + page_size, total_rows)} dari {total_rows:,} ulasan.")
    st.dataframe(
        filtered.iloc[start_i : start_i + page_size][
            ["content", "normalized_text", "stopword_removed_text", "final_text", "sentiment_label", "empty_text_flag"]
        ],
        use_container_width=True,
        hide_index=True,
    )
