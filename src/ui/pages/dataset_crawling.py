"""Page 2: Dataset & Crawling."""

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.artifacts.manager import ArtifactManager
from src.config.settings import get_research_config
from src.data.crawler import CrawlError, crawl_play_store_reviews
from src.data.loader import DatasetLoadError, list_raw_dataset_sources, load_raw_dataset
from src.data.selection import run_dataset_selection
from src.ui.components import (
    render_empty_state,
    render_info_cards,
    render_methodology_notice,
    render_page_header,
)
from src.ui.theme import PALETTE


def render() -> None:
    """Render the Dataset & Crawling page."""
    config = get_research_config()
    manager = ArtifactManager()
    raw_path = manager.paths.raw_dataset_file
    validated_path = manager.paths.validated_dataset_file
    audit = manager.get_dataset_audit()
    is_stale = manager.is_validated_dataset_stale()
    validated_exists = validated_path.is_file() and audit is not None

    status_label = (
        "Kedaluwarsa (Stale)"
        if is_stale
        else ("Tersedia" if validated_exists else "Belum Tersedia")
    )

    render_page_header(
        title="Dataset & Crawling",
        subtitle=(
            "Pengelolaan dataset ulasan C-Access (com.kci.access), validasi skema, seleksi periode "
            f"{config.data.period_start_year}–{config.data.period_end_year}, serta penghapusan duplikasi eksak pada atribut content."
        ),
        phase_label="Phase 2",
        status_label=status_label,
        is_ready=validated_exists and not is_stale,
    )

    render_methodology_notice(
        title="Perlindungan Dataset Asli & Kebijakan Data Lineage",
        message=(
            "Dataset asli di data/raw/raw_dataset.csv bersifat read-only dan tidak pernah ditimpa. "
            "Impor CSV maupun crawling Google Play bersifat opsional dan disimpan ke file terpisah. "
            "Rating bintang (score) hanya disimpan sebagai metadata dan BUKAN label sentimen."
        ),
        variant="info",
    )

    if is_stale:
        render_methodology_notice(
            title="Artifact Kedaluwarsa Terdeteksi",
            message=(
                "Checksum dataset sumber berubah sejak validated_dataset.csv terakhir dibuat. "
                "Jalankan ulang seleksi dataset untuk memperbarui artifact."
            ),
            variant="warning",
        )

    st.subheader("1. Sumber Dataset & Aksi Validasi")
    tab_existing, tab_import, tab_crawl = st.tabs(
        [
            "Dataset Penelitian Utama",
            "Impor CSV (Opsional)",
            "Crawling Google Play (Opsional)",
        ]
    )

    with tab_existing:
        available_sources = list_raw_dataset_sources(manager.paths.raw_dir, raw_path)
        if available_sources:
            def _format_source(p: Path) -> str:
                if p.resolve() == raw_path.resolve():
                    return f"{p.name} (Dataset Penelitian Utama)"
                if p.name.startswith("crawled_reviews_"):
                    return f"{p.name} (Hasil Crawling)"
                if p.name.startswith("imported_"):
                    return f"{p.name} (Hasil Impor)"
                return p.name

            selected_source = st.selectbox(
                "Pilih File Sumber Dataset (data/raw/)",
                options=available_sources,
                index=0,
                format_func=_format_source,
            )
            if selected_source.resolve() != raw_path.resolve():
                st.warning(
                    f"Anda memilih sumber non-utama ({selected_source.name}). "
                    "File raw_dataset.csv tetap aman tidak tersentuh, namun hasil di data/interim/, "
                    "data/processed/, dan artifacts/ akan diperbarui mengikuti file terpilih."
                )

            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Muat & Periksa Dataset Terpilih", use_container_width=True):
                    try:
                        _, summary = load_raw_dataset(selected_source, config=config.data)
                        st.session_state["raw_inspection_summary"] = summary
                        st.success(
                            f"Dataset valid ({summary.source_file}): {summary.total_rows:,} baris | "
                            f"SHA-256: {summary.source_sha256[:16]}..."
                        )
                    except DatasetLoadError as exc:
                        st.error(str(exc))
            with col_b:
                if st.button(
                    "Jalankan Seleksi & Simpan Dataset Tervalidasi",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("Memvalidasi periode, kualitas data, dan duplikasi..."):
                        try:
                            result = run_dataset_selection(
                                source_path=selected_source,
                                config=config.data,
                                paths=manager.paths,
                            )
                            st.success(
                                f"Seleksi selesai: {result.audit_report['original_row_count']:,} "
                                f"-> {result.audit_report['final_row_count']:,} ulasan valid."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Gagal menjalankan seleksi dataset: {exc}")

            if "raw_inspection_summary" in st.session_state:
                s = st.session_state["raw_inspection_summary"]
                st.caption(
                    f"Pemeriksaan terakhir ({s.source_file}): {s.total_rows:,} baris | "
                    f"Missing content: {s.missing_content_count} | Empty content: {s.empty_content_count} | "
                    f"Invalid date: {s.invalid_date_count} | Invalid score: {s.invalid_score_count} | "
                    f"Rentang: {s.earliest_date} s.d. {s.latest_date}"
                )
        else:
            st.warning(f"Belum ada file CSV sumber ditemukan pada {manager.paths.raw_dir}.")

    with tab_import:
        st.caption(
            "File CSV yang diunggah akan divalidasi dan disimpan sebagai file terpisah di data/raw/ "
            "tanpa menimpa raw_dataset.csv."
        )
        uploaded = st.file_uploader("Pilih file CSV ulasan (kolom: content, score, date)", type=["csv"])
        if uploaded is not None:
            if st.button("Validasi & Simpan Salinan CSV Impor"):
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                import_path = manager.paths.raw_dir / f"imported_{ts}_{Path(uploaded.name).name}"
                import_path.write_bytes(uploaded.getvalue())
                try:
                    _, imp_summary = load_raw_dataset(import_path, config=config.data)
                    st.success(
                        f"CSV impor tersimpan di {import_path.name} "
                        f"({imp_summary.total_rows:,} baris, SHA-256: {imp_summary.source_sha256[:12]}...)."
                    )
                except DatasetLoadError as exc:
                    st.error(f"CSV impor tidak valid: {exc}")

    with tab_crawl:
        st.caption(
            "Crawling bersifat opsional dan mengekspor hasil ke file CSV ber-timestamp baru "
            "tanpa mengubah dataset penelitian utama."
        )
        c1, c2 = st.columns(2)
        with c1:
            pkg_input = st.text_input("Package ID", value=config.data.play_store_package)
        with c2:
            limit_input = st.number_input("Batas Jumlah Ulasan", min_value=10, max_value=5000, value=200, step=50)
        confirm_crawl = st.checkbox(
            "Saya memahami bahwa crawling mengambil data langsung dari Google Play Store dan tidak menimpa raw_dataset.csv."
        )
        if st.button("Mulai Crawling Opsional", disabled=not confirm_crawl):
            progress_bar = st.progress(0, text="Menghubungi Google Play Store...")
            try:
                def _on_progress(done: int, total: int) -> None:
                    progress_bar.progress(min(done / max(total, 1), 1.0), text=f"Mengambil {done}/{total} ulasan...")

                crawl_res = crawl_play_store_reviews(
                    package_id=pkg_input.strip(),
                    limit=int(limit_input),
                    progress_callback=_on_progress,
                    paths=manager.paths,
                    config=config.data,
                )
                progress_bar.empty()
                st.success(
                    f"Berhasil mengambil {crawl_res.total_fetched} ulasan "
                    f"(dalam periode: {crawl_res.in_period_count}, duplikat: {crawl_res.duplicate_count}). "
                    f"Disimpan ke: {crawl_res.output_path.name}"
                )
                st.info(
                    f"Untuk memproses hasil crawling ini ke pipeline, pilih '{crawl_res.output_path.name}' "
                    "pada dropdown 'Pilih File Sumber Dataset' di tab 'Dataset Penelitian Utama'."
                )
            except CrawlError as exc:
                progress_bar.empty()
                st.error(str(exc))

    st.divider()

    if not validated_exists or audit is None:
        render_empty_state(
            title="Dataset Tervalidasi Belum Tersedia",
            description=(
                "Jalankan tombol 'Jalankan Seleksi & Simpan Dataset Tervalidasi' di atas "
                "untuk menghasilkan data/interim/validated_dataset.csv dan artifacts/metrics/dataset_audit.json."
            ),
            next_action="Klik 'Jalankan Seleksi & Simpan Dataset Tervalidasi' pada tab Dataset Penelitian Utama.",
            expected_output=(
                "Metrik ringkas dataset, tabel rekonsiliasi data lineage, grafik distribusi tahun & rating, "
                "serta tabel pratinjau ulasan yang dapat dicari."
            ),
        )
        return

    df_valid = pd.read_csv(validated_path, encoding="utf-8")
    in_period_before_dedup = (
        audit["original_row_count"]
        - audit["missing_content_count"]
        - audit["empty_content_count"]
        - audit["invalid_date_count"]
        - audit["invalid_score_count"]
        - audit["out_of_period_count"]
    )

    st.subheader("2. Ringkasan Dataset Tervalidasi")
    render_info_cards(
        [
            ("Total Awal", f"{audit['original_row_count']:,}", f"Sumber: {audit['source_file_name']}"),
            (f"Dalam Periode ({config.data.period_start_year}–{config.data.period_end_year})", f"{in_period_before_dedup:,}", f"Dikeluarkan luar periode: {audit['out_of_period_count']:,}"),
            ("Duplikat Eksak", f"{audit['duplicate_count']:,}", "Kebijakan: simpan kemunculan pertama"),
            ("Dataset Valid Final", f"{audit['final_row_count']:,}", f"Rekonsiliasi valid: {audit['reconciliation_valid']}"),
        ]
    )

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Unduh Validated Dataset (CSV)",
            data=validated_path.read_bytes(),
            file_name="validated_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Unduh Dataset Audit Report (JSON)",
            data=json.dumps(audit, indent=2, ensure_ascii=False),
            file_name="dataset_audit.json",
            mime="application/json",
            use_container_width=True,
        )

    st.subheader("3. Ringkasan Seleksi & Data Lineage")
    lineage_rows = [
        {"Tahapan": "Dataset Awal", "Dikeluarkan": 0, "Tersisa": audit["original_row_count"], "Keterangan": f"SHA-256: {audit['source_checksum'][:16]}..."},
        {"Tahapan": "Cek Missing Content", "Dikeluarkan": audit["missing_content_count"], "Tersisa": audit["original_row_count"] - audit["missing_content_count"], "Keterangan": "Nilai NaN pada kolom content"},
        {"Tahapan": "Cek Empty/Whitespace Content", "Dikeluarkan": audit["empty_content_count"], "Tersisa": audit["original_row_count"] - audit["missing_content_count"] - audit["empty_content_count"], "Keterangan": "Teks kosong setelah trim"},
        {"Tahapan": "Validasi Tanggal & Skor", "Dikeluarkan": audit["invalid_date_count"] + audit["invalid_score_count"], "Tersisa": in_period_before_dedup + audit["out_of_period_count"], "Keterangan": f"Invalid date: {audit['invalid_date_count']}, Invalid score: {audit['invalid_score_count']}"},
        {"Tahapan": f"Filter Periode {config.data.period_start_year}–{config.data.period_end_year}", "Dikeluarkan": audit["out_of_period_count"], "Tersisa": in_period_before_dedup, "Keterangan": audit["research_period"]},
        {"Tahapan": "Deduplikasi Eksak (content)", "Dikeluarkan": audit["duplicate_count"], "Tersisa": audit["final_row_count"], "Keterangan": audit["duplicate_retention_policy"]},
    ]
    st.dataframe(pd.DataFrame(lineage_rows), use_container_width=True, hide_index=True)

    st.subheader("4. Visualisasi Distribusi Dataset")
    v1, v2 = st.columns(2)
    with v1:
        yr_df = pd.DataFrame(
            [{"Tahun": k, "Jumlah": v} for k, v in audit.get("yearly_distribution", {}).items()]
        )
        if not yr_df.empty:
            fig_yr = px.bar(
                yr_df,
                x="Tahun",
                y="Jumlah",
                title="Distribusi Ulasan Valid per Tahun",
                text="Jumlah",
                color_discrete_sequence=[PALETTE.blue_accent],
            )
            fig_yr.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_yr, use_container_width=True)
    with v2:
        rt_df = pd.DataFrame(
            [{"Rating": f"Bintang {k}", "Jumlah": v} for k, v in audit.get("rating_distribution", {}).items()]
        )
        if not rt_df.empty:
            fig_rt = px.bar(
                rt_df,
                x="Rating",
                y="Jumlah",
                title="Distribusi Rating Bintang (Metadata)",
                text="Jumlah",
                color_discrete_sequence=[PALETTE.navy_secondary],
            )
            fig_rt.update_layout(title_font_size=14, plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_rt, use_container_width=True)

    st.subheader("5. Pratinjau Data Tervalidasi")
    f1, f2 = st.columns([3, 1])
    with f1:
        query = st.text_input("Cari teks ulasan", placeholder="Masukkan kata kunci...")
    with f2:
        score_filter = st.selectbox("Filter Rating", options=["Semua", 1, 2, 3, 4, 5])

    filtered = df_valid
    if query:
        filtered = filtered[filtered["content"].astype(str).str.contains(query, case=False, na=False)]
    if score_filter != "Semua":
        filtered = filtered[filtered["score"] == int(score_filter)]

    page_size = 20
    total_filtered = len(filtered)
    total_pages = max(1, (total_filtered + page_size - 1) // page_size)
    page_num = st.number_input("Halaman", min_value=1, max_value=total_pages, value=1, step=1)
    start_idx = (page_num - 1) * page_size
    st.caption(f"Menampilkan {min(start_idx + 1, total_filtered)}–{min(start_idx + page_size, total_filtered)} dari {total_filtered:,} ulasan.")
    st.dataframe(
        filtered.iloc[start_idx : start_idx + page_size][["content", "date", "score"]],
        use_container_width=True,
        hide_index=True,
    )
