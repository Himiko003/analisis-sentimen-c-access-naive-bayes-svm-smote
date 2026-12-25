"""Automated tests for dataset loading, selection, lineage, and mocked crawling."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.artifacts.manager import ArtifactManager
from src.config.settings import AppPaths
from src.data.crawler import CrawlError, crawl_play_store_reviews
from src.data.loader import (
    DatasetLoadError,
    compute_file_sha256,
    list_raw_dataset_sources,
    load_raw_dataset,
)
from src.data.selection import run_dataset_selection


def _make_temp_paths(root: Path) -> AppPaths:
    paths = AppPaths(
        root=root,
        data_dir=root / "data",
        raw_dir=root / "data" / "raw",
        interim_dir=root / "data" / "interim",
        processed_dir=root / "data" / "processed",
        lexicon_dir=root / "data" / "lexicon",
        artifacts_dir=root / "artifacts",
        models_dir=root / "artifacts" / "models",
        metrics_dir=root / "artifacts" / "metrics",
        figures_dir=root / "artifacts" / "figures",
        configs_dir=root / "artifacts" / "configs",
        logs_dir=root / "artifacts" / "logs",
        raw_dataset_file=root / "data" / "raw" / "raw_dataset.csv",
        slang_dict_file=root / "data" / "lexicon" / "slang_dict.csv",
        positive_lexicon_file=root / "data" / "lexicon" / "positive_lexicon.csv",
        negative_lexicon_file=root / "data" / "lexicon" / "negative_lexicon.csv",
        lexicon_manifest_file=root / "artifacts" / "configs" / "lexicon_manifest.json",
        validated_dataset_file=root / "data" / "interim" / "validated_dataset.csv",
        dataset_audit_file=root / "artifacts" / "metrics" / "dataset_audit.json",
        initial_preprocessed_file=root / "data" / "interim" / "initial_preprocessed_dataset.csv",
        initial_preprocessing_report_file=root / "artifacts" / "metrics" / "initial_preprocessing_report.json",
        labeled_dataset_file=root / "data" / "interim" / "labeled_dataset.csv",
        labeling_report_file=root / "artifacts" / "metrics" / "labeling_report.json",
        final_preprocessed_file=root / "data" / "processed" / "final_preprocessed_dataset.csv",
        advanced_preprocessing_report_file=root / "artifacts" / "metrics" / "advanced_preprocessing_report.json",
        modeling_dataset_file=root / "data" / "processed" / "modeling_dataset.csv",
        modeling_data_audit_file=root / "artifacts" / "metrics" / "modeling_data_audit.json",
        train_dataset_file=root / "data" / "processed" / "train_dataset.csv",
        test_dataset_file=root / "data" / "processed" / "test_dataset.csv",
        split_manifest_file=root / "artifacts" / "configs" / "split_manifest.json",
        tfidf_vectorizer_file=root / "artifacts" / "models" / "tfidf_vectorizer.joblib",
        tfidf_metadata_file=root / "artifacts" / "metrics" / "tfidf_metadata.json",
        smote_report_file=root / "artifacts" / "metrics" / "smote_report.json",
        experiment_summary_file=root / "artifacts" / "models" / "experiment_summary.json",
        experiment_config_file=root / "artifacts" / "configs" / "experiment_config.json",
        experiment_runs_dir=root / "artifacts" / "runs",
        evaluation_results_file=root / "artifacts" / "metrics" / "evaluation_comparison.json",
    )
    paths.ensure_directories()
    return paths


class TestDatasetLoader(unittest.TestCase):
    """Test CSV loading and schema/content/date/score validation."""

    def test_valid_csv_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "valid.csv"
            pd.DataFrame(
                [
                    {"content": "Bagus sekali", "score": 5, "date": "2024-05-01 10:00:00"},
                    {"content": "Sering error", "score": 1, "date": "2025-02-10 08:30:00"},
                ]
            ).to_csv(csv_path, index=False)
            df, summary = load_raw_dataset(csv_path)
            self.assertEqual(len(df), 2)
            self.assertEqual(summary.total_rows, 2)
            self.assertEqual(summary.missing_content_count, 0)
            self.assertEqual(summary.empty_content_count, 0)
            self.assertEqual(summary.invalid_date_count, 0)
            self.assertEqual(summary.invalid_score_count, 0)

    def test_missing_and_empty_csv_files_raise_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing.csv"
            with self.assertRaises(DatasetLoadError):
                load_raw_dataset(missing)

            empty = Path(tmpdir) / "empty.csv"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(DatasetLoadError):
                load_raw_dataset(empty)

    def test_missing_required_columns_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "bad_cols.csv"
            pd.DataFrame([{"text": "Halo", "rating": 5}]).to_csv(bad, index=False)
            with self.assertRaises(DatasetLoadError):
                load_raw_dataset(bad)

    def test_inspects_invalid_dates_missing_whitespace_and_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "dirty.csv"
            pd.DataFrame(
                [
                    {"content": None, "score": 5, "date": "2024-01-01 00:00:00"},
                    {"content": "   ", "score": 4, "date": "2024-01-02 00:00:00"},
                    {"content": "Tanggal rusak", "score": 3, "date": "not-a-date"},
                    {"content": "Skor di luar rentang", "score": 9, "date": "2024-01-03 00:00:00"},
                ]
            ).to_csv(csv_path, index=False)
            _, summary = load_raw_dataset(csv_path)
            self.assertEqual(summary.missing_content_count, 1)
            self.assertEqual(summary.empty_content_count, 1)
            self.assertEqual(summary.invalid_date_count, 1)
            self.assertEqual(summary.invalid_score_count, 1)


class TestDatasetSelectionAndLineage(unittest.TestCase):
    """Test deterministic dataset selection, period boundaries, and deduplication."""

    def test_period_boundaries_dedup_and_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            pd.DataFrame(
                [
                    {"content": "Luar 2022", "score": 3, "date": "2022-12-31 23:59:59"},
                    {"content": "Awal 2023", "score": 5, "date": "2023-01-01 00:00:00"},
                    {"content": "Duplikat", "score": 4, "date": "2025-06-15 12:00:00"},
                    {"content": "Duplikat", "score": 1, "date": "2025-06-16 12:00:00"},
                    {"content": "Akhir 2026", "score": 2, "date": "2026-12-31 23:59:59"},
                    {"content": "Luar 2027", "score": 5, "date": "2027-01-01 00:00:00"},
                    {"content": "   ", "score": 5, "date": "2025-01-01 00:00:00"},
                    {"content": "Invalid date", "score": 5, "date": "bad-date"},
                    {"content": "Invalid score", "score": 0, "date": "2025-01-01 00:00:00"},
                ]
            ).to_csv(paths.raw_dataset_file, index=False)

            before_sha = compute_file_sha256(paths.raw_dataset_file)
            result = run_dataset_selection(paths=paths)
            after_sha = compute_file_sha256(paths.raw_dataset_file)

            self.assertEqual(before_sha, after_sha)
            self.assertTrue(result.output_csv_path.is_file())
            self.assertTrue(result.audit_json_path.is_file())
            self.assertEqual(result.audit_report["original_row_count"], 9)
            self.assertEqual(result.audit_report["out_of_period_count"], 2)
            self.assertEqual(result.audit_report["duplicate_count"], 1)
            self.assertEqual(result.audit_report["empty_content_count"], 1)
            self.assertEqual(result.audit_report["invalid_date_count"], 1)
            self.assertEqual(result.audit_report["invalid_score_count"], 1)
            self.assertEqual(result.audit_report["final_row_count"], 3)
            self.assertTrue(result.audit_report["reconciliation_valid"])
            # Deterministic retention: first occurrence of "Duplikat" had score=4
            dup_kept = result.df.loc[result.df["content"] == "Duplikat", "score"].iloc[0]
            self.assertEqual(int(dup_kept), 4)

            manager = ArtifactManager(paths=paths)
            self.assertFalse(manager.is_validated_dataset_stale())

    def test_list_sources_and_secondary_source_staleness(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            pd.DataFrame(
                [{"content": "Data utama", "score": 5, "date": "2025-01-01 00:00:00"}]
            ).to_csv(paths.raw_dataset_file, index=False)
            crawled_file = paths.raw_dir / "crawled_reviews_20261205_000001.csv"
            pd.DataFrame(
                [{"content": "Data baru", "score": 4, "date": "2026-01-01 00:00:00"}]
            ).to_csv(crawled_file, index=False)

            sources = list_raw_dataset_sources(paths.raw_dir, paths.raw_dataset_file)
            self.assertEqual(sources[0], paths.raw_dataset_file)
            self.assertIn(crawled_file, sources)

            primary_sha = compute_file_sha256(paths.raw_dataset_file)
            result = run_dataset_selection(source_path=crawled_file, paths=paths)
            self.assertEqual(result.audit_report["source_file_name"], crawled_file.name)
            self.assertEqual(primary_sha, compute_file_sha256(paths.raw_dataset_file))

            manager = ArtifactManager(paths=paths)
            self.assertFalse(manager.is_validated_dataset_stale())

            # Modifying the selected crawled file marks validated dataset stale
            crawled_file.write_text("content,score,date\nChanged,3,2026-01-02\n", encoding="utf-8")
            self.assertTrue(manager.is_validated_dataset_stale())


class TestOptionalCrawlerMocked(unittest.TestCase):
    """Test optional Google Play crawler with mocked network calls."""

    def test_crawler_pagination_and_separate_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            paths.raw_dataset_file.write_text("content,score,date\noriginal,5,2025-01-01\n", encoding="utf-8")
            original_sha = compute_file_sha256(paths.raw_dataset_file)

            calls = {"count": 0}

            def fake_scraper(pkg, lang, country, sort, count, continuation_token=None):
                calls["count"] += 1
                if continuation_token is None:
                    return (
                        [
                            {"content": "Bagus", "score": 5, "at": "2025-05-01 10:00:00"},
                            {"content": "Bagus", "score": 4, "at": "2025-05-02 10:00:00"},
                        ],
                        "token_2",
                    )
                return ([{"content": "Lama", "score": 2, "at": "2022-05-01 10:00:00"}], None)

            res = crawl_play_store_reviews(
                limit=3,
                scraper_fn=fake_scraper,
                paths=paths,
            )
            self.assertEqual(calls["count"], 2)
            self.assertEqual(res.total_fetched, 3)
            self.assertEqual(res.in_period_count, 2)
            self.assertEqual(res.duplicate_count, 1)
            self.assertTrue(res.output_path.is_file())
            self.assertNotEqual(res.output_path, paths.raw_dataset_file)
            self.assertEqual(original_sha, compute_file_sha256(paths.raw_dataset_file))

    def test_crawler_raises_crawl_error_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))

            def failing_scraper(*args, **kwargs):
                raise RuntimeError("Network timeout")

            with self.assertRaises(CrawlError):
                crawl_play_store_reviews(limit=10, scraper_fn=failing_scraper, paths=paths)


if __name__ == "__main__":
    unittest.main()
