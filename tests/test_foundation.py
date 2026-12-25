"""Smoke tests for Phase 1 foundation, configuration, and Streamlit navigation."""

import importlib
from pathlib import Path
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

from src.artifacts.manager import ArtifactManager
from src.config.settings import AppPaths, get_research_config
from src.ui.navigation import PAGE_SPECS


class TestFoundationImportsAndConfig(unittest.TestCase):
    """Verify modular imports and research configuration integrity."""

    def test_all_packages_importable(self) -> None:
        modules = [
            "src",
            "src.config",
            "src.config.settings",
            "src.config.logging_config",
            "src.artifacts",
            "src.artifacts.manager",
            "src.data",
            "src.preprocessing",
            "src.labeling",
            "src.features",
            "src.models",
            "src.evaluation",
            "src.visualization",
            "src.ui",
            "src.ui.theme",
            "src.ui.components",
            "src.ui.navigation",
        ]
        for mod in modules:
            with self.subTest(module=mod):
                imported = importlib.import_module(mod)
                self.assertIsNotNone(imported)

    def test_research_config_matches_methodology(self) -> None:
        config = get_research_config()
        self.assertEqual(config.data.play_store_package, "com.kci.access")
        self.assertEqual(config.data.period_start_year, 2023)
        self.assertEqual(config.data.period_end_year, 2026)
        self.assertEqual(config.data.text_column, "content")
        self.assertEqual(config.data.score_column, "score")
        self.assertEqual(config.data.date_column, "date")
        self.assertAlmostEqual(config.data.train_size, 0.80)
        self.assertAlmostEqual(config.data.test_size, 0.20)
        self.assertTrue(config.data.stratify)
        self.assertEqual(len(config.scenarios), 4)
        self.assertEqual(config.proposed.primary_metric, "macro_f1")

    def test_artifact_manager_reports_empty_state_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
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
                validated_dataset_file=root / "data" / "interim" / "validated_reviews.csv",
                initial_preprocessed_file=root / "data" / "interim" / "initial_preprocessed.csv",
                labeled_dataset_file=root / "data" / "interim" / "labeled_reviews.csv",
                final_preprocessed_file=root / "data" / "processed" / "final_preprocessed.csv",
                evaluation_results_file=root / "artifacts" / "metrics" / "evaluation_comparison.json",
            )
            manager = ArtifactManager(paths=paths)
            summary = manager.get_summary_counts()
            self.assertEqual(summary["available_stages"], 0)
            self.assertEqual(summary["pending_stages"], summary["total_stages"])


class TestStreamlitNavigationAndPages(unittest.TestCase):
    """Verify the 8-page registry and headless Streamlit rendering."""

    def test_navigation_registry_has_eight_unique_pages(self) -> None:
        self.assertEqual(len(PAGE_SPECS), 8)
        titles = [p.title for p in PAGE_SPECS]
        urls = [p.url_path for p in PAGE_SPECS]
        defaults = [p for p in PAGE_SPECS if p.default]
        self.assertEqual(len(set(titles)), 8)
        self.assertEqual(len(set(urls)), 8)
        self.assertEqual(len(defaults), 1)

    def test_app_entry_point_runs_without_exception(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()
        self.assertFalse(at.exception, f"App raised exception: {at.exception}")

    def test_all_eight_pages_render_without_exception(self) -> None:
        for spec in PAGE_SPECS:
            with self.subTest(page=spec.title):
                script = (
                    f"from {spec.renderer.__module__} import render\n"
                    "render()\n"
                )
                at = AppTest.from_string(script, default_timeout=15)
                at.run()
                self.assertFalse(
                    at.exception,
                    f"Page '{spec.title}' raised exception: {at.exception}",
                )


if __name__ == "__main__":
    unittest.main()
