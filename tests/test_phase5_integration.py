"""Automated Phase 5 tests for visualization, dashboard reconciliation, and E2E workflow."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.artifacts.manager import ArtifactManager
from src.data.loader import compute_file_sha256
from src.data.selection import run_dataset_selection
from src.labeling.sentiment import run_sentiment_labeling
from src.models.trainer import run_all_experiments
from src.preprocessing.advanced import run_advanced_preprocessing
from src.preprocessing.initial import run_initial_preprocessing
from src.ui.navigation import PAGE_SPECS
from src.visualization.charts import (
    build_scenario_metrics_df,
    build_sentiment_distribution_df,
    build_smote_distribution_df,
    build_smote_impact_df,
    export_chart_png_bytes,
)
from tests.test_data import _make_temp_paths


class TestPhase5VisualizationAndReconciliation(unittest.TestCase):
    """Verify dynamic chart builders, PNG exports, and saved artifact reconciliation."""

    def test_saved_research_artifacts_reconcile_and_charts_build_dynamically(self) -> None:
        manager = ArtifactManager()
        self.assertTrue(manager.has_complete_experiment_artifacts())
        self.assertFalse(manager.is_experiment_stale())

        lbl_rep = manager.get_labeling_report()
        mod_audit = manager.get_modeling_data_audit()
        smote_rep = manager.get_smote_report()
        comp = manager.get_evaluation_comparison()
        self.assertIsNotNone(lbl_rep)
        self.assertIsNotNone(mod_audit)
        self.assertIsNotNone(smote_rep)
        self.assertIsNotNone(comp)

        # Verify distinct denominators (1809 labeled vs 1804 modeling)
        sent_lbl_df = build_sentiment_distribution_df(lbl_rep["sentiment_distribution"])
        self.assertEqual(int(sent_lbl_df["Jumlah"].sum()), 1809)
        sent_mod_df = build_sentiment_distribution_df(mod_audit["sentiment_distribution_after_exclusion"])
        self.assertEqual(int(sent_mod_df["Jumlah"].sum()), 1804)

        # Verify SMOTE distribution chart data (train only)
        smote_df = build_smote_distribution_df(smote_rep)
        self.assertEqual(
            int(smote_df[smote_df["Tahap"].str.startswith("Sebelum")]["Jumlah"].sum()),
            1443,
        )
        self.assertEqual(
            int(smote_df[smote_df["Tahap"].str.startswith("Sesudah")]["Jumlah"].sum()),
            3237,
        )

        # Verify best model selection uses Macro F1 (nb_smote) vs highest Accuracy (svm_no_smote)
        metrics_df = build_scenario_metrics_df(comp)
        self.assertEqual(len(metrics_df), 4)
        best_f1_id = metrics_df.sort_values("Macro F1-Score", ascending=False).iloc[0]["scenario_id"]
        best_acc_id = metrics_df.sort_values("Accuracy", ascending=False).iloc[0]["scenario_id"]
        self.assertEqual(best_f1_id, "nb_smote")
        self.assertEqual(best_acc_id, "svm_no_smote")
        self.assertEqual(comp["best_scenario_ids"], ["nb_smote"])

        # Verify SMOTE impact calculations and PNG exports
        impact_df = build_smote_impact_df(comp)
        nb_f1_delta = float(
            impact_df[
                (impact_df["Algoritma"].str.startswith("Naive"))
                & (impact_df["Metrik"] == "Macro F1-Score")
            ]["Delta (pp)"].iloc[0]
        )
        self.assertAlmostEqual(nb_f1_delta, 12.65, places=2)

        cm_data = manager.get_scenario_confusion_matrix("nb_smote")
        for kind, payload in (
            ("sentiment", {"distribution": lbl_rep["sentiment_distribution"], "title": "Test"}),
            ("smote", smote_rep),
            ("comparison", comp),
            ("smote_impact", comp),
            ("confusion_matrix", cm_data),
        ):
            png_bytes = export_chart_png_bytes(kind, payload)
            self.assertTrue(png_bytes.startswith(b"\x89PNG"))


class TestEndToEndPipelineIsolated(unittest.TestCase):
    """Execute full Mode B end-to-end pipeline in an isolated temporary workspace."""

    def test_end_to_end_pipeline_preserves_primary_artifacts(self) -> None:
        primary_raw_sha = compute_file_sha256(Path("data/raw/raw_dataset.csv"))
        primary_summary_before = ArtifactManager().get_experiment_summary()

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))

            # Build synthetic raw dataset inside isolated temp workspace
            rows = []
            for i in range(30):
                rows.append({"content": f"Aplikasi sering error lambat sekali {i}", "score": 1, "date": f"2025-01-{(i % 28)+1:02d} 10:00:00"})
            for i in range(15):
                rows.append({"content": f"Sangat membantu lancar dan mudah {i}", "score": 5, "date": f"2025-02-{(i % 28)+1:02d} 10:00:00"})
            for i in range(10):
                rows.append({"content": f"Jadwal kereta stasiun bekasi hari ini {i}", "score": 3, "date": f"2025-03-{(i % 28)+1:02d} 10:00:00"})
            pd.DataFrame(rows).to_csv(paths.raw_dataset_file, index=False)

            pd.DataFrame([{"slang": "gk", "standard": "tidak"}]).to_csv(paths.slang_dict_file, index=False)
            pd.DataFrame(
                [{"word": "membantu", "weight": 4}, {"word": "lancar", "weight": 4}, {"word": "mudah", "weight": 3}]
            ).to_csv(paths.positive_lexicon_file, index=False)
            pd.DataFrame(
                [{"word": "error", "weight": -5}, {"word": "lambat", "weight": -4}]
            ).to_csv(paths.negative_lexicon_file, index=False)

            run_dataset_selection(paths=paths)
            run_initial_preprocessing(paths=paths)
            run_sentiment_labeling(paths=paths)
            run_advanced_preprocessing(
                paths=paths,
                nltk_stopwords_override=["dan", "yang", "hari", "ini"],
                stem_fn_override=lambda tok: tok,
            )
            run_res = run_all_experiments(paths=paths)

            mgr = ArtifactManager(paths=paths)
            self.assertTrue(mgr.has_complete_experiment_artifacts())
            self.assertFalse(mgr.is_experiment_stale())
            self.assertEqual(mgr.get_summary_counts()["available_stages"], 7)
            self.assertEqual(run_res.summary["status"], "completed")

            # Verify upstream change triggers downstream stale warning
            pd.DataFrame(rows + [{"content": "Tambahan baru", "score": 5, "date": "2025-04-01 10:00:00"}]).to_csv(
                paths.raw_dataset_file, index=False
            )
            self.assertTrue(mgr.is_validated_dataset_stale())

        # Confirm primary workspace artifacts remain completely untouched
        self.assertEqual(primary_raw_sha, compute_file_sha256(Path("data/raw/raw_dataset.csv")))
        primary_summary_after = ArtifactManager().get_experiment_summary()
        self.assertEqual(primary_summary_before["run_id"], primary_summary_after["run_id"])

    def test_all_eight_pages_render_saved_results_cleanly(self) -> None:
        for spec in PAGE_SPECS:
            with self.subTest(page=spec.title):
                at = AppTest.from_string(f"from {spec.renderer.__module__} import render\nrender()\n", default_timeout=20)
                at.run()
                self.assertFalse(at.exception, f"Page {spec.title} raised: {at.exception}")


if __name__ == "__main__":
    unittest.main()
