"""Automated tests for Phase 4 eligibility, split, TF-IDF, SMOTE, training, and evaluation."""

from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from src.artifacts.manager import ArtifactManager
from src.config.settings import ProposedModelConfig
from src.data.loader import compute_file_sha256
from src.evaluation.metrics import build_experimental_comparison, evaluate_scenario
from src.features.eligibility import prepare_modeling_dataset
from src.features.resampling import apply_smote_to_training
from src.features.splitting import split_modeling_dataset
from src.features.tfidf import extract_tfidf_features
from src.models.trainer import PIPELINE_STAGE_NAMES, ProgressEvent, run_all_experiments
from tests.test_data import _make_temp_paths


def _build_synthetic_final_dataset(n_neg: int = 30, n_pos: int = 15, n_net: int = 10) -> pd.DataFrame:
    rows = []
    idx = 0
    for i in range(n_neg):
        rows.append(
            {
                "content": f"Ulasan negatif ke {i} aplikasi error lambat",
                "score": 5,  # intentionally inverted star rating to verify metadata exclusion
                "date": "2025-01-01",
                "normalized_text": f"ulasan negatif {i} aplikasi error lambat",
                "final_text": f"error lambat gagal susah kecewa neg{i}",
                "sentiment_score": -5.0,
                "sentiment_label": "Negatif",
                "lexicon_match_status": "matched",
                "empty_text_flag": False,
            }
        )
        idx += 1
    for i in range(n_pos):
        rows.append(
            {
                "content": f"Ulasan positif ke {i} aplikasi bagus mantap",
                "score": 1,  # intentionally inverted star rating
                "date": "2025-01-02",
                "normalized_text": f"ulasan positif {i} aplikasi bagus mantap",
                "final_text": f"bagus mantap cepat mudah bantu pos{i}",
                "sentiment_score": 5.0,
                "sentiment_label": "Positif",
                "lexicon_match_status": "matched",
                "empty_text_flag": False,
            }
        )
        idx += 1
    for i in range(n_net):
        rows.append(
            {
                "content": f"Ulasan netral ke {i} jadwal stasiun",
                "score": 3,
                "date": "2025-01-03",
                "normalized_text": f"ulasan netral {i} jadwal stasiun",
                "final_text": f"jadwal stasiun kereta rute net{i}",
                "sentiment_score": 0.0,
                "sentiment_label": "Netral",
                "lexicon_match_status": "no_lexicon_match",
                "empty_text_flag": False,
            }
        )
        idx += 1
    # Add 2 empty final_text rows
    rows.append(
        {
            "content": "Baik",
            "score": 5,
            "date": "2025-01-04",
            "normalized_text": "baik",
            "final_text": "",
            "sentiment_score": 2.0,
            "sentiment_label": "Positif",
            "lexicon_match_status": "matched",
            "empty_text_flag": True,
        }
    )
    rows.append(
        {
            "content": "???",
            "score": 1,
            "date": "2025-01-05",
            "normalized_text": "",
            "final_text": None,
            "sentiment_score": 0.0,
            "sentiment_label": "Netral",
            "lexicon_match_status": "empty_text",
            "empty_text_flag": True,
        }
    )
    return pd.DataFrame(rows)


class TestEligibilityAndSplitting(unittest.TestCase):
    """Test modeling dataset eligibility and reproducible stratified splitting."""

    def test_eligibility_excludes_empty_and_preserves_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            df_in = _build_synthetic_final_dataset()
            df_in.to_csv(paths.final_preprocessed_file, index=False)
            src_sha_before = compute_file_sha256(paths.final_preprocessed_file)

            res = prepare_modeling_dataset(paths=paths)
            src_sha_after = compute_file_sha256(paths.final_preprocessed_file)

            self.assertEqual(src_sha_before, src_sha_after)
            self.assertEqual(res.audit_report["total_input_rows"], 57)
            self.assertEqual(res.audit_report["excluded_empty_final_text_count"], 2)
            self.assertEqual(res.audit_report["eligible_modeling_rows"], 55)
            self.assertTrue(res.audit_report["reconciliation_valid"])
            self.assertEqual(res.audit_report["non_empty_no_lexicon_match_retained"], 10)
            self.assertEqual(
                sum(res.audit_report["sentiment_distribution_after_exclusion"].values()),
                55,
            )

    def test_stratified_split_reproducibility_and_disjoint_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            _build_synthetic_final_dataset().to_csv(paths.final_preprocessed_file, index=False)
            prepare_modeling_dataset(paths=paths)

            s1 = split_modeling_dataset(paths=paths)
            s2 = split_modeling_dataset(paths=paths)

            self.assertEqual(s1.manifest["train_review_ids"], s2.manifest["train_review_ids"])
            self.assertEqual(s1.manifest["test_review_ids"], s2.manifest["test_review_ids"])
            self.assertEqual(s1.manifest["overlapping_review_ids"], 0)
            self.assertEqual(s1.manifest["overlapping_original_content"], 0)
            self.assertEqual(len(s1.train_df), 44)
            self.assertEqual(len(s1.test_df), 11)


class TestTfidfAndSmote(unittest.TestCase):
    """Test training-only TF-IDF and training-only SMOTE."""

    def test_tfidf_fits_only_on_train_and_ignores_unseen_test_words(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            train_df = pd.DataFrame(
                [
                    {"final_text": "bagus lancar", "score": 1, "sentiment_score": -99, "sentiment_label": "Positif"},
                    {"final_text": "error lambat", "score": 5, "sentiment_score": 99, "sentiment_label": "Negatif"},
                ]
            )
            test_df = pd.DataFrame(
                [
                    {"final_text": "bagus katabarutestonly", "score": 1, "sentiment_score": 0, "sentiment_label": "Positif"}
                ]
            )
            res = extract_tfidf_features(train_df, test_df, paths=paths)

            self.assertNotIn("katabarutestonly", res.vectorizer.vocabulary_)
            self.assertNotIn("score", res.vectorizer.vocabulary_)
            self.assertEqual(res.X_train.shape[1], res.X_test.shape[1])
            self.assertGreaterEqual(float(res.X_train.min()), 0.0)
            self.assertGreaterEqual(float(res.X_test.min()), 0.0)

    def test_smote_resamples_only_train_and_validates_k_neighbors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            _build_synthetic_final_dataset().to_csv(paths.final_preprocessed_file, index=False)
            prepare_modeling_dataset(paths=paths)
            split_res = split_modeling_dataset(paths=paths)
            tfidf_res = extract_tfidf_features(split_res.train_df, split_res.test_df, paths=paths)

            y_train = split_res.train_df["sentiment_label"]
            smote_res = apply_smote_to_training(tfidf_res.X_train, y_train, paths=paths)
            self.assertTrue(smote_res.report["test_data_untouched"])
            dist_after = smote_res.report["distribution_after"]
            self.assertEqual(len(set(dist_after.values())), 1)
            self.assertGreater(smote_res.report["total_synthetic_samples"], 0)

            # Infeasible k_neighbors raises ValueError
            bad_cfg = ProposedModelConfig(smote_k_neighbors=20)
            with self.assertRaises(ValueError):
                apply_smote_to_training(tfidf_res.X_train, y_train, model_config=bad_cfg, paths=paths)


class TestTrainingEvaluationAndArtifacts(unittest.TestCase):
    """Test 4-scenario orchestrator, evaluation metrics, progress events, and stale detection."""

    def test_full_experiment_pipeline_progress_reproducibility_and_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            _build_synthetic_final_dataset().to_csv(paths.final_preprocessed_file, index=False)

            events: list[ProgressEvent] = []
            run_res = run_all_experiments(paths=paths, progress_callback=events.append)

            self.assertEqual(run_res.summary["status"], "completed")
            self.assertEqual(len(run_res.scenario_results), 4)
            self.assertTrue(any(e.stage_name == PIPELINE_STAGE_NAMES[0] and e.status == "Selesai" for e in events))
            self.assertTrue(any(e.stage_name == PIPELINE_STAGE_NAMES[-1] and e.status == "Selesai" for e in events))

            # Verify paired hyperparameters are identical
            nb_base = joblib.load(paths.models_dir / "nb_no_smote.joblib")
            nb_smote = joblib.load(paths.models_dir / "nb_smote.joblib")
            self.assertEqual(nb_base.alpha, nb_smote.alpha)

            svm_base = joblib.load(paths.models_dir / "svm_no_smote.joblib")
            svm_smote = joblib.load(paths.models_dir / "svm_smote.joblib")
            self.assertEqual(svm_base.kernel, svm_smote.kernel)
            self.assertEqual(svm_base.C, svm_smote.C)

            # Verify prediction reproducibility on saved model
            test_df = pd.read_csv(paths.test_dataset_file)
            vec = joblib.load(paths.tfidf_vectorizer_file)
            X_test = vec.transform(test_df["final_text"].astype(str))
            pred_saved = pd.read_csv(paths.metrics_dir / "predictions_svm_no_smote.csv")
            self.assertEqual(svm_base.predict(X_test).tolist(), pred_saved["predicted_label"].tolist())

            manager = ArtifactManager(paths=paths)
            self.assertTrue(manager.has_complete_experiment_artifacts())
            self.assertFalse(manager.is_experiment_stale())

            # Modify upstream input -> stale detected
            df_mod = _build_synthetic_final_dataset(n_neg=31)
            df_mod.to_csv(paths.final_preprocessed_file, index=False)
            self.assertTrue(manager.is_experiment_stale())

    def test_failed_experiment_writes_failed_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            events: list[ProgressEvent] = []
            with self.assertRaises(FileNotFoundError):
                run_all_experiments(paths=paths, progress_callback=events.append)
            self.assertTrue(any(e.status == "Gagal" for e in events))
            runs = ArtifactManager(paths=paths).list_experiment_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "failed")

    def test_evaluation_reconciliation_and_tie_handling(self) -> None:
        y_true = ["Negatif", "Negatif", "Netral", "Positif", "Positif"]
        y_pred = ["Negatif", "Netral", "Netral", "Positif", "Negatif"]
        res = evaluate_scenario(
            scenario_id="nb_no_smote",
            scenario_name="NB",
            algorithm="Naive Bayes",
            smote_applied=False,
            y_true=y_true,
            y_pred=y_pred,
            train_time_seconds=0.01,
            predict_time_seconds=0.002,
        )
        self.assertTrue(all(res["reconciliation"].values()))
        # Tie detection when all 4 scenarios produce identical results
        scenarios = [
            {**res, "scenario_id": sid, "scenario_name": sid, "smote_applied": ("smote" in sid and "no" not in sid)}
            for sid in ("nb_no_smote", "nb_smote", "svm_no_smote", "svm_smote")
        ]
        comp = build_experimental_comparison(scenarios)
        self.assertTrue(comp["is_tie"])
        self.assertEqual(len(comp["best_scenario_ids"]), 4)


if __name__ == "__main__":
    unittest.main()
