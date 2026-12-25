"""Automated tests for Phase 3 InSet Lexicon loading and sentiment labeling."""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.artifacts.manager import ArtifactManager
from src.labeling.lexicon import LexiconLoadError, load_inset_lexicon
from src.labeling.sentiment import run_sentiment_labeling, score_tokens
from tests.test_data import _make_temp_paths


def _write_controlled_lexicons(paths) -> None:
    pd.DataFrame(
        [
            {"word": "bagus", "weight": 3},
            {"word": "berhasil", "weight": 3},
            {"word": "lancar", "weight": 4},
            {"word": "maaf", "weight": 2},
            {"word": "bagus", "weight": 3},  # intra-file duplicate
        ]
    ).to_csv(paths.positive_lexicon_file, index=False)

    pd.DataFrame(
        [
            {"word": "buruk", "weight": -5},
            {"word": "masalah", "weight": -4},
            {"word": "jangan", "weight": -3},
            {"word": "tidak", "weight": -5},
            {"word": "bukan", "weight": -3},
            {"word": "maaf", "weight": -2},  # cross-file conflict with positive (2 + -2 = 0)
        ]
    ).to_csv(paths.negative_lexicon_file, index=False)


class TestLexiconLoading(unittest.TestCase):
    """Test InSet Lexicon validation, duplicates, conflicts, and manifest provenance."""

    def test_valid_lexicon_duplicates_conflicts_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            _write_controlled_lexicons(paths)

            lex1 = load_inset_lexicon(paths=paths)
            lex2 = load_inset_lexicon(paths=paths)

            self.assertEqual(lex1.weights, lex2.weights)
            self.assertEqual(lex1.manifest["files"]["positive"]["intra_file_duplicates"], 1)
            self.assertEqual(lex1.manifest["cross_file_conflicts"]["overlapping_entries_count"], 1)
            self.assertEqual(lex1.weights["maaf"], 0.0)
            self.assertEqual(lex1.weights["bagus"], 3.0)
            self.assertIn("source_url", lex1.manifest)
            self.assertTrue(paths.lexicon_manifest_file.is_file())

    def test_missing_lexicon_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            with self.assertRaises(LexiconLoadError):
                load_inset_lexicon(paths=paths)

    def test_invalid_weights_raise_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            pd.DataFrame([{"word": "bagus", "weight": "not_a_number"}]).to_csv(
                paths.positive_lexicon_file, index=False
            )
            pd.DataFrame([{"word": "buruk", "weight": -5}]).to_csv(
                paths.negative_lexicon_file, index=False
            )
            with self.assertRaises(LexiconLoadError):
                load_inset_lexicon(paths=paths)


class TestSentimentScoringAndNegation(unittest.TestCase):
    """Test polarity scoring, negation rules, zero polarity, and reconciliation."""

    def setUp(self) -> None:
        self.lexicon = {
            "bagus": 3.0,
            "berhasil": 3.0,
            "lancar": 4.0,
            "buruk": -5.0,
            "masalah": -4.0,
            "tidak": -5.0,
            "bukan": -3.0,
            "jangan": -3.0,
            "netral_sum": 0.0,
        }
        self.neg_words = frozenset({"tidak", "bukan", "belum", "jangan"})
        self.clause_bounds = frozenset({"tapi", "tetapi", "namun"})

    def test_positive_negative_zero_and_no_match_classification(self) -> None:
        pos = score_tokens(["bagus"], self.lexicon, self.neg_words, self.clause_bounds)
        self.assertEqual(pos.sentiment_score, 3.0)
        self.assertEqual(pos.sentiment_label, "Positif")

        neg = score_tokens(["buruk"], self.lexicon, self.neg_words, self.clause_bounds)
        self.assertEqual(neg.sentiment_score, -5.0)
        self.assertEqual(neg.sentiment_label, "Negatif")

        balanced_zero = score_tokens(
            ["berhasil", "netral_sum", "jangan", "digunakan"],
            {"berhasil": 4.0, "jangan": -3.0, "masalah": -4.0, "netral_sum": 0.0},
            self.neg_words,
            self.clause_bounds,
        )
        # Check matched terms summing to zero: bagus (+3) + bukan_adj? Use explicit +4 and -4
        zero_matched = score_tokens(
            ["lancar", "masalah"], self.lexicon, self.neg_words, self.clause_bounds
        )
        self.assertEqual(zero_matched.sentiment_score, 0.0)
        self.assertEqual(zero_matched.sentiment_label, "Netral")
        self.assertEqual(zero_matched.lexicon_match_status, "matched")
        self.assertEqual(balanced_zero.matched_term_count, 3)

        no_match = score_tokens(
            ["kereta", "stasiun", "bekasi"], self.lexicon, self.neg_words, self.clause_bounds
        )
        self.assertEqual(no_match.sentiment_score, 0.0)
        self.assertEqual(no_match.sentiment_label, "Netral")
        self.assertEqual(no_match.lexicon_match_status, "no_lexicon_match")
        self.assertFalse(no_match.empty_text_flag)

    def test_negation_adjustment_and_repeated_negation(self) -> None:
        # tidak bagus -> -3.0 (Negatif)
        r1 = score_tokens(["tidak", "bagus"], self.lexicon, self.neg_words, self.clause_bounds)
        self.assertEqual(r1.sentiment_score, -3.0)
        self.assertEqual(r1.sentiment_label, "Negatif")
        self.assertEqual(r1.negation_adjustment_count, 1)

        # tidak buruk -> +5.0 (Positif)
        r2 = score_tokens(["tidak", "buruk"], self.lexicon, self.neg_words, self.clause_bounds)
        self.assertEqual(r2.sentiment_score, 5.0)
        self.assertEqual(r2.sentiment_label, "Positif")

        # belum berhasil -> -3.0 (Negatif)
        r3 = score_tokens(["belum", "berhasil"], self.lexicon, self.neg_words, self.clause_bounds)
        self.assertEqual(r3.sentiment_score, -3.0)
        self.assertEqual(r3.sentiment_label, "Negatif")

        # bukan masalah -> +4.0 (Positif)
        r4 = score_tokens(["bukan", "masalah"], self.lexicon, self.neg_words, self.clause_bounds)
        self.assertEqual(r4.sentiment_score, 4.0)
        self.assertEqual(r4.sentiment_label, "Positif")

        # jangan digunakan (digunakan OOV -> jangan falls back to standalone weight -3.0)
        r5 = score_tokens(["jangan", "digunakan"], self.lexicon, self.neg_words, self.clause_bounds)
        self.assertEqual(r5.sentiment_score, -3.0)
        self.assertEqual(r5.sentiment_label, "Negatif")

        # repeated negation: tidak tidak bagus -> +3.0 (even count cancels flip)
        r6 = score_tokens(
            ["tidak", "tidak", "bagus"], self.lexicon, self.neg_words, self.clause_bounds
        )
        self.assertEqual(r6.sentiment_score, 3.0)
        self.assertEqual(r6.sentiment_label, "Positif")

        # score reconciliation for every result
        for res in (r1, r2, r3, r4, r5, r6):
            self.assertAlmostEqual(
                sum(float(item["final_contribution"]) for item in res.matched_terms),
                res.sentiment_score,
            )

    def test_empty_input_handling(self) -> None:
        empty_res = score_tokens([], self.lexicon, self.neg_words, self.clause_bounds)
        self.assertEqual(empty_res.sentiment_score, 0.0)
        self.assertEqual(empty_res.sentiment_label, "Netral")
        self.assertTrue(empty_res.empty_text_flag)
        self.assertEqual(empty_res.lexicon_match_status, "empty_text")


class TestSentimentLabelingPipeline(unittest.TestCase):
    """Test artifact persistence, rating independence, determinism, and stale detection."""

    def test_labeling_pipeline_rating_independence_and_stale_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            _write_controlled_lexicons(paths)

            df_a = pd.DataFrame(
                [
                    {"content": "Bagus!", "score": 1, "date": "2025-01-01", "cleaned_text": "Bagus", "casefolded_text": "bagus", "tokens": '["bagus"]', "normalized_text": "bagus"},
                    {"content": "Tidak bagus", "score": 5, "date": "2025-01-02", "cleaned_text": "Tidak bagus", "casefolded_text": "tidak bagus", "tokens": '["tidak", "bagus"]', "normalized_text": "tidak bagus"},
                    {"content": "Kereta datang", "score": 1, "date": "2025-01-03", "cleaned_text": "Kereta datang", "casefolded_text": "kereta datang", "tokens": '["kereta", "datang"]', "normalized_text": "kereta datang"},
                    {"content": "???", "score": 5, "date": "2025-01-04", "cleaned_text": "", "casefolded_text": "", "tokens": "[]", "normalized_text": ""},
                ]
            )
            df_a.to_csv(paths.initial_preprocessed_file, index=False)

            res1 = run_sentiment_labeling(paths=paths)
            # Flip star ratings completely and verify identical sentiment labels & scores
            df_b = df_a.copy()
            df_b["score"] = [5, 1, 5, 1]
            df_b.to_csv(paths.initial_preprocessed_file, index=False)
            res2 = run_sentiment_labeling(paths=paths)

            self.assertEqual(res1.df["sentiment_label"].tolist(), ["Positif", "Negatif", "Netral", "Netral"])
            self.assertEqual(res1.df["sentiment_label"].tolist(), res2.df["sentiment_label"].tolist())
            self.assertEqual(res1.df["sentiment_score"].tolist(), res2.df["sentiment_score"].tolist())
            self.assertEqual(res1.df["content"].tolist(), df_a["content"].tolist())

            dist = res2.report["sentiment_distribution"]
            self.assertEqual(sum(dist.values()), res2.report["output_row_count"])
            self.assertTrue(paths.labeled_dataset_file.is_file())
            self.assertTrue(paths.labeling_report_file.is_file())

            manager = ArtifactManager(paths=paths)
            self.assertFalse(manager.is_labeling_stale())

            # Modifying lexicon file must mark labeling artifact as stale
            with paths.positive_lexicon_file.open("a", encoding="utf-8") as handle:
                handle.write("hebat,4\n")
            self.assertTrue(manager.is_labeling_stale())


if __name__ == "__main__":
    unittest.main()
