"""Automated tests for Phase 2 initial text preprocessing."""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.artifacts.manager import ArtifactManager
from src.preprocessing.advanced import (
    create_sastrawi_stemmer,
    load_stopword_resources,
    remove_stopwords,
    run_advanced_preprocessing,
    stem_tokens,
)
from src.preprocessing.initial import (
    case_fold,
    clean_text,
    normalize_tokens,
    run_initial_preprocessing,
    serialize_tokens,
    tokenize_text,
)
from tests.test_data import _make_temp_paths


class TestInitialPreprocessingFunctions(unittest.TestCase):
    """Test modular initial preprocessing functions and constraints."""

    def test_clean_text_removes_urls_mentions_digits_punctuation(self) -> None:
        raw = "Aplikasinya @admin gak bisa dibuka!!! Cek https://example.com #error 123"
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "Aplikasinya gak bisa dibuka Cek error")

    def test_case_fold_and_tokenize_preserve_negation(self) -> None:
        cleaned = "Tidak bisa masuk bukan salah pengguna belum berhasil jangan dihapus"
        folded = case_fold(cleaned)
        tokens = tokenize_text(folded)
        self.assertEqual(
            tokens,
            ["tidak", "bisa", "masuk", "bukan", "salah", "pengguna", "belum", "berhasil", "jangan", "dihapus"],
        )
        self.assertEqual(
            serialize_tokens(tokens),
            json.dumps(tokens, ensure_ascii=False),
        )

    def test_normalization_preserves_meaningful_phrases_when_dict_present(self) -> None:
        slang_map = {"gak": "tidak", "yg": "yang", "gabisa": "tidak bisa"}
        tokens = ["aplikasinya", "gak", "bisa", "digunakan", "yg", "gabisa"]
        norm_text, replaced = normalize_tokens(tokens, slang_map)
        self.assertEqual(norm_text, "aplikasinya tidak bisa digunakan yang tidak bisa")
        self.assertEqual(replaced, 3)


class TestInitialPreprocessingPipeline(unittest.TestCase):
    """Test end-to-end Phase 2 initial preprocessing artifact generation."""

    def test_missing_slang_dictionary_is_reported_without_fabrication(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            pd.DataFrame(
                [
                    {"content": "Aplikasinya gak bisa digunakan!!!", "score": 1, "date": "2025-01-01 10:00:00"},
                    {"content": "12345 !!!", "score": 3, "date": "2025-01-02 10:00:00"},
                ]
            ).to_csv(paths.validated_dataset_file, index=False)

            res = run_initial_preprocessing(paths=paths)
            self.assertFalse(res.report["normalization_dictionary"]["available"])
            self.assertFalse(res.report["normalization_dictionary"]["applied"])
            self.assertEqual(res.report["normalized_terms_count"], 0)
            self.assertEqual(res.report["output_row_count"], 2)
            # Empty text after cleaning (from "12345 !!!") is preserved and reported
            self.assertEqual(res.report["empty_before_count"], 0)
            self.assertEqual(res.report["empty_after_count"], 1)
            # Original content preserved
            self.assertEqual(res.df["content"].iloc[0], "Aplikasinya gak bisa digunakan!!!")
            self.assertEqual(res.df["normalized_text"].iloc[0], "aplikasinya gak bisa digunakan")

    def test_deterministic_processing_and_stale_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            pd.DataFrame(
                [{"content": "Gak bisa topup!!", "score": 1, "date": "2025-05-01 10:00:00"}]
            ).to_csv(paths.validated_dataset_file, index=False)
            paths.slang_dict_file.write_text("slang,standard\ngak,tidak\ntopup,top up\n", encoding="utf-8")

            res1 = run_initial_preprocessing(paths=paths)
            res2 = run_initial_preprocessing(paths=paths)
            self.assertEqual(res1.df["normalized_text"].tolist(), res2.df["normalized_text"].tolist())
            self.assertEqual(res1.df["normalized_text"].iloc[0], "tidak bisa top up")
            self.assertTrue(res1.report["normalization_dictionary"]["applied"])

            manager = ArtifactManager(paths=paths)
            self.assertFalse(manager.is_initial_preprocessing_stale())

            # Mutate slang dictionary -> artifact must be detected as stale
            paths.slang_dict_file.write_text("slang,standard\ngak,tidak\n", encoding="utf-8")
            self.assertTrue(manager.is_initial_preprocessing_stale())


if __name__ == "__main__":
    unittest.main()


class TestAdvancedPreprocessing(unittest.TestCase):
    """Test Phase 3 NLTK/domain stopword removal, negation protection, and Sastrawi stemming."""

    def test_stopword_removal_preserves_protected_negation_and_removes_domain_words(self) -> None:
        sw_status = load_stopword_resources(
            domain_stopwords=["aplikasi", "caccess", "access", "commuter", "kci"],
            protected_negations=["tidak", "bukan", "belum", "jangan"],
            nltk_stopwords_override=["yang", "dan", "tidak", "bisa", "di"],
        )
        tokens = ["aplikasi", "caccess", "tidak", "bisa", "digunakan", "dan", "belum", "stabil"]
        kept, removed = remove_stopwords(
            tokens,
            effective_stopwords=sw_status.effective_stopwords,
            protected_negations=frozenset(sw_status.protected_negation_words),
        )
        self.assertEqual(kept, ["tidak", "digunakan", "belum", "stabil"])
        self.assertEqual(removed, 4)

    def test_sastrawi_stemming_matches_proposal_example_and_preserves_negation(self) -> None:
        stem_fn = create_sastrawi_stemmer()
        cache: dict[str, str] = {}
        tokens = ["tidak", "digunakan", "bukan", "masalah", "jangan", "dibiarkan"]
        stemmed, changed = stem_tokens(
            tokens,
            stem_fn=stem_fn,
            protected_negations=frozenset({"tidak", "bukan", "belum", "jangan"}),
            stem_cache=cache,
        )
        self.assertEqual(stemmed[0], "tidak")
        self.assertEqual(stemmed[1], "guna")
        self.assertEqual(stemmed[2], "bukan")
        self.assertEqual(stemmed[4], "jangan")
        self.assertGreaterEqual(changed, 2)

    def test_advanced_pipeline_preserves_labels_flags_empty_and_detects_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _make_temp_paths(Path(tmpdir))
            df_in = pd.DataFrame(
                [
                    {
                        "content": "Aplikasinya tidak bisa digunakan!",
                        "score": 1,
                        "date": "2025-02-01",
                        "cleaned_text": "Aplikasinya tidak bisa digunakan",
                        "casefolded_text": "aplikasinya tidak bisa digunakan",
                        "tokens": '["aplikasinya", "tidak", "bisa", "digunakan"]',
                        "normalized_text": "aplikasinya tidak bisa digunakan",
                        "sentiment_score": -5.0,
                        "sentiment_label": "Negatif",
                        "matched_term_count": 1,
                        "matched_terms": "[]",
                        "negation_adjustment_count": 0,
                        "lexicon_match_status": "matched",
                        "empty_text_flag": False,
                    },
                    {
                        "content": "Aplikasi kci",
                        "score": 3,
                        "date": "2025-02-02",
                        "cleaned_text": "Aplikasi kci",
                        "casefolded_text": "aplikasi kci",
                        "tokens": '["aplikasi", "kci"]',
                        "normalized_text": "aplikasi kci",
                        "sentiment_score": 0.0,
                        "sentiment_label": "Netral",
                        "matched_term_count": 0,
                        "matched_terms": "[]",
                        "negation_adjustment_count": 0,
                        "lexicon_match_status": "no_lexicon_match",
                        "empty_text_flag": False,
                    },
                ]
            )
            df_in.to_csv(paths.labeled_dataset_file, index=False)

            res1 = run_advanced_preprocessing(
                paths=paths,
                nltk_stopwords_override=["bisa", "yang"],
            )
            res2 = run_advanced_preprocessing(
                paths=paths,
                nltk_stopwords_override=["bisa", "yang"],
            )
            self.assertEqual(res1.df["final_text"].tolist(), res2.df["final_text"].tolist())
            self.assertEqual(res1.df["content"].tolist(), df_in["content"].tolist())
            self.assertEqual(res1.df["sentiment_label"].tolist(), ["Negatif", "Netral"])
            self.assertEqual(res1.df["sentiment_score"].tolist(), [-5.0, 0.0])
            # Second row becomes empty after domain stopwords ('aplikasi', 'kci') and is retained & flagged
            self.assertEqual(res1.report["output_row_count"], 2)
            self.assertEqual(res1.report["empty_text_after_advanced_count"], 1)
            self.assertTrue(bool(res1.df["empty_text_flag"].iloc[1]))
            self.assertEqual(res1.df["final_text"].iloc[0], "aplikasi tidak guna")

            manager = ArtifactManager(paths=paths)
            self.assertFalse(manager.is_advanced_preprocessing_stale())

            # Changing input file triggers stale detection
            df_in.loc[0, "sentiment_score"] = -4.0
            df_in.to_csv(paths.labeled_dataset_file, index=False)
            self.assertTrue(manager.is_advanced_preprocessing_stale())
