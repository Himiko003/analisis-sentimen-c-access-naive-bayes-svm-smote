"""Unit tests for Lexicon-Safe Unified Preprocessing (Tahap 2)."""

import unittest

import pandas as pd

from utils.lexicon import score_review_lexicon
from utils.unified_preprocessing import (
    clean_text_unified,
    unified_preprocess_dataframe,
    unified_preprocess_text,
)


class TestUnifiedPreprocessing(unittest.TestCase):
    def test_01_case_folding_and_noise_cleaning(self) -> None:
        raw = "APLIKASI C-Access!! Cek https://kci.co.id @commuterline #KRL 12345"
        cleaned = clean_text_unified(raw)
        self.assertNotIn("https", cleaned)
        self.assertNotIn("@commuterline", cleaned)
        self.assertNotIn("12345", cleaned)
        self.assertEqual(cleaned, cleaned.lower())

    def test_02_slang_and_repeated_chars_normalization(self) -> None:
        self.assertEqual(unified_preprocess_text("apk bgs bgt"), "bagus banget")
        self.assertEqual(unified_preprocess_text("bagusss sekali"), "bagus sekali")
        self.assertEqual(unified_preprocess_text("apk nya delai bnaget"), "delay banget")
        self.assertEqual(unified_preprocess_text("g bs di buka !"), "tidak bisa di buka")

    def test_03_negation_preserved(self) -> None:
        out = unified_preprocess_text("aplikasinya tidak bagus dan bukan salah saya")
        self.assertIn("tidak", out.split())
        self.assertIn("bukan", out.split())
        self.assertIn("bagus", out.split())

    def test_04_intensifiers_preserved(self) -> None:
        out = unified_preprocess_text("aplikasi ini sangat amat membantu sekali dan terlalu lambat")
        tokens = out.split()
        for word in ["sangat", "amat", "membantu", "sekali", "terlalu", "lambat"]:
            self.assertIn(word, tokens)

    def test_05_downtoners_preserved(self) -> None:
        out = unified_preprocess_text("aplikasinya cukup bagus tapi agak lambat sedikit")
        tokens = out.split()
        for word in ["cukup", "bagus", "agak", "lambat", "sedikit"]:
            self.assertIn(word, tokens)

    def test_06_contrast_conjunctions_preserved(self) -> None:
        out = unified_preprocess_text("tampilan bagus tetapi lambat namun kadang error padahal penting")
        tokens = out.split()
        for conj in ["tetapi", "namun", "padahal"]:
            self.assertIn(conj, tokens)

    def test_07_no_stemming_applied(self) -> None:
        out1 = unified_preprocess_text("sangat membantu")
        self.assertIn("membantu", out1.split())
        self.assertNotIn("bantu", out1.split())

        out2 = unified_preprocess_text("saldo berkurang")
        self.assertIn("berkurang", out2.split())

    def test_08_domain_phrases_preserved_and_scored_correctly(self) -> None:
        cases = [
            ("aplikasi tidak bisa digunakan", "negatif"),
            ("tidak bisa dibuka di hp saya", "negatif"),
            ("fitur ini tidak berfungsi dengan baik", "negatif"),
            ("aplikasi loading terus saat dibuka", "negatif"),
            ("transaksi berhasil namun saldo belum bertambah", "negatif"),
            ("suka lag saat cek jadwal", "negatif"),
            ("jadwal tidak pernah sesuai", "negatif"),
            ("top up berhasil tetapi saldo tidak masuk", "negatif"),
        ]
        for text, expected_label in cases:
            prepped = unified_preprocess_text(text)
            res = score_review_lexicon(prepped)
            self.assertEqual(res["sentiment_label"], expected_label, f"{text} -> '{prepped}' -> {res}")

    def test_09_empty_and_null_safe(self) -> None:
        self.assertEqual(unified_preprocess_text(""), "")
        self.assertEqual(unified_preprocess_text("   !!! 12345  "), "")
        self.assertEqual(unified_preprocess_text(None), "")
        self.assertEqual(unified_preprocess_text(float("nan")), "")

        df = pd.DataFrame({"content": ["bagus", None, "", "123"]})
        out_df, stats = unified_preprocess_dataframe(df)
        self.assertEqual(stats["total_input"], 4)
        self.assertEqual(stats["non_empty_count"], 1)
        self.assertEqual(stats["empty_count"], 3)


if __name__ == "__main__":
    unittest.main()
