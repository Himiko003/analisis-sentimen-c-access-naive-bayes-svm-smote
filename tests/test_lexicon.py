"""Unit tests for Lexicon-Based Indonesian Sentiment Labeling (Revision 2)."""

import unittest

import pandas as pd

from utils.lexicon import (
    label_dataframe_with_lexicon,
    load_domain_phrases,
    load_lexicon_weights,
    load_slang_dictionary,
    score_review_lexicon,
)
from utils.preprocessing import preprocess_dataframe


class TestLexiconScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.weights = load_lexicon_weights()
        cls.slang = load_slang_dictionary()
        cls.phrases = load_domain_phrases()

    def _score(self, text: str):
        return score_review_lexicon(
            text,
            lexicon_weights=self.weights,
            slang_dict=self.slang,
            domain_phrases=self.phrases,
        )

    def test_01_simple_positive(self) -> None:
        res = self._score("aplikasinya bagus dan sangat membantu")
        self.assertEqual(res["sentiment_label"], "positif")
        self.assertGreater(res["sentiment_score"], 0)
        self.assertEqual(res["labeling_status"], "matched")

    def test_02_simple_negative(self) -> None:
        res = self._score("aplikasi sering error dan lambat")
        self.assertEqual(res["sentiment_label"], "negatif")
        self.assertLess(res["sentiment_score"], 0)
        self.assertEqual(res["labeling_status"], "matched")

    def test_03_neutral_balanced(self) -> None:
        res = self._score("bagus tapi ribet")
        self.assertEqual(res["sentiment_label"], "netral")
        self.assertEqual(res["sentiment_score"], 0.0)
        self.assertEqual(res["labeling_status"], "balanced_neutral")

    def test_04_positive_with_negation(self) -> None:
        res = self._score("aplikasinya tidak bagus dan tidak puas")
        self.assertEqual(res["sentiment_label"], "negatif")
        self.assertLess(res["sentiment_score"], 0)

    def test_05_negative_with_negation(self) -> None:
        res = self._score("aplikasinya tidak buruk dan tidak error")
        self.assertEqual(res["sentiment_label"], "positif")
        self.assertGreater(res["sentiment_score"], 0)

    def test_06_mixed_sentiment(self) -> None:
        res = self._score("aplikasi bagus tapi sering error dan lambat sekali")
        self.assertEqual(res["sentiment_label"], "negatif")
        self.assertTrue(len(res["matched_positive_words"]) > 0)
        self.assertTrue(len(res["matched_negative_words"]) > 0)

    def test_07_no_lexicon_match_is_unlabeled_not_neutral(self) -> None:
        res = self._score("stasiun manggarai jakarta")
        self.assertEqual(res["sentiment_label"], "")
        self.assertEqual(res["sentiment_score"], 0.0)
        self.assertEqual(res["matched_word_count"], 0)
        self.assertEqual(res["labeling_status"], "unlabeled")

    def test_08_slang_handling(self) -> None:
        self.assertEqual(self._score("apk bgs bgt")["sentiment_label"], "positif")
        self.assertEqual(self._score("mantab")["sentiment_label"], "positif")
        self.assertEqual(self._score("baguss")["sentiment_label"], "positif")
        self.assertEqual(self._score("mmbntu")["sentiment_label"], "positif")
        self.assertEqual(self._score("kRL cikarang jalan nya kaya keong, leled")["sentiment_label"], "negatif")
        self.assertEqual(self._score("ngelag abiez")["sentiment_label"], "negatif")
        self.assertEqual(self._score("g bs di buka !")["sentiment_label"], "negatif")

    def test_09_intensifier_handling(self) -> None:
        base = self._score("aplikasinya bagus")
        amp = self._score("aplikasinya sangat bagus")
        post_amp = self._score("aplikasinya bagus banget")
        down = self._score("aplikasinya cukup bagus")
        self.assertGreater(amp["sentiment_score"], base["sentiment_score"])
        self.assertGreater(post_amp["sentiment_score"], base["sentiment_score"])
        self.assertLess(down["sentiment_score"], base["sentiment_score"])

    def test_10_empty_review_is_unlabeled(self) -> None:
        res = self._score("   ")
        self.assertEqual(res["sentiment_label"], "")
        self.assertEqual(res["sentiment_score"], 0.0)
        self.assertEqual(res["labeling_status"], "unlabeled")

    def test_11_emoji_and_punctuation_only_is_unlabeled(self) -> None:
        res = self._score("😊😡👍 !!! ??? ...")
        self.assertEqual(res["sentiment_label"], "")
        self.assertEqual(res["sentiment_score"], 0.0)
        self.assertEqual(res["labeling_status"], "unlabeled")

    def test_12_repeated_sentiment_words_and_chars(self) -> None:
        res_chars = self._score("bagusss sekali")
        self.assertEqual(res_chars["sentiment_label"], "positif")
        res_hyphen = self._score("bagus-bagus cepat")
        self.assertEqual(res_hyphen["sentiment_label"], "positif")
        self.assertGreater(res_hyphen["sentiment_score"], 3.0)

    def test_13_top_up_not_corrupted_to_bagus_up(self) -> None:
        res_neutral_service = self._score("top up saldo kmt")
        self.assertEqual(res_neutral_service["sentiment_score"], 0.0)
        self.assertEqual(res_neutral_service["labeling_status"], "unlabeled")
        res_complaint = self._score("masa sekarang perbarui saldo ga bisa pda hal udah top up")
        self.assertEqual(res_complaint["sentiment_label"], "negatif")

    def test_14_domain_phrases_no_double_scoring(self) -> None:
        for phrase_text in [
            "tidak bisa digunakan",
            "tidak bisa login",
            "tidak bisa dibuka",
            "gagal login",
            "gopay tidak bisa dihubungkan",
            "gabisa dibuka",
        ]:
            res = self._score(phrase_text)
            self.assertEqual(res["sentiment_label"], "negatif", phrase_text)
            self.assertEqual(res["matched_word_count"], 1, phrase_text)

    def test_15_new_domain_words(self) -> None:
        for w in ["keren & lengkap", "akurat", "TERPERCAYA", "Profesional", "jos", "cihuyyy", "mantap"]:
            self.assertEqual(self._score(w)["sentiment_label"], "positif", w)
        for w in ["payah...", "kacau", "ngaretttt"]:
            self.assertEqual(self._score(w)["sentiment_label"], "negatif", w)

    def test_16_unlabeled_excluded_from_preprocessing_and_rating_ignored(self) -> None:
        df = pd.DataFrame(
            [
                {"review_id": "1", "content": "aplikasinya bagus sekali", "score": 1, "date": "2026-01-01"},
                {"review_id": "2", "content": "aplikasi sering error parah", "score": 5, "date": "2026-01-02"},
                {"review_id": "3", "content": "stasiun manggarai jakarta", "score": 5, "date": "2026-01-03"},
            ]
        )
        labeled = label_dataframe_with_lexicon(
            df, lexicon_weights=self.weights, slang_dict=self.slang, domain_phrases=self.phrases
        )
        self.assertEqual(labeled.loc[0, "sentiment"], "positif")
        self.assertEqual(labeled.loc[1, "sentiment"], "negatif")
        self.assertEqual(labeled.loc[2, "sentiment"], "")
        self.assertEqual(labeled.loc[2, "labeling_status"], "unlabeled")
        self.assertEqual(labeled.loc[2, "annotation_status"], "belum_dilabeli")

        prepped, stats = preprocess_dataframe(labeled)
        self.assertEqual(len(prepped), 2)
        self.assertEqual(stats["skipped_unlabeled"], 1)

    def test_17_negation_does_not_jump_over_excluded_tokens(self) -> None:
        # 'ngga' tidak boleh melompati 'update' untuk membalik 'sesat'
        res = self._score("jadwal ngga update sesat")
        self.assertEqual(res["sentiment_label"], "negatif")
        self.assertLess(res["sentiment_score"], 0)
        self.assertNotIn("sesat(neg)", res["matched_positive_words"])

        # Negasi dengan intensifier tetap membalik kata sentimen setelah intensifier
        res_int = self._score("aplikasinya tidak terlalu bagus")
        self.assertEqual(res_int["sentiment_label"], "negatif")

    def test_18_required_negation_and_complaint_phrases(self) -> None:
        negative_cases = [
            "jadwal tidak update",
            "jadwal ngga update",
            "aplikasi belum update",
            "jadwal tidak sesuai",
            "jadwal tidak jelas",
            "tidak bisa login",
            "tidak bisa dibuka",
            "saldo tidak masuk",
            "gagal transaksi",
            "transaksi berhasil tetapi saldo tidak masuk",
        ]
        for text in negative_cases:
            res = self._score(text)
            self.assertEqual(res["sentiment_label"], "negatif", f"Failed for: {text} -> {res}")
            self.assertLess(res["sentiment_score"], 0, f"Score not < 0 for: {text}")

    def test_19_evaluated_unlabeled_words(self) -> None:
        for neg_text in ["apk ngaco neh", "Aplikasi Scam isi saldo", "IKLAN NYA BERISIK BANGET", "selalu delay", "apk nya delai bnaget", "Stuck di logo", "aplikasi loading terus"]:
            self.assertEqual(self._score(neg_text)["sentiment_label"], "negatif", neg_text)
        for pos_text in ["terbantu sekali dengan aplikasi ini", "This app very helpful"]:
            self.assertEqual(self._score(pos_text)["sentiment_label"], "positif", pos_text)

    def test_20_spot_check_variations(self) -> None:
        self.assertEqual(self._score("suka lag")["sentiment_label"], "negatif")
        self.assertEqual(self._score("top up berhasil tetapi saldo tidak masuk")["sentiment_label"], "negatif")
        self.assertEqual(self._score("transaksi berhasil namun saldo belum bertambah")["sentiment_label"], "negatif")
        self.assertEqual(self._score("saldo tidak masuk setelah top up")["sentiment_label"], "negatif")
        self.assertEqual(self._score("jadwal tidak pernah sesuai")["sentiment_label"], "negatif")
        self.assertEqual(self._score("jadwal ga pernah sesuai")["sentiment_label"], "negatif")
        self.assertEqual(self._score("jadwal selalu terlambat")["sentiment_label"], "negatif")
        self.assertEqual(self._score("aplikasi sangat membantu tetapi lambat")["sentiment_label"], "positif")
        self.assertEqual(self._score("aplikasi bagus tetapi sering lag")["sentiment_label"], "netral")
        self.assertEqual(self._score("jadwal sesuai tetapi aplikasi lambat")["sentiment_label"], "netral")


if __name__ == "__main__":
    unittest.main()
