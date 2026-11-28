"""Lexicon-based Indonesian sentiment labeling with negation, intensifier, slang, and domain phrases."""

from __future__ import annotations

from functools import lru_cache
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

LEXICON_DIR = os.path.join("data", "lexicon")
POSITIVE_LEXICON_PATH = os.path.join(LEXICON_DIR, "positive_lexicon.csv")
NEGATIVE_LEXICON_PATH = os.path.join(LEXICON_DIR, "negative_lexicon.csv")
DOMAIN_OVERRIDES_PATH = os.path.join(LEXICON_DIR, "domain_overrides.csv")
EXCLUSIONS_PATH = os.path.join(LEXICON_DIR, "non_sentiment_exclusions.csv")
DOMAIN_PHRASES_PATH = os.path.join(LEXICON_DIR, "domain_phrases.csv")
SLANG_DICT_PATH = os.path.join(LEXICON_DIR, "slang_dict.csv")

LEXICON_SOURCE_INFO: Dict[str, str] = {
    "name": "InSet Lexicon (Indonesia Sentiment Lexicon)",
    "authors": "Fajri Koto & Gemala Y. Rahmaningtyas (2017)",
    "reference": "IEEE 21st International Conference on Asian Language Processing (IALP)",
    "repository": "https://github.com/fajri91/InSet",
    "license_note": "Publikasi akademik/riset tanpa file LICENSE eksplisit; digunakan dengan atribusi sumber.",
    "domain_overrides": "data/lexicon/domain_overrides.csv",
    "exclusions": "data/lexicon/non_sentiment_exclusions.csv",
    "domain_phrases": "data/lexicon/domain_phrases.csv",
    "slang_dict": "data/lexicon/slang_dict.csv",
}

CLAUSE_BREAK_TOKEN = "<CLAUSE>"

NEGATION_TOKENS: Set[str] = {
    "tidak",
    "bukan",
    "jangan",
    "belum",
    "kurang",
    "tak",
    "tanpa",
    "tiada",
}

CONTRAST_CONJUNCTIONS: Set[str] = {
    "tapi",
    "tetapi",
    "namun",
    "padahal",
    "sedangkan",
    "melainkan",
}

AMPLIFIER_WORDS: Dict[str, float] = {
    "sangat": 1.5,
    "amat": 1.5,
    "terlalu": 1.5,
    "sekali": 1.5,
    "banget": 1.5,
    "sungguh": 1.5,
    "paling": 1.5,
    "super": 1.5,
    "betul": 1.3,
    "benar": 1.3,
}

POST_INTENSIFIERS: Dict[str, float] = {
    "banget": 1.5,
    "sekali": 1.5,
}

DOWNTONER_WORDS: Dict[str, float] = {
    "cukup": 0.5,
    "agak": 0.5,
    "lumayan": 0.5,
    "sedikit": 0.5,
}


@lru_cache(maxsize=4)
def load_slang_dictionary(slang_path: str = SLANG_DICT_PATH) -> Dict[str, str]:
    """Load slang-to-standard mapping from CSV."""
    if not os.path.exists(slang_path):
        return {}
    df = pd.read_csv(slang_path, dtype=str)
    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        slang = str(row.get("slang", "")).strip().lower()
        standard = str(row.get("standard", "")).strip().lower()
        if slang and standard:
            mapping[slang] = standard
    return mapping


@lru_cache(maxsize=4)
def load_non_sentiment_exclusions(exclusions_path: str = EXCLUSIONS_PATH) -> Set[str]:
    """Load non-sentiment function/domain words excluded from raw InSet polarity scoring."""
    if not os.path.exists(exclusions_path):
        return set()
    df = pd.read_csv(exclusions_path, dtype=str)
    return {
        str(w).strip().lower()
        for w in df.get("word", pd.Series(dtype=str)).dropna()
        if str(w).strip()
    }


@lru_cache(maxsize=4)
def load_domain_phrases(phrases_path: str = DOMAIN_PHRASES_PATH) -> Dict[Tuple[str, ...], float]:
    """Load multi-word domain complaint and neutral service phrases."""
    if not os.path.exists(phrases_path):
        return {}
    df = pd.read_csv(phrases_path)
    phrases: Dict[Tuple[str, ...], float] = {}
    for _, row in df.iterrows():
        phrase = str(row.get("phrase", "")).strip().lower()
        if phrase:
            phrases[tuple(phrase.split())] = float(row["weight"])
    return phrases


@lru_cache(maxsize=4)
def load_lexicon_weights(
    pos_path: str = POSITIVE_LEXICON_PATH,
    neg_path: str = NEGATIVE_LEXICON_PATH,
    overrides_path: str = DOMAIN_OVERRIDES_PATH,
    exclusions_path: str = EXCLUSIONS_PATH,
) -> Dict[str, float]:
    """Load positive, negative, exclusions, and domain-override lexicons into a unified map."""
    if not os.path.exists(pos_path):
        raise FileNotFoundError(f"Positive lexicon tidak ditemukan: {pos_path}")
    if not os.path.exists(neg_path):
        raise FileNotFoundError(f"Negative lexicon tidak ditemukan: {neg_path}")

    pos_df = pd.read_csv(pos_path)
    neg_df = pd.read_csv(neg_path)
    exclusions = load_non_sentiment_exclusions(exclusions_path)

    pos_map: Dict[str, float] = {}
    for _, row in pos_df.iterrows():
        w = str(row["word"]).strip().lower()
        if w:
            pos_map[w] = float(row["weight"])

    neg_map: Dict[str, float] = {}
    for _, row in neg_df.iterrows():
        w = str(row["word"]).strip().lower()
        if w:
            neg_map[w] = float(row["weight"])

    combined: Dict[str, float] = {}
    all_words = (set(pos_map.keys()) | set(neg_map.keys())) - exclusions - NEGATION_TOKENS
    for word in all_words:
        net = pos_map.get(word, 0.0) + neg_map.get(word, 0.0)
        if net != 0.0:
            combined[word] = net

    if os.path.exists(overrides_path):
        ov_df = pd.read_csv(overrides_path)
        for _, row in ov_df.iterrows():
            w = str(row["word"]).strip().lower()
            if w:
                combined[w] = float(row["weight"])

    return combined


def _reduce_repeated_chars(token: str) -> str:
    """Collapse 3+ identical consecutive characters (e.g. 'bagusss' -> 'bagus')."""
    return re.sub(r"(.)\1{2,}", r"\1", token)


def _collapse_all_repeated_chars(token: str) -> str:
    """Collapse 2+ identical consecutive characters as fallback (e.g. 'bangett' -> 'banget')."""
    return re.sub(r"(.)\1+", r"\1", token)


def tokenize_for_lexicon(
    text: str,
    slang_dict: Optional[Dict[str, str]] = None,
    known_words: Optional[Set[str]] = None,
) -> List[str]:
    """Tokenize review text while preserving clause boundaries, negation, intensifiers, and slang."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []

    raw = str(text).lower()
    raw = re.sub(r"http\S+|www\S+", " ", raw)
    raw = re.sub(r"@\w+", " ", raw)
    raw = re.sub(r"#", " ", raw)
    raw = re.sub(r"[.,!?;:\n\r]+", f" {CLAUSE_BREAK_TOKEN} ", raw)
    raw = re.sub(r"[^a-z\-\s<>A-Z]", " ", raw)

    if slang_dict is None:
        slang_dict = load_slang_dictionary()

    special_words = (
        NEGATION_TOKENS
        | CONTRAST_CONJUNCTIONS
        | set(AMPLIFIER_WORDS.keys())
        | set(DOWNTONER_WORDS.keys())
    )

    tokens: List[str] = []
    for part in raw.split():
        if part == CLAUSE_BREAK_TOKEN:
            if tokens and tokens[-1] != CLAUSE_BREAK_TOKEN:
                tokens.append(CLAUSE_BREAK_TOKEN)
            continue

        cleaned_part = part.strip("-")
        if not cleaned_part:
            continue

        normalized_part = _reduce_repeated_chars(cleaned_part)
        if normalized_part in slang_dict:
            tokens.extend(slang_dict[normalized_part].split())
            continue

        # Fallback untuk pemanjangan 2 huruf di kata informal (mis. 'bangett', 'baguss')
        if normalized_part not in special_words and (
            known_words is None or normalized_part not in known_words
        ):
            collapsed = _collapse_all_repeated_chars(normalized_part)
            if collapsed in slang_dict:
                tokens.extend(slang_dict[collapsed].split())
                continue
            if collapsed in special_words or (known_words is not None and collapsed in known_words):
                tokens.append(collapsed)
                continue

        tokens.append(normalized_part)

    return tokens


def score_review_lexicon(
    text: str,
    lexicon_weights: Optional[Dict[str, float]] = None,
    slang_dict: Optional[Dict[str, str]] = None,
    domain_phrases: Optional[Dict[Tuple[str, ...], float]] = None,
    negation_window: int = 1,
) -> Dict[str, Any]:
    """Compute lexicon-based sentiment score and label.

    Rules:
    - Domain phrases (e.g. 'tidak bisa login', 'top up') are matched longest-first inside a clause
      to prevent double scoring or false polarity from service terms.
    - Score > 0 -> 'positif', Score < 0 -> 'negatif'.
    - Score == 0 with matched sentiment words -> 'netral' ('balanced_neutral').
    - No matched sentiment words -> '' ('unlabeled'), NOT automatically 'netral'.
    """
    if lexicon_weights is None:
        lexicon_weights = load_lexicon_weights()
    if slang_dict is None:
        slang_dict = load_slang_dictionary()
    if domain_phrases is None:
        domain_phrases = load_domain_phrases()

    known_words = set(lexicon_weights.keys())
    tokens = tokenize_for_lexicon(text, slang_dict=slang_dict, known_words=known_words)
    max_phrase_len = max((len(p) for p in domain_phrases), default=0)

    total_score = 0.0
    matched_pos: List[str] = []
    matched_neg: List[str] = []

    neg_remaining = 0
    pending_intensifier = 1.0
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]

        if tok == CLAUSE_BREAK_TOKEN or tok in CONTRAST_CONJUNCTIONS:
            neg_remaining = 0
            pending_intensifier = 1.0
            i += 1
            continue

        # 1. Cek domain phrase terpanjang terlebih dahulu (anti double scoring)
        phrase_matched = False
        for plen in range(min(max_phrase_len, n - i), 1, -1):
            span = tuple(tokens[i : i + plen])
            if CLAUSE_BREAK_TOKEN in span:
                continue
            if span in domain_phrases:
                p_weight = domain_phrases[span]
                phrase_str = " ".join(span)
                step = plen
                if p_weight != 0.0:
                    next_idx = i + step
                    if next_idx < n and tokens[next_idx] in POST_INTENSIFIERS:
                        pending_intensifier *= POST_INTENSIFIERS[tokens[next_idx]]
                        step += 1
                    eff = p_weight * pending_intensifier
                    total_score += eff
                    if eff > 0:
                        matched_pos.append(phrase_str)
                    elif eff < 0:
                        matched_neg.append(phrase_str)
                neg_remaining = 0
                pending_intensifier = 1.0
                i += step
                phrase_matched = True
                break
        if phrase_matched:
            continue

        if tok in NEGATION_TOKENS:
            neg_remaining = negation_window
            pending_intensifier = 1.0
            i += 1
            continue

        if tok in AMPLIFIER_WORDS:
            pending_intensifier = AMPLIFIER_WORDS[tok]
            i += 1
            continue

        if tok in DOWNTONER_WORDS:
            pending_intensifier = DOWNTONER_WORDS[tok]
            i += 1
            continue

        # 2. Cek frasa bigram dari lexicon umum atau unigram / kata ulang
        matched_unit = None
        base_weight = 0.0
        step = 1

        if i + 1 < n and tokens[i + 1] != CLAUSE_BREAK_TOKEN:
            bigram = f"{tok} {tokens[i + 1]}"
            if bigram in lexicon_weights:
                matched_unit = bigram
                base_weight = lexicon_weights[bigram]
                step = 2

        if matched_unit is None and tok in lexicon_weights:
            matched_unit = tok
            base_weight = lexicon_weights[tok]
        elif matched_unit is None and "-" in tok:
            sub_parts = [p for p in tok.split("-") if p]
            if sub_parts and all(p in lexicon_weights for p in sub_parts):
                matched_unit = tok
                base_weight = sum(lexicon_weights[p] for p in sub_parts)

        if matched_unit is not None and base_weight != 0.0:
            next_idx = i + step
            if next_idx < n and tokens[next_idx] in POST_INTENSIFIERS:
                pending_intensifier *= POST_INTENSIFIERS[tokens[next_idx]]
                step += 1

            effective_weight = base_weight * pending_intensifier
            is_negated = neg_remaining > 0
            if is_negated:
                effective_weight = -effective_weight
                neg_remaining = 0

            total_score += effective_weight
            tag = f"{matched_unit}(neg)" if is_negated else matched_unit
            if effective_weight > 0:
                matched_pos.append(tag)
            elif effective_weight < 0:
                matched_neg.append(tag)

            pending_intensifier = 1.0
            i += step
            continue

        if neg_remaining > 0:
            neg_remaining -= 1
        pending_intensifier = 1.0
        i += 1

    rounded_score = round(float(total_score), 2)
    matched_count = len(matched_pos) + len(matched_neg)

    if matched_count == 0:
        label = ""
        status = "unlabeled"
    elif rounded_score > 0:
        label = "positif"
        status = "matched"
    elif rounded_score < 0:
        label = "negatif"
        status = "matched"
    else:
        label = "netral"
        status = "balanced_neutral"

    return {
        "sentiment_score": rounded_score,
        "sentiment_label": label,
        "matched_positive_words": ", ".join(matched_pos),
        "matched_negative_words": ", ".join(matched_neg),
        "matched_word_count": int(matched_count),
        "labeling_method": "lexicon_based",
        "labeling_status": status,
    }


def label_dataframe_with_lexicon(
    df: pd.DataFrame,
    lexicon_weights: Optional[Dict[str, float]] = None,
    slang_dict: Optional[Dict[str, str]] = None,
    domain_phrases: Optional[Dict[Tuple[str, ...], float]] = None,
    text_column: Optional[str] = None,
) -> pd.DataFrame:
    """Apply lexicon-based sentiment labeling across a deduplicated review DataFrame.

    Uses `preprocessed_text` when available (Unified Preprocessing -> Lexicon Labeling),
    falling back to `content` if `preprocessed_text` is not present.
    Never uses Google Play rating (`score`) as sentiment label; `score` is kept only as metadata.
    Reviews with no lexicon match receive `labeling_status='unlabeled'` and empty `sentiment`.
    """
    target_col = text_column or ("preprocessed_text" if "preprocessed_text" in df.columns else "content")
    if target_col not in df.columns:
        raise ValueError(f"Kolom wajib `{target_col}` tidak ditemukan pada dataset.")

    if lexicon_weights is None:
        lexicon_weights = load_lexicon_weights()
    if slang_dict is None:
        slang_dict = load_slang_dictionary()
    if domain_phrases is None:
        domain_phrases = load_domain_phrases()

    out = df.copy()
    records = [
        score_review_lexicon(
            text,
            lexicon_weights=lexicon_weights,
            slang_dict=slang_dict,
            domain_phrases=domain_phrases,
        )
        for text in out[target_col].fillna("").astype(str)
    ]
    lex_df = pd.DataFrame(records)

    out["sentiment"] = lex_df["sentiment_label"]
    out["sentiment_label"] = lex_df["sentiment_label"]
    out["sentiment_score"] = lex_df["sentiment_score"]
    out["matched_positive_words"] = lex_df["matched_positive_words"]
    out["matched_negative_words"] = lex_df["matched_negative_words"]
    out["matched_word_count"] = lex_df["matched_word_count"]
    out["labeling_method"] = lex_df["labeling_method"]
    out["labeling_status"] = lex_df["labeling_status"]
    out["annotation_status"] = lex_df["labeling_status"].apply(
        lambda s: "belum_dilabeli" if s == "unlabeled" else "terverifikasi"
    )
    if "notes" not in out.columns:
        out["notes"] = ""
    return out


def get_lexicon_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute summary statistics from a lexicon-labeled DataFrame."""
    total = int(len(df))
    sent_series = df.get("sentiment", pd.Series(dtype=str)).fillna("").astype(str).str.lower()
    status_series = df.get("labeling_status", pd.Series(dtype=str)).fillna("").astype(str).str.lower()
    method_series = df.get("labeling_method", pd.Series(dtype=str)).fillna("").astype(str).str.lower()

    lexicon_labeled_count = int((method_series == "lexicon_based").sum())
    matched_count = int((status_series.isin(["matched", "balanced_neutral"])).sum())
    unlabeled_count = int((status_series.isin(["unlabeled", "no_lexicon_match"])).sum())
    balanced_count = int((status_series == "balanced_neutral").sum())

    return {
        "total": total,
        "lexicon_labeled": lexicon_labeled_count,
        "matched_reviews": matched_count,
        "no_match_reviews": unlabeled_count,
        "unlabeled_reviews": unlabeled_count,
        "balanced_neutral_reviews": balanced_count,
        "negatif": int((sent_series == "negatif").sum()),
        "netral": int((sent_series == "netral").sum()),
        "positif": int((sent_series == "positif").sum()),
    }
