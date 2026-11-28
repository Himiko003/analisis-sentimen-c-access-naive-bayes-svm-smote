"""Lexicon-Safe Unified Preprocessing (single-stage, no stemming) for labeling and TF-IDF."""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import nltk
from nltk.corpus import stopwords
import pandas as pd

from utils.lexicon import (
    AMPLIFIER_WORDS,
    CONTRAST_CONJUNCTIONS,
    DOWNTONER_WORDS,
    NEGATION_TOKENS,
    _collapse_all_repeated_chars,
    _reduce_repeated_chars,
    load_domain_phrases,
    load_lexicon_weights,
    load_slang_dictionary,
)

CUSTOM_STOPWORDS: Set[str] = {
    "aplikasi",
    "caccess",
    "access",
    "commuter",
    "kci",
    "nya",
}


@lru_cache(maxsize=1)
def get_protected_tokens() -> Set[str]:
    """Collect all tokens that MUST NOT be removed by stopword removal.

    Protects:
    - Negation words
    - Intensifiers (amplifiers & downtoners)
    - Contrast conjunctions
    - All sentiment words in active lexicon (positive, negative, domain overrides)
    - All component tokens of domain phrases
    """
    protected: Set[str] = set()
    protected.update(NEGATION_TOKENS)
    protected.update(AMPLIFIER_WORDS.keys())
    protected.update(DOWNTONER_WORDS.keys())
    protected.update(CONTRAST_CONJUNCTIONS)

    lexicon_weights = load_lexicon_weights()
    protected.update(lexicon_weights.keys())

    domain_phrases = load_domain_phrases()
    for phrase_tuple in domain_phrases.keys():
        protected.update(phrase_tuple)

    return protected


@lru_cache(maxsize=1)
def get_lexicon_safe_stopwords() -> Set[str]:
    """Return Indonesian stopwords excluding all lexicon-protected tokens."""
    try:
        base_stopwords = set(stopwords.words("indonesian"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        base_stopwords = set(stopwords.words("indonesian"))

    combined = base_stopwords.union(CUSTOM_STOPWORDS)
    return combined - get_protected_tokens()


def clean_text_unified(text: str) -> str:
    """Lowercase and remove URLs, mentions, digits, and noise punctuation (preserving hyphens)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\S+", " ", cleaned)
    cleaned = re.sub(r"@\w+", " ", cleaned)
    cleaned = re.sub(r"#", " ", cleaned)
    cleaned = re.sub(r"\d+", " ", cleaned)
    # Ganti tanda baca selain tanda hubung antar-kata dengan spasi
    cleaned = re.sub(r"[^a-z\-\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_unified_tokens(
    cleaned_text: str,
    slang_dict: Optional[Dict[str, str]] = None,
    protected_tokens: Optional[Set[str]] = None,
) -> List[str]:
    """Tokenize cleaned text, normalize repeated chars, and map slang via slang_dict.csv."""
    if not cleaned_text:
        return []

    if slang_dict is None:
        slang_dict = load_slang_dictionary()
    if protected_tokens is None:
        protected_tokens = get_protected_tokens()

    tokens: List[str] = []
    for raw_tok in cleaned_text.split():
        tok = raw_tok.strip("-")
        if not tok:
            continue

        reduced = _reduce_repeated_chars(tok)
        if reduced in slang_dict:
            tokens.extend(slang_dict[reduced].split())
            continue

        if reduced not in protected_tokens:
            collapsed = _collapse_all_repeated_chars(reduced)
            if collapsed in slang_dict:
                tokens.extend(slang_dict[collapsed].split())
                continue
            if collapsed in protected_tokens:
                tokens.append(collapsed)
                continue

        tokens.append(reduced)

    return tokens


def remove_stopwords_selective(
    tokens: List[str],
    safe_stopwords: Optional[Set[str]] = None,
) -> List[str]:
    """Remove non-sentiment stopwords while keeping negation, intensifiers, contrast, and lexicon tokens."""
    if safe_stopwords is None:
        safe_stopwords = get_lexicon_safe_stopwords()
    return [tok for tok in tokens if tok not in safe_stopwords]


def unified_preprocess_text(text: str) -> str:
    """Run Lexicon-Safe Unified Preprocessing (no stemming) on a single review string."""
    cleaned = clean_text_unified(text)
    if not cleaned:
        return ""
    tokens = normalize_unified_tokens(cleaned)
    tokens = remove_stopwords_selective(tokens)
    return " ".join(tokens)


def unified_preprocess_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply Lexicon-Safe Unified Preprocessing to a review DataFrame without altering source labels."""
    if "content" not in df.columns:
        raise ValueError("Kolom wajib `content` tidak ditemukan.")

    work_df = df.copy()
    work_df["content"] = work_df["content"].fillna("").astype(str)
    work_df["clean_text"] = work_df["content"].apply(clean_text_unified)
    work_df["preprocessed_text"] = work_df["content"].apply(unified_preprocess_text)

    empty_count = int((work_df["preprocessed_text"].str.strip() == "").sum())
    stats: Dict[str, Any] = {
        "total_input": int(len(work_df)),
        "non_empty_count": int(len(work_df) - empty_count),
        "empty_count": empty_count,
        "stemming_applied": False,
    }
    return work_df, stats
