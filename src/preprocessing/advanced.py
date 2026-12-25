"""Advanced text preprocessing module (Phase 3): NLTK stopwords + Sastrawi stemming."""

from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import pandas as pd

from src.config.logging_config import get_logger
from src.config.settings import (
    AppPaths,
    DataConfig,
    ProposedLabelingConfig,
    get_app_paths,
    get_research_config,
)
from src.data.loader import compute_file_sha256


logger = get_logger("preprocessing.advanced")


class NLTKResourceError(Exception):
    """Raised when required NLTK stopword resources are missing."""


@dataclass(frozen=True)
class StopwordResourcesStatus:
    """Status and metadata of NLTK + domain stopword configuration."""

    available: bool
    nltk_version: str
    nltk_stopword_count: int
    domain_stopwords: Tuple[str, ...]
    protected_negation_words: Tuple[str, ...]
    effective_stopword_count: int
    effective_stopwords: FrozenSet[str]
    message: str


@dataclass(frozen=True)
class AdvancedPreprocessingResult:
    """Container for final preprocessed dataset and report."""

    df: pd.DataFrame
    report: Dict[str, Any]
    output_csv_path: Path
    report_json_path: Path


def get_sastrawi_version() -> str:
    """Return installed Sastrawi package version."""
    try:
        return importlib.metadata.version("Sastrawi")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def load_stopword_resources(
    domain_stopwords: Sequence[str] | None = None,
    protected_negations: Sequence[str] | None = None,
    nltk_stopwords_override: Optional[Sequence[str]] = None,
) -> StopwordResourcesStatus:
    """Load NLTK Indonesian stopwords, add domain terms, and exclude protected negations."""
    import nltk

    cfg = get_research_config().labeling
    dom_sw = tuple(w.strip().lower() for w in (domain_stopwords or cfg.domain_stopwords) if w.strip())
    prot_neg = tuple(w.strip().lower() for w in (protected_negations or cfg.negation_words) if w.strip())

    if nltk_stopwords_override is not None:
        base_words = [str(w).strip().lower() for w in nltk_stopwords_override if str(w).strip()]
    else:
        try:
            from nltk.corpus import stopwords

            base_words = [str(w).strip().lower() for w in stopwords.words("indonesian") if str(w).strip()]
        except LookupError as exc:
            raise NLTKResourceError(
                "Korpus NLTK stopwords belum terpasang. Jalankan perintah berikut secara manual: "
                "`python -m nltk.downloader stopwords`"
            ) from exc

    effective = (frozenset(base_words) | frozenset(dom_sw)) - frozenset(prot_neg)
    return StopwordResourcesStatus(
        available=True,
        nltk_version=nltk.__version__,
        nltk_stopword_count=len(set(base_words)),
        domain_stopwords=dom_sw,
        protected_negation_words=prot_neg,
        effective_stopword_count=len(effective),
        effective_stopwords=effective,
        message=f"NLTK stopwords ({len(set(base_words))}) + domain ({len(dom_sw)}) - negasi ({len(prot_neg)}) = {len(effective)} kata.",
    )


def remove_stopwords(
    tokens: Sequence[str],
    effective_stopwords: FrozenSet[str],
    protected_negations: FrozenSet[str],
) -> Tuple[List[str], int]:
    """Remove stopwords deterministically while always preserving protected negation words."""
    kept: List[str] = []
    removed_count = 0
    for tok in tokens:
        t = str(tok).strip().lower()
        if not t:
            continue
        if t in protected_negations:
            kept.append(t)
        elif t in effective_stopwords:
            removed_count += 1
        else:
            kept.append(t)
    return kept, removed_count


def create_sastrawi_stemmer() -> Callable[[str], str]:
    """Create and return Sastrawi Indonesian stemmer callable."""
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

    stemmer = StemmerFactory().create_stemmer()
    return stemmer.stem


def stem_tokens(
    tokens: Sequence[str],
    stem_fn: Callable[[str], str],
    protected_negations: FrozenSet[str],
    stem_cache: Dict[str, str],
) -> Tuple[List[str], int]:
    """Stem tokens using Sastrawi with per-token caching and negation preservation."""
    stemmed: List[str] = []
    changed_count = 0
    for tok in tokens:
        t = str(tok).strip().lower()
        if not t:
            continue
        if t in protected_negations:
            stemmed.append(t)
            continue
        if t not in stem_cache:
            stem_cache[t] = stem_fn(t)
        s_tok = stem_cache[t]
        if s_tok != t:
            changed_count += 1
        stemmed.append(s_tok)
    return stemmed, changed_count


def run_advanced_preprocessing(
    input_csv_path: Path | None = None,
    output_csv_path: Path | None = None,
    report_json_path: Path | None = None,
    data_config: DataConfig | None = None,
    labeling_config: ProposedLabelingConfig | None = None,
    paths: AppPaths | None = None,
    nltk_stopwords_override: Optional[Sequence[str]] = None,
    stem_fn_override: Optional[Callable[[str], str]] = None,
) -> AdvancedPreprocessingResult:
    """Execute Phase 3 advanced preprocessing (NLTK stopword removal + Sastrawi stemming).

    Preserves sentiment_score and sentiment_label unchanged from Phase 3 labeling.
    Retains all rows (including empty final texts flagged via empty_text_flag).
    """
    start_time = time.perf_counter()
    app_paths = paths or get_app_paths()
    res_cfg = get_research_config()
    d_cfg = data_config or res_cfg.data
    l_cfg = labeling_config or res_cfg.labeling

    src = input_csv_path or app_paths.labeled_dataset_file
    out_csv = output_csv_path or app_paths.final_preprocessed_file
    out_json = report_json_path or app_paths.advanced_preprocessing_report_file

    if not src.is_file():
        raise FileNotFoundError(f"Dataset berlabel tidak ditemukan: {src}")

    df = pd.read_csv(src, encoding="utf-8")
    required_cols = {
        d_cfg.text_column,
        d_cfg.score_column,
        d_cfg.date_column,
        "normalized_text",
        "sentiment_score",
        "sentiment_label",
        "matched_term_count",
        "empty_text_flag",
    }
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan pada {src.name}: {', '.join(missing)}"
        )

    input_checksum = compute_file_sha256(src)
    sw_status = load_stopword_resources(
        domain_stopwords=l_cfg.domain_stopwords,
        protected_negations=l_cfg.negation_words,
        nltk_stopwords_override=nltk_stopwords_override,
    )
    protected_neg = frozenset(sw_status.protected_negation_words)

    stem_fn = stem_fn_override or create_sastrawi_stemmer()
    sastrawi_version = get_sastrawi_version()
    stem_cache: Dict[str, str] = {}

    work = df.copy()
    sentiment_before = {
        str(k): int(v) for k, v in work["sentiment_label"].value_counts().items()
    }
    empty_before_count = int(
        (work["normalized_text"].fillna("").astype(str).str.strip() == "").sum()
    )

    stopword_removed_list: List[str] = []
    stemmed_list: List[str] = []
    final_list: List[str] = []
    empty_flags: List[bool] = []

    total_tokens_removed = 0
    reviews_affected_by_stopwords = 0
    total_terms_changed_by_stemming = 0
    reviews_affected_by_stemming = 0

    for _, row in work.iterrows():
        norm_text = (
            "" if pd.isna(row["normalized_text"]) else str(row["normalized_text"]).strip()
        )
        tokens = norm_text.split() if norm_text else []

        kept_tokens, removed_cnt = remove_stopwords(
            tokens,
            effective_stopwords=sw_status.effective_stopwords,
            protected_negations=protected_neg,
        )
        total_tokens_removed += removed_cnt
        if removed_cnt > 0:
            reviews_affected_by_stopwords += 1

        if d_cfg.use_stemming:
            stemmed_tokens, changed_cnt = stem_tokens(
                kept_tokens,
                stem_fn=stem_fn,
                protected_negations=protected_neg,
                stem_cache=stem_cache,
            )
        else:
            stemmed_tokens, changed_cnt = list(kept_tokens), 0

        total_terms_changed_by_stemming += changed_cnt
        if changed_cnt > 0:
            reviews_affected_by_stemming += 1

        sw_text = " ".join(kept_tokens)
        st_text = " ".join(stemmed_tokens)
        stopword_removed_list.append(sw_text)
        stemmed_list.append(st_text)
        final_list.append(st_text)
        empty_flags.append(st_text == "")

    work["stopword_removed_text"] = stopword_removed_list
    work["stemmed_text"] = stemmed_list
    work["final_text"] = final_list
    work["empty_text_flag"] = empty_flags

    # Verify sentiment labels and scores remain strictly unchanged
    sentiment_after = {
        str(k): int(v) for k, v in work["sentiment_label"].value_counts().items()
    }
    if sentiment_before != sentiment_after:
        raise RuntimeError(
            "Integritas pelabelan terganggu: distribusi sentimen berubah setelah preprocessing lanjutan."
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_suffix(".csv.tmp")
    work.to_csv(tmp_csv, index=False, encoding="utf-8")
    tmp_csv.replace(out_csv)

    output_checksum = compute_file_sha256(out_csv)
    elapsed = round(time.perf_counter() - start_time, 4)

    empty_after_count = int(sum(1 for flag in empty_flags if flag))
    empty_indices = [int(i) for i, flag in enumerate(empty_flags) if flag]

    report: Dict[str, Any] = {
        "input_file_name": src.name,
        "input_checksum": input_checksum,
        "output_file_name": out_csv.name,
        "output_checksum": output_checksum,
        "input_row_count": int(len(work)),
        "output_row_count": int(len(work)),
        "stopword_configuration": {
            "source": "NLTK Indonesian stopwords + domain-specific stopwords",
            "nltk_version": sw_status.nltk_version,
            "nltk_stopword_count": sw_status.nltk_stopword_count,
            "domain_stopwords": list(sw_status.domain_stopwords),
            "protected_negation_words": list(sw_status.protected_negation_words),
            "effective_stopword_count": sw_status.effective_stopword_count,
        },
        "stemming_configuration": {
            "enabled": d_cfg.use_stemming,
            "library": "Sastrawi",
            "sastrawi_version": sastrawi_version,
            "protected_negation_words": list(sw_status.protected_negation_words),
            "unique_tokens_stemmed": len(stem_cache),
        },
        "tokens_removed_count": int(total_tokens_removed),
        "reviews_affected_by_stopwords": int(reviews_affected_by_stopwords),
        "terms_changed_by_stemming": int(total_terms_changed_by_stemming),
        "reviews_affected_by_stemming": int(reviews_affected_by_stemming),
        "empty_text_before_advanced_count": empty_before_count,
        "empty_text_after_advanced_count": empty_after_count,
        "empty_final_text_indices": empty_indices,
        "sentiment_distribution_before": sentiment_before,
        "sentiment_distribution_after": sentiment_after,
        "sentiment_labels_preserved": sentiment_before == sentiment_after,
        "processing_time_seconds": elapsed,
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
        "known_limitations": [
            (
                f"Terdapat {empty_after_count} ulasan dengan final_text kosong setelah stopword removal & stemming "
                "(ditandai empty_text_flag=True dan tidak dihapus diam-diam). Ulasan kosong menghasilkan vektor "
                "TF-IDF bernilai nol pada Phase 4 dan memerlukan konfirmasi kelayakan modeling sebelum split/training."
            ),
            "Stemming Sastrawi bersifat deterministik pada token tunggal hasil normalisasi.",
        ],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_json.replace(out_json)

    logger.info(
        "Advanced preprocessing complete: %d rows in %.4fs (stopwords_removed=%d, stemmed_terms=%d, empty_after=%d)",
        len(work),
        elapsed,
        total_tokens_removed,
        total_terms_changed_by_stemming,
        empty_after_count,
    )
    return AdvancedPreprocessingResult(
        df=work,
        report=report,
        output_csv_path=out_csv,
        report_json_path=out_json,
    )
