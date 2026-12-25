"""Lexicon-based sentiment labeling with negation handling and explainability (Phase 3)."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, FrozenSet, List, Sequence, Tuple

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
from src.labeling.lexicon import InSetLexicon, load_inset_lexicon


logger = get_logger("labeling.sentiment")

_PUNCTUATION_BOUNDARIES = frozenset({",", ".", ";", ":", "!", "?", "/", "-", "(", ")"})


@dataclass(frozen=True)
class TokenScoringResult:
    """Explainable sentiment scoring output for a single review."""

    sentiment_score: float
    sentiment_label: str
    matched_term_count: int
    matched_terms: List[Dict[str, Any]]
    negation_adjustment_count: int
    lexicon_match_status: str
    empty_text_flag: bool


@dataclass(frozen=True)
class SentimentLabelingResult:
    """Container for labeled dataset DataFrame and labeling audit report."""

    df: pd.DataFrame
    report: Dict[str, Any]
    output_csv_path: Path
    report_json_path: Path
    lexicon_manifest: Dict[str, Any]


def classify_polarity_score(score: float) -> str:
    """Classify polarity score according to Proposal Section 3.6 Table 5."""
    if score > 0:
        return "Positif"
    if score < 0:
        return "Negatif"
    return "Netral"


def _parse_tokens_row(tokens_raw: Any, fallback_text: str) -> List[str]:
    """Parse Phase 2 JSON-serialized tokens or fall back deterministically."""
    if isinstance(tokens_raw, str) and tokens_raw.strip().startswith("["):
        try:
            parsed = json.loads(tokens_raw)
            if isinstance(parsed, list):
                return [str(t) for t in parsed if str(t).strip()]
        except json.JSONDecodeError:
            pass
    if not fallback_text:
        return []
    return [t for t in str(fallback_text).split() if t]


def score_tokens(
    tokens: Sequence[str],
    lexicon_weights: Dict[str, float],
    negation_words: FrozenSet[str],
    clause_boundaries: FrozenSet[str],
    negation_window: int = 2,
) -> TokenScoringResult:
    """Compute explainable sentiment polarity score and label for a sequence of tokens.

    Negation scope rule (proposed technical default):
    - Recognizes Indonesian negation cues (`tidak`, `bukan`, `belum`, `jangan`).
    - Each negation cue opens/extends a lookahead scope of `negation_window` tokens
      (reset on clause boundary conjunctions or punctuation).
    - When a lexicon-matched token is reached within the active negation window:
      * Odd active negation count flips sign (`-1 * base_weight`).
      * Even active negation count (repeated negation) cancels polarity inversion (`+1 * base_weight`).
      * Active negation cues consumed by that token contribute `0.0` themselves so
        standalone negation weights in InSet are not double-counted.
    - If a negation cue expires without reaching a lexicon-matched token, it falls
      back to its own weight in InSet (if present).
    """
    clean_tokens = [str(t).strip().lower() for t in tokens if str(t).strip()]
    if not clean_tokens:
        return TokenScoringResult(
            sentiment_score=0.0,
            sentiment_label="Netral",
            matched_term_count=0,
            matched_terms=[],
            negation_adjustment_count=0,
            lexicon_match_status="empty_text",
            empty_text_flag=True,
        )

    matched_terms: List[Dict[str, Any]] = []
    pending_negations: List[Tuple[int, str]] = []
    distance_left = 0
    negation_adjustments = 0

    def _flush_unconsumed_negations() -> None:
        nonlocal pending_negations
        for neg_idx, neg_tok in pending_negations:
            if neg_tok in lexicon_weights:
                w = float(lexicon_weights[neg_tok])
                matched_terms.append(
                    {
                        "token": neg_tok,
                        "index": neg_idx,
                        "role": "negation_cue_standalone",
                        "original_weight": w,
                        "negation_adjusted": False,
                        "negation_count": 0,
                        "final_contribution": w,
                    }
                )
        pending_negations = []

    for idx, token in enumerate(clean_tokens):
        if token in negation_words:
            pending_negations.append((idx, token))
            distance_left = negation_window
            continue

        if token in clause_boundaries or token in _PUNCTUATION_BOUNDARIES:
            _flush_unconsumed_negations()
            distance_left = 0
            continue

        if token in lexicon_weights:
            base_weight = float(lexicon_weights[token])
            if pending_negations and distance_left > 0:
                neg_count = len(pending_negations)
                multiplier = -1.0 if (neg_count % 2 == 1) else 1.0
                final_contrib = float(base_weight * multiplier)
                negation_adjustments += 1

                for neg_idx, neg_tok in pending_negations:
                    matched_terms.append(
                        {
                            "token": neg_tok,
                            "index": neg_idx,
                            "role": "negation_cue_consumed",
                            "original_weight": float(lexicon_weights.get(neg_tok, 0.0)),
                            "negation_adjusted": True,
                            "negation_count": neg_count,
                            "final_contribution": 0.0,
                        }
                    )
                pending_negations = []
                distance_left = 0

                matched_terms.append(
                    {
                        "token": token,
                        "index": idx,
                        "role": "lexicon_match",
                        "original_weight": base_weight,
                        "negation_adjusted": True,
                        "negation_count": neg_count,
                        "final_contribution": final_contrib,
                    }
                )
            else:
                matched_terms.append(
                    {
                        "token": token,
                        "index": idx,
                        "role": "lexicon_match",
                        "original_weight": base_weight,
                        "negation_adjusted": False,
                        "negation_count": 0,
                        "final_contribution": base_weight,
                    }
                )
        else:
            if distance_left > 0:
                distance_left -= 1
                if distance_left == 0:
                    _flush_unconsumed_negations()

    if pending_negations:
        _flush_unconsumed_negations()

    matched_terms.sort(key=lambda item: int(item["index"]))
    total_score = float(sum(float(item["final_contribution"]) for item in matched_terms))
    # Count only tokens that actually contributed from the lexicon (including standalone cues)
    lexicon_hit_count = sum(
        1
        for item in matched_terms
        if item["role"] in ("lexicon_match", "negation_cue_standalone")
    )
    match_status = "matched" if lexicon_hit_count > 0 else "no_lexicon_match"

    return TokenScoringResult(
        sentiment_score=total_score,
        sentiment_label=classify_polarity_score(total_score),
        matched_term_count=int(lexicon_hit_count),
        matched_terms=matched_terms,
        negation_adjustment_count=int(negation_adjustments),
        lexicon_match_status=match_status,
        empty_text_flag=False,
    )


def run_sentiment_labeling(
    input_csv_path: Path | None = None,
    output_csv_path: Path | None = None,
    report_json_path: Path | None = None,
    lexicon: InSetLexicon | None = None,
    data_config: DataConfig | None = None,
    labeling_config: ProposedLabelingConfig | None = None,
    paths: AppPaths | None = None,
) -> SentimentLabelingResult:
    """Execute InSet Lexicon sentiment labeling on initial preprocessed dataset."""
    start_time = time.perf_counter()
    app_paths = paths or get_app_paths()
    res_cfg = get_research_config()
    d_cfg = data_config or res_cfg.data
    l_cfg = labeling_config or res_cfg.labeling

    src = input_csv_path or app_paths.initial_preprocessed_file
    out_csv = output_csv_path or app_paths.labeled_dataset_file
    out_json = report_json_path or app_paths.labeling_report_file

    if not src.is_file():
        raise FileNotFoundError(f"Dataset preprocessing awal tidak ditemukan: {src}")

    df = pd.read_csv(src, encoding="utf-8")
    required_cols = {
        d_cfg.text_column,
        d_cfg.score_column,
        d_cfg.date_column,
        "normalized_text",
    }
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan pada {src.name}: {', '.join(missing)}"
        )

    input_checksum = compute_file_sha256(src)
    loaded_lexicon = lexicon or load_inset_lexicon(
        conflict_policy=l_cfg.conflict_policy,
        paths=app_paths,
    )

    neg_words = frozenset(l_cfg.negation_words)
    clause_bounds = frozenset(l_cfg.clause_boundary_words)

    work = df.copy()
    scores: List[float] = []
    labels: List[str] = []
    match_counts: List[int] = []
    matched_terms_json: List[str] = []
    neg_adj_counts: List[int] = []
    match_statuses: List[str] = []
    empty_flags: List[bool] = []

    reviews_with_negation_adj = 0
    total_negation_adj = 0

    for _, row in work.iterrows():
        norm_text = (
            "" if pd.isna(row["normalized_text"]) else str(row["normalized_text"]).strip()
        )
        tokens = norm_text.split() if norm_text else []
        res = score_tokens(
            tokens=tokens,
            lexicon_weights=loaded_lexicon.weights,
            negation_words=neg_words,
            clause_boundaries=clause_bounds,
            negation_window=l_cfg.negation_window,
        )
        scores.append(res.sentiment_score)
        labels.append(res.sentiment_label)
        match_counts.append(res.matched_term_count)
        matched_terms_json.append(json.dumps(res.matched_terms, ensure_ascii=False))
        neg_adj_counts.append(res.negation_adjustment_count)
        match_statuses.append(res.lexicon_match_status)
        empty_flags.append(res.empty_text_flag)
        if res.negation_adjustment_count > 0:
            reviews_with_negation_adj += 1
            total_negation_adj += res.negation_adjustment_count

    work["sentiment_score"] = scores
    work["sentiment_label"] = labels
    work["matched_term_count"] = match_counts
    work["matched_terms"] = matched_terms_json
    work["negation_adjustment_count"] = neg_adj_counts
    work["lexicon_match_status"] = match_statuses
    work["empty_text_flag"] = empty_flags

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_suffix(".csv.tmp")
    work.to_csv(tmp_csv, index=False, encoding="utf-8")
    tmp_csv.replace(out_csv)

    output_checksum = compute_file_sha256(out_csv)
    elapsed = round(time.perf_counter() - start_time, 4)

    total_rows = int(len(work))
    pos_count = int((work["sentiment_label"] == "Positif").sum())
    neg_count = int((work["sentiment_label"] == "Negatif").sum())
    neu_count = int((work["sentiment_label"] == "Netral").sum())

    reviews_with_matches = int((work["lexicon_match_status"] == "matched").sum())
    reviews_without_matches = int(
        (work["lexicon_match_status"] == "no_lexicon_match").sum()
    )
    empty_text_count = int(work["empty_text_flag"].sum())
    non_empty_count = total_rows - empty_text_count

    zero_polarity_with_matches = int(
        ((work["sentiment_score"] == 0) & (work["lexicon_match_status"] == "matched")).sum()
    )
    zero_polarity_without_matches = int(
        (
            (work["sentiment_score"] == 0)
            & (work["lexicon_match_status"] == "no_lexicon_match")
        ).sum()
    )

    def _pct(num: int, den: int) -> float:
        return round((num / den) * 100.0, 2) if den > 0 else 0.0

    report: Dict[str, Any] = {
        "input_file_name": src.name,
        "input_checksum": input_checksum,
        "lexicon_source": {
            "name": loaded_lexicon.manifest.get("lexicon_name"),
            "repo": loaded_lexicon.manifest.get("source_repo"),
            "url": loaded_lexicon.manifest.get("source_url"),
            "upstream_commit": loaded_lexicon.manifest.get("upstream_commit"),
            "positive_sha256": loaded_lexicon.manifest["files"]["positive"]["sha256"],
            "negative_sha256": loaded_lexicon.manifest["files"]["negative"]["sha256"],
            "merged_unique_entries_count": loaded_lexicon.manifest[
                "merged_unique_entries_count"
            ],
        },
        "labeling_configuration": {
            "method": "Lexicon-Based (InSet Lexicon)",
            "label_authority_note": (
                "Label merupakan label referensi evaluasi berbasis leksikon otomatis, "
                "bukan ground truth yang divalidasi anotator manusia."
            ),
            "star_rating_used": False,
            "rules": {
                "Positif": "S(d) > 0",
                "Negatif": "S(d) < 0",
                "Netral": "S(d) == 0 (termasuk ulasan tanpa kecocokan leksikon sesuai proposal)",
            },
            "negation_words": list(l_cfg.negation_words),
            "clause_boundary_words": list(l_cfg.clause_boundary_words),
            "negation_window": l_cfg.negation_window,
            "negation_window_status": "proposed_technical_default",
            "conflict_policy": l_cfg.conflict_policy,
            "conflict_policy_status": "proposed_technical_default",
        },
        "input_row_count": total_rows,
        "output_row_count": total_rows,
        "sentiment_distribution": {
            "Positif": pos_count,
            "Negatif": neg_count,
            "Netral": neu_count,
        },
        "sentiment_percentages": {
            "denominator": total_rows,
            "Positif": _pct(pos_count, total_rows),
            "Negatif": _pct(neg_count, total_rows),
            "Netral": _pct(neu_count, total_rows),
        },
        "lexicon_coverage": {
            "reviews_with_lexicon_matches": reviews_with_matches,
            "reviews_without_lexicon_matches": reviews_without_matches,
            "empty_text_count": empty_text_count,
            "non_empty_review_count": non_empty_count,
            "coverage_percentage_all_rows": _pct(reviews_with_matches, total_rows),
            "coverage_percentage_non_empty": _pct(reviews_with_matches, non_empty_count),
        },
        "zero_polarity_breakdown": {
            "total_zero_polarity_neutral": neu_count,
            "zero_polarity_with_matches": zero_polarity_with_matches,
            "zero_polarity_without_matches": zero_polarity_without_matches,
            "zero_polarity_empty_text": empty_text_count,
        },
        "negation_statistics": {
            "reviews_with_negation_adjustments": reviews_with_negation_adj,
            "total_negation_adjustments": total_negation_adj,
        },
        "processing_time_seconds": elapsed,
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
        "output_file_name": out_csv.name,
        "output_checksum": output_checksum,
        "data_quality_limitations": [
            "Label sentimen merupakan label referensi otomatis berbasis InSet Lexicon, bukan anotasi manusia.",
            "InSet Lexicon mentah memiliki entri tumpang tindih antara daftar positif dan negatif yang diselesaikan dengan kebijakan sum_weights.",
            f"Terdapat {empty_text_count} ulasan dengan teks kosong pasca-preprocessing awal (ditandai empty_text_flag=True).",
        ],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_json.replace(out_json)

    logger.info(
        "Sentiment labeling complete: %d rows (Pos=%d, Neg=%d, Neu=%d) in %.4fs",
        total_rows,
        pos_count,
        neg_count,
        neu_count,
        elapsed,
    )
    return SentimentLabelingResult(
        df=work,
        report=report,
        output_csv_path=out_csv,
        report_json_path=out_json,
        lexicon_manifest=loaded_lexicon.manifest,
    )
