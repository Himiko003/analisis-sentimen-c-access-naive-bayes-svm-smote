"""Modeling dataset eligibility filtering and empty-text exclusion audit (Phase 4)."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config.logging_config import get_logger
from src.config.settings import AppPaths, LABEL_ORDER, get_app_paths
from src.data.loader import compute_file_sha256


logger = get_logger("features.eligibility")


@dataclass(frozen=True)
class ModelingEligibilityResult:
    """Container for modeling-eligible dataset and audit report."""

    df: pd.DataFrame
    audit_report: Dict[str, Any]
    output_csv_path: Path
    audit_json_path: Path


def _ordered_counts(series: pd.Series) -> Dict[str, int]:
    vc = series.value_counts().to_dict()
    return {lbl: int(vc.get(lbl, 0)) for lbl in LABEL_ORDER}


def prepare_modeling_dataset(
    input_csv_path: Path | None = None,
    output_csv_path: Path | None = None,
    audit_json_path: Path | None = None,
    paths: AppPaths | None = None,
) -> ModelingEligibilityResult:
    """Exclude missing/empty final_text rows from modeling while preserving Phase 3 artifacts.

    Non-empty reviews without InSet Lexicon matches remain included as Netral.
    """
    app_paths = paths or get_app_paths()
    src = input_csv_path or app_paths.final_preprocessed_file
    out_csv = output_csv_path or app_paths.modeling_dataset_file
    out_json = audit_json_path or app_paths.modeling_data_audit_file

    if not src.is_file():
        raise FileNotFoundError(f"Dataset final_preprocessed tidak ditemukan: {src}")

    df = pd.read_csv(src, encoding="utf-8")
    required = {"content", "score", "date", "final_text", "sentiment_label", "sentiment_score"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan pada {src.name}: {', '.join(missing_cols)}")

    input_checksum = compute_file_sha256(src)
    work = df.copy()
    if "review_id" not in work.columns:
        work.insert(0, "review_id", [int(i) for i in range(len(work))])

    final_series = work["final_text"]
    is_empty = final_series.isna() | (final_series.astype(str).str.strip() == "")

    dist_before = _ordered_counts(work["sentiment_label"])
    excluded_df = work[is_empty].copy()
    eligible_df = work[~is_empty].reset_index(drop=True)
    dist_after = _ordered_counts(eligible_df["sentiment_label"])

    excluded_records: List[Dict[str, Any]] = []
    for _, row in excluded_df.iterrows():
        norm_val = "" if pd.isna(row.get("normalized_text")) else str(row.get("normalized_text")).strip()
        reason = (
            "empty_after_initial_cleaning"
            if norm_val == ""
            else "empty_after_nltk_stopwords_and_stemming"
        )
        excluded_records.append(
            {
                "review_id": int(row["review_id"]),
                "content": str(row["content"]),
                "sentiment_label": str(row["sentiment_label"]),
                "sentiment_score": float(row["sentiment_score"]),
                "exclusion_reason": reason,
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_suffix(".csv.tmp")
    eligible_df.to_csv(tmp_csv, index=False, encoding="utf-8")
    tmp_csv.replace(out_csv)
    output_checksum = compute_file_sha256(out_csv)

    audit_report: Dict[str, Any] = {
        "input_file_name": src.name,
        "input_checksum": input_checksum,
        "output_file_name": out_csv.name,
        "output_checksum": output_checksum,
        "total_input_rows": int(len(work)),
        "excluded_empty_final_text_count": int(len(excluded_df)),
        "eligible_modeling_rows": int(len(eligible_df)),
        "reconciliation_valid": (len(work) - len(excluded_df)) == len(eligible_df),
        "sentiment_distribution_before_exclusion": dist_before,
        "sentiment_distribution_after_exclusion": dist_after,
        "non_empty_no_lexicon_match_retained": int(
            (eligible_df.get("lexicon_match_status", pd.Series(dtype=str)) == "no_lexicon_match").sum()
        ),
        "excluded_records": excluded_records,
        "policy_note": (
            "Kebijakan teknis kualitas data: ulasan dengan final_text kosong dikecualikan "
            "hanya dari dataset pemodelan sebelum splitting karena tidak memiliki token fitur "
            "untuk TF-IDF. Ulasan non-kosong tanpa kecocokan leksikon tetap disertakan sebagai Netral."
        ),
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_json.replace(out_json)

    logger.info(
        "Modeling dataset prepared: %d -> %d rows (excluded=%d empty final_text)",
        len(work),
        len(eligible_df),
        len(excluded_df),
    )
    return ModelingEligibilityResult(
        df=eligible_df,
        audit_report=audit_report,
        output_csv_path=out_csv,
        audit_json_path=out_json,
    )
