"""Deterministic dataset selection and data lineage reporting."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config.logging_config import get_logger
from src.config.settings import AppPaths, DataConfig, get_app_paths, get_research_config
from src.data.loader import compute_file_sha256, load_raw_dataset


logger = get_logger("data.selection")


@dataclass(frozen=True)
class DatasetSelectionResult:
    """Container for validated dataset DataFrame and lineage audit report."""

    df: pd.DataFrame
    audit_report: Dict[str, Any]
    output_csv_path: Path
    audit_json_path: Path


def _atomic_write_text(target_path: Path, content: str) -> None:
    """Safely write text to a temporary file and atomically replace target."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(target_path)


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    """Safely write DataFrame to CSV via a temporary file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    tmp_path.replace(target_path)


def run_dataset_selection(
    source_path: Path | None = None,
    output_csv_path: Path | None = None,
    audit_json_path: Path | None = None,
    config: DataConfig | None = None,
    paths: AppPaths | None = None,
) -> DatasetSelectionResult:
    """Execute deterministic dataset validation, period filtering, and deduplication.

    Order of operations:
    1. Load original dataset & validate required columns.
    2. Exclude missing content (NaN).
    3. Exclude empty/whitespace-only content.
    4. Exclude invalid dates.
    5. Exclude invalid scores (outside 1..5).
    6. Filter reviews within research period (config.period_start_year to config.period_end_year inclusive).
    7. Remove exact duplicate content (keeping first occurrence in original order).
    8. Persist validated dataset and machine-readable data lineage report.
    """
    app_paths = paths or get_app_paths()
    cfg = config or get_research_config().data
    src = source_path or app_paths.raw_dataset_file
    out_csv = output_csv_path or app_paths.validated_dataset_file
    out_json = audit_json_path or app_paths.dataset_audit_file

    raw_df, load_summary = load_raw_dataset(src, config=cfg)
    work = raw_df.copy()

    # Step 2: Missing content
    missing_mask = work[cfg.text_column].isna()
    missing_count = int(missing_mask.sum())
    work = work[~missing_mask].copy()

    # Step 3: Empty / whitespace content
    work[cfg.text_column] = work[cfg.text_column].astype(str)
    empty_mask = work[cfg.text_column].str.strip() == ""
    empty_count = int(empty_mask.sum())
    work = work[~empty_mask].copy()

    # Step 4: Invalid dates
    parsed_dates = pd.to_datetime(work[cfg.date_column], errors="coerce")
    invalid_date_mask = parsed_dates.isna()
    invalid_date_count = int(invalid_date_mask.sum())
    work = work[~invalid_date_mask].copy()
    parsed_dates = parsed_dates[~invalid_date_mask]

    # Step 5: Invalid scores (metadata validation; scores are never used as labels)
    parsed_scores = pd.to_numeric(work[cfg.score_column], errors="coerce")
    valid_score_mask = (
        parsed_scores.notna()
        & (parsed_scores >= cfg.min_score)
        & (parsed_scores <= cfg.max_score)
        & (parsed_scores % 1 == 0)
    )
    invalid_score_count = int((~valid_score_mask).sum())
    work = work[valid_score_mask].copy()
    parsed_dates = parsed_dates[valid_score_mask]
    work[cfg.score_column] = parsed_scores[valid_score_mask].astype(int)

    # Step 6: Research period filtering (2024-01-01 00:00:00 to 2026-12-31 23:59:59)
    period_start = pd.Timestamp(year=cfg.period_start_year, month=1, day=1, hour=0, minute=0, second=0)
    period_end = pd.Timestamp(year=cfg.period_end_year, month=12, day=31, hour=23, minute=59, second=59)
    in_period_mask = (parsed_dates >= period_start) & (parsed_dates <= period_end)
    out_of_period_count = int((~in_period_mask).sum())
    work = work[in_period_mask].copy()
    parsed_dates = parsed_dates[in_period_mask]

    # Step 7: Exact duplicate content removal (deterministic: keep first in original order)
    dup_mask = work[cfg.text_column].duplicated(keep="first")
    duplicate_count = int(dup_mask.sum())
    work = work[~dup_mask].copy()
    parsed_dates = parsed_dates[~dup_mask]

    # Preserve original review metadata columns in clean order and reset index
    ordered_cols = [cfg.text_column, cfg.score_column, cfg.date_column]
    extra_cols = [c for c in work.columns if c not in ordered_cols]
    work = work[ordered_cols + extra_cols].reset_index(drop=True)

    _atomic_write_csv(work, out_csv)
    output_checksum = compute_file_sha256(out_csv)

    yearly_dist = {
        str(int(year)): int(count)
        for year, count in parsed_dates.dt.year.value_counts().sort_index().items()
    }
    rating_dist = {
        str(int(score)): int(count)
        for score, count in work[cfg.score_column].value_counts().sort_index().items()
    }

    earliest_valid = (
        parsed_dates.min().strftime("%Y-%m-%d %H:%M:%S")
        if not parsed_dates.empty
        else None
    )
    latest_valid = (
        parsed_dates.max().strftime("%Y-%m-%d %H:%M:%S")
        if not parsed_dates.empty
        else None
    )

    total_removed = (
        missing_count
        + empty_count
        + invalid_date_count
        + invalid_score_count
        + out_of_period_count
        + duplicate_count
    )
    final_row_count = int(len(work))
    reconciliation_valid = (load_summary.total_rows - total_removed) == final_row_count

    audit_report: Dict[str, Any] = {
        "source_file_name": src.name,
        "source_checksum": load_summary.source_sha256,
        "research_period": f"{cfg.period_start_year}-01-01 to {cfg.period_end_year}-12-31",
        "original_row_count": load_summary.total_rows,
        "missing_content_count": missing_count,
        "empty_content_count": empty_count,
        "invalid_date_count": invalid_date_count,
        "invalid_score_count": invalid_score_count,
        "out_of_period_count": out_of_period_count,
        "duplicate_count": duplicate_count,
        "final_row_count": final_row_count,
        "reconciliation_valid": reconciliation_valid,
        "earliest_valid_review_date": earliest_valid,
        "latest_valid_review_date": latest_valid,
        "yearly_distribution": yearly_dist,
        "rating_distribution": rating_dist,
        "duplicate_retention_policy": cfg.duplicate_retention_policy,
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
        "output_file_name": out_csv.name,
        "output_checksum": output_checksum,
    }

    _atomic_write_text(out_json, json.dumps(audit_report, indent=2, ensure_ascii=False))
    logger.info(
        "Dataset selection complete: %d -> %d rows (removed=%d, reconciled=%s)",
        load_summary.total_rows,
        final_row_count,
        total_removed,
        reconciliation_valid,
    )
    return DatasetSelectionResult(
        df=work,
        audit_report=audit_report,
        output_csv_path=out_csv,
        audit_json_path=out_json,
    )
