"""Dataset loading and schema/integrity validation for C-Access reviews."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from src.config.logging_config import get_logger
from src.config.settings import DataConfig, get_research_config


logger = get_logger("data.loader")


class DatasetLoadError(Exception):
    """Raised when a dataset file cannot be loaded or fails schema validation."""


@dataclass(frozen=True)
class DatasetValidationSummary:
    """Read-only inspection summary of a loaded raw review dataset."""

    source_file: str
    source_sha256: str
    total_rows: int
    columns: Tuple[str, ...]
    missing_content_count: int
    empty_content_count: int
    invalid_date_count: int
    invalid_score_count: int
    earliest_date: str | None
    latest_date: str | None


def list_raw_dataset_sources(
    raw_dir: Path,
    primary_file: Path | None = None,
) -> List[Path]:
    """List available CSV datasets in raw_dir with primary_file placed first."""
    if not raw_dir.is_dir():
        return [primary_file] if primary_file is not None and primary_file.is_file() else []

    csv_files = [p for p in raw_dir.glob("*.csv") if p.is_file()]
    primary_resolved = primary_file.resolve() if primary_file is not None else None

    primary_list: List[Path] = []
    secondary_list: List[Path] = []
    for path in csv_files:
        if primary_resolved is not None and path.resolve() == primary_resolved:
            primary_list.append(path)
        else:
            secondary_list.append(path)

    secondary_list.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return primary_list + secondary_list


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _read_csv_with_encoding(file_path: Path) -> pd.DataFrame:
    """Read CSV using UTF-8 or UTF-8-SIG, raising DatasetLoadError on failure."""
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(file_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetLoadError(f"File dataset kosong: {file_path.name}") from exc
        except Exception as exc:
            raise DatasetLoadError(
                f"Gagal membaca CSV '{file_path.name}': {exc}"
            ) from exc
    raise DatasetLoadError(
        f"Encoding file '{file_path.name}' tidak valid (harus UTF-8)."
    )


def load_raw_dataset(
    file_path: Path,
    config: DataConfig | None = None,
) -> Tuple[pd.DataFrame, DatasetValidationSummary]:
    """Load and validate a raw C-Access review CSV without modifying the source file."""
    cfg = config or get_research_config().data

    if not file_path.is_file():
        raise DatasetLoadError(f"File dataset tidak ditemukan: {file_path}")
    if file_path.stat().st_size == 0:
        raise DatasetLoadError(f"File dataset kosong (0 bytes): {file_path.name}")

    df = _read_csv_with_encoding(file_path)
    if df.empty:
        raise DatasetLoadError(f"File dataset tidak memiliki baris data: {file_path.name}")

    required_cols = {cfg.text_column, cfg.score_column, cfg.date_column}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise DatasetLoadError(
            f"Kolom wajib tidak ditemukan: {', '.join(missing_cols)}. "
            f"Kolom tersedia: {', '.join(map(str, df.columns))}"
        )

    content_series = df[cfg.text_column]
    missing_content_mask = content_series.isna()
    non_null_content = content_series[~missing_content_mask].astype(str)
    empty_content_mask = non_null_content.str.strip() == ""

    parsed_dates = pd.to_datetime(df[cfg.date_column], errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())

    parsed_scores = pd.to_numeric(df[cfg.score_column], errors="coerce")
    valid_score_mask = (
        parsed_scores.notna()
        & (parsed_scores >= cfg.min_score)
        & (parsed_scores <= cfg.max_score)
        & (parsed_scores % 1 == 0)
    )
    invalid_score_count = int((~valid_score_mask).sum())

    valid_dates = parsed_dates.dropna()
    earliest = valid_dates.min().strftime("%Y-%m-%d %H:%M:%S") if not valid_dates.empty else None
    latest = valid_dates.max().strftime("%Y-%m-%d %H:%M:%S") if not valid_dates.empty else None

    sha256 = compute_file_sha256(file_path)
    summary = DatasetValidationSummary(
        source_file=file_path.name,
        source_sha256=sha256,
        total_rows=int(len(df)),
        columns=tuple(str(c) for c in df.columns),
        missing_content_count=int(missing_content_mask.sum()),
        empty_content_count=int(empty_content_mask.sum()),
        invalid_date_count=invalid_date_count,
        invalid_score_count=invalid_score_count,
        earliest_date=earliest,
        latest_date=latest,
    )
    logger.info(
        "Loaded dataset '%s': %d rows, sha256=%s",
        file_path.name,
        summary.total_rows,
        sha256[:12],
    )
    return df, summary
