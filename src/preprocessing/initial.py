"""Initial text preprocessing module (Phase 2).

Prepares review text for subsequent lexicon-based sentiment labeling without
performing stopword removal, stemming, or sentiment labeling.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.config.logging_config import get_logger
from src.config.settings import AppPaths, DataConfig, get_app_paths, get_research_config
from src.data.loader import compute_file_sha256


logger = get_logger("preprocessing.initial")

_URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"@\w+")
_NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True)
class SlangDictionaryStatus:
    """Metadata describing availability and integrity of the slang dictionary."""

    available: bool
    applied: bool
    path: str
    entries_count: int
    sha256: str | None
    message: str


@dataclass(frozen=True)
class InitialPreprocessingResult:
    """Container for initial preprocessing DataFrame and audit report."""

    df: pd.DataFrame
    report: Dict[str, Any]
    output_csv_path: Path
    report_json_path: Path


def clean_text(text: str) -> str:
    """Conservatively clean text by removing URLs, mentions, digits, symbols, and extra spaces."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    cleaned = _URL_PATTERN.sub(" ", text)
    cleaned = _MENTION_PATTERN.sub(" ", cleaned)
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def case_fold(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()


def tokenize_text(text: str) -> List[str]:
    """Deterministically split text on whitespace into word tokens."""
    if not text:
        return []
    return text.split()


def serialize_tokens(tokens: List[str]) -> str:
    """Deterministically serialize token list to JSON string for CSV storage."""
    return json.dumps(tokens, ensure_ascii=False)


def load_slang_dictionary(
    dict_path: Path | None = None,
) -> Tuple[Dict[str, str], SlangDictionaryStatus]:
    """Load verified slang normalization dictionary if available."""
    target = dict_path or get_app_paths().slang_dict_file
    if not target.is_file():
        status = SlangDictionaryStatus(
            available=False,
            applied=False,
            path=str(target),
            entries_count=0,
            sha256=None,
            message="Kamus normalisasi kata tidak baku tidak ditemukan; normalisasi tidak diterapkan.",
        )
        return {}, status

    try:
        df_dict = pd.read_csv(target, encoding="utf-8-sig")
    except Exception as exc:
        status = SlangDictionaryStatus(
            available=False,
            applied=False,
            path=str(target),
            entries_count=0,
            sha256=None,
            message=f"Gagal membaca kamus normalisasi ({exc}); normalisasi tidak diterapkan.",
        )
        return {}, status

    if not {"slang", "standard"}.issubset(df_dict.columns):
        status = SlangDictionaryStatus(
            available=False,
            applied=False,
            path=str(target),
            entries_count=0,
            sha256=None,
            message="Format kamus normalisasi tidak valid (butuh kolom slang, standard).",
        )
        return {}, status

    mapping: Dict[str, str] = {}
    for _, row in df_dict.dropna(subset=["slang", "standard"]).iterrows():
        key = str(row["slang"]).strip().lower()
        val = str(row["standard"]).strip().lower()
        if key and val:
            mapping[key] = val

    sha256 = compute_file_sha256(target)
    status = SlangDictionaryStatus(
        available=len(mapping) > 0,
        applied=len(mapping) > 0,
        path=str(target),
        entries_count=len(mapping),
        sha256=sha256,
        message=f"Kamus normalisasi tersedia ({len(mapping)} entri terverifikasi).",
    )
    return mapping, status


def normalize_tokens(
    tokens: List[str],
    slang_map: Dict[str, str],
) -> Tuple[str, int]:
    """Normalize tokens using slang_map, returning normalized text and replacement count."""
    if not tokens:
        return "", 0
    if not slang_map:
        return " ".join(tokens), 0

    normalized_parts: List[str] = []
    replaced_count = 0
    for token in tokens:
        replacement = slang_map.get(token)
        if replacement is not None and replacement != token:
            normalized_parts.append(replacement)
            replaced_count += 1
        else:
            normalized_parts.append(token)
    return _WHITESPACE_PATTERN.sub(" ", " ".join(normalized_parts)).strip(), replaced_count


def run_initial_preprocessing(
    input_csv_path: Path | None = None,
    output_csv_path: Path | None = None,
    report_json_path: Path | None = None,
    slang_dict_path: Path | None = None,
    config: DataConfig | None = None,
    paths: AppPaths | None = None,
) -> InitialPreprocessingResult:
    """Run Phase 2 initial preprocessing on validated dataset and save artifacts."""
    start_time = time.perf_counter()
    app_paths = paths or get_app_paths()
    cfg = config or get_research_config().data

    src = input_csv_path or app_paths.validated_dataset_file
    out_csv = output_csv_path or app_paths.initial_preprocessed_file
    out_json = report_json_path or app_paths.initial_preprocessing_report_file
    dict_file = slang_dict_path or app_paths.slang_dict_file

    if not src.is_file():
        raise FileNotFoundError(f"Dataset tervalidasi tidak ditemukan: {src}")

    df = pd.read_csv(src, encoding="utf-8")
    if cfg.text_column not in df.columns:
        raise ValueError(f"Kolom '{cfg.text_column}' tidak ditemukan pada {src.name}")

    input_checksum = compute_file_sha256(src)
    slang_map, dict_status = load_slang_dictionary(dict_file)

    work = df.copy()
    original_texts = work[cfg.text_column].fillna("").astype(str)
    empty_before_count = int((original_texts.str.strip() == "").sum())

    cleaned_list: List[str] = []
    casefolded_list: List[str] = []
    serialized_tokens_list: List[str] = []
    normalized_list: List[str] = []
    total_normalized_terms = 0

    for raw_text in original_texts:
        cleaned = clean_text(raw_text)
        folded = case_fold(cleaned)
        tokens = tokenize_text(folded)
        norm_text, replaced = normalize_tokens(tokens, slang_map)

        cleaned_list.append(cleaned)
        casefolded_list.append(folded)
        serialized_tokens_list.append(serialize_tokens(tokens))
        normalized_list.append(norm_text)
        total_normalized_terms += replaced

    work["cleaned_text"] = cleaned_list
    work["casefolded_text"] = casefolded_list
    work["tokens"] = serialized_tokens_list
    work["normalized_text"] = normalized_list

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_suffix(".csv.tmp")
    work.to_csv(tmp_csv, index=False, encoding="utf-8")
    tmp_csv.replace(out_csv)

    output_checksum = compute_file_sha256(out_csv)
    elapsed = round(time.perf_counter() - start_time, 4)

    empty_after_count = int((work["normalized_text"].astype(str).str.strip() == "").sum())
    changed_by_cleaning = int((original_texts != work["cleaned_text"]).sum())
    changed_by_casefolding = int((work["cleaned_text"] != work["casefolded_text"]).sum())
    changed_by_normalization = int((work["casefolded_text"] != work["normalized_text"]).sum())

    report: Dict[str, Any] = {
        "input_file_name": src.name,
        "input_row_count": int(len(work)),
        "output_row_count": int(len(work)),
        "empty_before_count": empty_before_count,
        "empty_after_count": empty_after_count,
        "changed_by_cleaning": changed_by_cleaning,
        "changed_by_casefolding": changed_by_casefolding,
        "changed_by_normalization": changed_by_normalization,
        "normalized_terms_count": int(total_normalized_terms),
        "normalization_dictionary": {
            "available": dict_status.available,
            "applied": dict_status.applied,
            "path": dict_status.path,
            "entries_count": dict_status.entries_count,
            "sha256": dict_status.sha256,
            "message": dict_status.message,
        },
        "preprocessing_config": {
            "steps": [
                "clean_text (remove URLs, mentions, digits, punctuation, extra whitespace)",
                "case_fold (lowercase)",
                "tokenize_text (whitespace split -> JSON list)",
                "normalize_tokens (slang_dict mapping)"
                if dict_status.applied
                else "normalize_tokens (SKIPPED - dictionary unavailable)",
            ],
            "stopword_removal": False,
            "stemming": False,
            "sentiment_labeling": False,
            "token_serialization": "json_array",
        },
        "processing_time_seconds": elapsed,
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
        "input_checksum": input_checksum,
        "output_checksum": output_checksum,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_json.replace(out_json)

    logger.info(
        "Initial preprocessing complete: %d rows in %.4fs (normalized_terms=%d, empty_after=%d)",
        len(work),
        elapsed,
        total_normalized_terms,
        empty_after_count,
    )
    return InitialPreprocessingResult(
        df=work,
        report=report,
        output_csv_path=out_csv,
        report_json_path=out_json,
    )
