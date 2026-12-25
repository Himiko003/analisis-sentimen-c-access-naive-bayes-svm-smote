"""InSet Lexicon loader, validator, and provenance manifest generator."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.config.logging_config import get_logger
from src.config.settings import AppPaths, get_app_paths
from src.data.loader import compute_file_sha256


logger = get_logger("labeling.lexicon")

INSET_SOURCE_REPO = "fajri91/InSet"
INSET_SOURCE_URL = "https://github.com/fajri91/InSet"
INSET_UPSTREAM_COMMIT = "9cb9d2971c575d64f4f0ed13c35048095f072a5b"
INSET_CITATION = (
    'Fajri Koto & Gemala Y. Rahmaningtyas, "InSet Lexicon: Evaluation of a Word List '
    'for Indonesian Sentiment Analysis in Microblogs", IEEE IALP 2017.'
)


class LexiconLoadError(Exception):
    """Raised when InSet Lexicon files are missing or invalid."""


@dataclass(frozen=True)
class InSetLexicon:
    """Loaded and validated InSet Lexicon with full provenance manifest."""

    weights: Dict[str, float]
    positive_entries: Dict[str, float]
    negative_entries: Dict[str, float]
    manifest: Dict[str, Any]


def _load_single_lexicon_file(
    file_path: Path,
    label: str,
) -> Tuple[Dict[str, float], int, int]:
    """Load and validate a single lexicon CSV (columns: word, weight)."""
    if not file_path.is_file():
        raise LexiconLoadError(f"File leksikon {label} tidak ditemukan: {file_path}")
    if file_path.stat().st_size == 0:
        raise LexiconLoadError(f"File leksikon {label} kosong: {file_path.name}")

    try:
        df = pd.read_csv(file_path, encoding="utf-8-sig")
    except Exception as exc:
        raise LexiconLoadError(
            f"Gagal membaca file leksikon {label} ({file_path.name}): {exc}"
        ) from exc

    required = {"word", "weight"}
    if not required.issubset(df.columns):
        raise LexiconLoadError(
            f"Kolom wajib ('word', 'weight') tidak ditemukan pada {file_path.name}."
        )

    if df["word"].isna().any():
        raise LexiconLoadError(f"Terdapat entri word kosong/NaN pada {file_path.name}.")

    parsed_weights = pd.to_numeric(df["weight"], errors="coerce")
    if parsed_weights.isna().any():
        bad_count = int(parsed_weights.isna().sum())
        raise LexiconLoadError(
            f"Terdapat {bad_count} bobot non-numerik pada {file_path.name}."
        )

    entries: Dict[str, float] = {}
    duplicate_count = 0
    for word_raw, weight_val in zip(df["word"], parsed_weights):
        term = str(word_raw).strip().lower()
        if not term:
            raise LexiconLoadError(f"Terdapat entri word kosong pada {file_path.name}.")
        if term in entries:
            duplicate_count += 1
            continue
        entries[term] = float(weight_val)

    return entries, int(len(df)), duplicate_count


def load_inset_lexicon(
    positive_path: Path | None = None,
    negative_path: Path | None = None,
    manifest_path: Path | None = None,
    conflict_policy: str = "sum_weights",
    write_manifest: bool = True,
    paths: AppPaths | None = None,
) -> InSetLexicon:
    """Load, validate, merge, and document provenance of official InSet Lexicon files.

    Conflict policies for terms appearing in both positive and negative files:
    - 'sum_weights' (default): net weight = positive_weight + negative_weight.
    - 'drop_conflicts': exclude overlapping terms from the merged lexicon.
    - 'positive_overwrites': prefer positive file weight.
    - 'negative_overwrites': prefer negative file weight.
    """
    valid_policies = {
        "sum_weights",
        "drop_conflicts",
        "positive_overwrites",
        "negative_overwrites",
    }
    if conflict_policy not in valid_policies:
        raise ValueError(
            f"Kebijakan konflik tidak dikenal: '{conflict_policy}'. "
            f"Pilih salah satu dari: {sorted(valid_policies)}"
        )

    app_paths = paths or get_app_paths()
    pos_file = positive_path or app_paths.positive_lexicon_file
    neg_file = negative_path or app_paths.negative_lexicon_file
    man_file = manifest_path or app_paths.lexicon_manifest_file

    pos_entries, pos_raw_rows, pos_dups = _load_single_lexicon_file(pos_file, "positif")
    neg_entries, neg_raw_rows, neg_dups = _load_single_lexicon_file(neg_file, "negatif")

    pos_sha = compute_file_sha256(pos_file)
    neg_sha = compute_file_sha256(neg_file)

    overlapping_terms = sorted(set(pos_entries.keys()) & set(neg_entries.keys()))
    sample_conflicts = [
        {
            "term": term,
            "positive_weight": pos_entries[term],
            "negative_weight": neg_entries[term],
        }
        for term in overlapping_terms[:10]
    ]

    merged: Dict[str, float] = {}
    all_terms = sorted(set(pos_entries.keys()) | set(neg_entries.keys()))
    for term in all_terms:
        in_pos = term in pos_entries
        in_neg = term in neg_entries
        if in_pos and in_neg:
            if conflict_policy == "sum_weights":
                merged[term] = float(pos_entries[term] + neg_entries[term])
            elif conflict_policy == "positive_overwrites":
                merged[term] = float(pos_entries[term])
            elif conflict_policy == "negative_overwrites":
                merged[term] = float(neg_entries[term])
            elif conflict_policy == "drop_conflicts":
                continue
        elif in_pos:
            merged[term] = float(pos_entries[term])
        else:
            merged[term] = float(neg_entries[term])

    manifest: Dict[str, Any] = {
        "lexicon_name": "InSet Lexicon (Indonesia Sentiment Lexicon)",
        "source_repo": INSET_SOURCE_REPO,
        "source_url": INSET_SOURCE_URL,
        "upstream_commit": INSET_UPSTREAM_COMMIT,
        "citation": INSET_CITATION,
        "acquisition_date": "2026-12-05",
        "custom_domain_overrides_applied": False,
        "files": {
            "positive": {
                "path": str(pos_file),
                "file_name": pos_file.name,
                "sha256": pos_sha,
                "raw_rows": pos_raw_rows,
                "unique_entries": len(pos_entries),
                "intra_file_duplicates": pos_dups,
            },
            "negative": {
                "path": str(neg_file),
                "file_name": neg_file.name,
                "sha256": neg_sha,
                "raw_rows": neg_raw_rows,
                "unique_entries": len(neg_entries),
                "intra_file_duplicates": neg_dups,
            },
        },
        "cross_file_conflicts": {
            "overlapping_entries_count": len(overlapping_terms),
            "conflict_policy": conflict_policy,
            "conflict_policy_status": "proposed_technical_default",
            "description": (
                "Entri yang muncul di file positif dan negatif digabungkan dengan "
                "menjumlahkan bobotnya (weight_pos + weight_neg) agar tetap setia "
                "pada InSet tanpa menambahkan bobot kustom."
                if conflict_policy == "sum_weights"
                else f"Kebijakan konflik yang diterapkan: {conflict_policy}."
            ),
            "sample_conflicts": sample_conflicts,
        },
        "merged_unique_entries_count": len(merged),
        "generated_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if write_manifest:
        man_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = man_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(man_file)

    logger.info(
        "Loaded InSet Lexicon: pos=%d, neg=%d, overlap=%d, merged=%d (policy=%s)",
        len(pos_entries),
        len(neg_entries),
        len(overlapping_terms),
        len(merged),
        conflict_policy,
    )
    return InSetLexicon(
        weights=merged,
        positive_entries=pos_entries,
        negative_entries=neg_entries,
        manifest=manifest,
    )
