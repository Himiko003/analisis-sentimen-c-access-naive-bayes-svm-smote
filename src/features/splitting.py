"""Stratified 80:20 train-test splitting and split manifest persistence (Phase 4)."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config.logging_config import get_logger
from src.config.settings import (
    AppPaths,
    DataConfig,
    LABEL_ORDER,
    ProposedModelConfig,
    get_app_paths,
    get_research_config,
)
from src.data.loader import compute_file_sha256


logger = get_logger("features.splitting")


@dataclass(frozen=True)
class SplitResult:
    """Container for stratified train/test DataFrames and split manifest."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    manifest: Dict[str, Any]
    train_csv_path: Path
    test_csv_path: Path
    manifest_json_path: Path


def _ordered_counts(series: pd.Series) -> Dict[str, int]:
    vc = series.value_counts().to_dict()
    return {lbl: int(vc.get(lbl, 0)) for lbl in LABEL_ORDER}


def split_modeling_dataset(
    modeling_csv_path: Path | None = None,
    train_csv_path: Path | None = None,
    test_csv_path: Path | None = None,
    manifest_json_path: Path | None = None,
    data_config: DataConfig | None = None,
    model_config: ProposedModelConfig | None = None,
    paths: AppPaths | None = None,
) -> SplitResult:
    """Perform reproducible stratified 80:20 train-test split on modeling_dataset.csv."""
    start_time = time.perf_counter()
    app_paths = paths or get_app_paths()
    res_cfg = get_research_config()
    d_cfg = data_config or res_cfg.data
    m_cfg = model_config or res_cfg.proposed

    src = modeling_csv_path or app_paths.modeling_dataset_file
    out_train = train_csv_path or app_paths.train_dataset_file
    out_test = test_csv_path or app_paths.test_dataset_file
    out_manifest = manifest_json_path or app_paths.split_manifest_file

    if not src.is_file():
        raise FileNotFoundError(f"Dataset pemodelan tidak ditemukan: {src}")

    df = pd.read_csv(src, encoding="utf-8")
    if "review_id" not in df.columns:
        df.insert(0, "review_id", [int(i) for i in range(len(df))])

    input_checksum = compute_file_sha256(src)
    train_df, test_df = train_test_split(
        df,
        test_size=d_cfg.test_size,
        random_state=m_cfg.random_state,
        stratify=df["sentiment_label"] if d_cfg.stratify else None,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Strict integrity assertions
    train_ids = set(int(x) for x in train_df["review_id"])
    test_ids = set(int(x) for x in test_df["review_id"])
    if train_ids & test_ids:
        raise RuntimeError("Data leakage terdeteksi: review_id tumpang tindih antara train dan test.")

    train_contents = set(train_df["content"].astype(str))
    test_contents = set(test_df["content"].astype(str))
    content_overlap = len(train_contents & test_contents)
    if content_overlap > 0:
        raise RuntimeError(
            f"Data leakage terdeteksi: {content_overlap} content asli muncul di train dan test."
        )

    for subset_name, subset_df in (("train", train_df), ("test", test_df)):
        present_classes = set(subset_df["sentiment_label"].unique())
        missing_classes = set(LABEL_ORDER) - present_classes
        if missing_classes:
            raise RuntimeError(
                f"Kelas {sorted(missing_classes)} tidak terwakili pada subset {subset_name}."
            )

    # Audit identical final_text values across train and test (informational, not dropped)
    train_final_texts = set(train_df["final_text"].astype(str))
    test_final_series = test_df["final_text"].astype(str)
    identical_final_text_in_test_count = int(test_final_series.isin(train_final_texts).sum())
    identical_unique_final_texts = sorted(train_final_texts & set(test_final_series))

    out_train.parent.mkdir(parents=True, exist_ok=True)
    tmp_tr = out_train.with_suffix(".csv.tmp")
    train_df.to_csv(tmp_tr, index=False, encoding="utf-8")
    tmp_tr.replace(out_train)

    out_test.parent.mkdir(parents=True, exist_ok=True)
    tmp_te = out_test.with_suffix(".csv.tmp")
    test_df.to_csv(tmp_te, index=False, encoding="utf-8")
    tmp_te.replace(out_test)

    train_sha = compute_file_sha256(out_train)
    test_sha = compute_file_sha256(out_test)
    elapsed = round(time.perf_counter() - start_time, 4)

    manifest: Dict[str, Any] = {
        "input_file_name": src.name,
        "input_checksum": input_checksum,
        "train_file_name": out_train.name,
        "train_checksum": train_sha,
        "test_file_name": out_test.name,
        "test_checksum": test_sha,
        "split_ratio": {"train": d_cfg.train_size, "test": d_cfg.test_size},
        "stratified": d_cfg.stratify,
        "random_state": m_cfg.random_state,
        "random_state_status": "proposed_default",
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_class_distribution": _ordered_counts(train_df["sentiment_label"]),
        "test_class_distribution": _ordered_counts(test_df["sentiment_label"]),
        "overlapping_review_ids": 0,
        "overlapping_original_content": content_overlap,
        "final_text_cross_subset_audit": {
            "test_rows_sharing_final_text_with_train": identical_final_text_in_test_count,
            "unique_shared_final_texts_count": len(identical_unique_final_texts),
            "sample_shared_final_texts": identical_unique_final_texts[:10],
            "note": (
                "Kemunculan final_text identik lintas train/test berasal dari ulasan berbeda "
                "dengan content asli unik yang menyusut menjadi token identik setelah "
                "stopword removal dan stemming."
            ),
        },
        "train_review_ids": [int(x) for x in train_df["review_id"].tolist()],
        "test_review_ids": [int(x) for x in test_df["review_id"].tolist()],
        "processing_time_seconds": elapsed,
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_man = out_manifest.with_suffix(".json.tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_man.replace(out_manifest)

    logger.info(
        "Stratified split complete: train=%d, test=%d in %.4fs (shared final_text in test=%d)",
        len(train_df),
        len(test_df),
        elapsed,
        identical_final_text_in_test_count,
    )
    return SplitResult(
        train_df=train_df,
        test_df=test_df,
        manifest=manifest,
        train_csv_path=out_train,
        test_csv_path=out_test,
        manifest_json_path=out_manifest,
    )
