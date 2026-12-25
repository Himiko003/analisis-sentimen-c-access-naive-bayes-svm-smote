"""SMOTE oversampling applied exclusively to training TF-IDF features (Phase 4)."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict

from imblearn.over_sampling import SMOTE
import pandas as pd
from scipy.sparse import csr_matrix

from src.config.logging_config import get_logger
from src.config.settings import AppPaths, LABEL_ORDER, ProposedModelConfig, get_app_paths, get_research_config


logger = get_logger("features.resampling")


@dataclass(frozen=True)
class SmoteResult:
    """Container for SMOTE-resampled training features/labels and audit report."""

    X_train_resampled: csr_matrix
    y_train_resampled: pd.Series
    report: Dict[str, Any]
    report_json_path: Path


def _ordered_counts(labels: pd.Series) -> Dict[str, int]:
    vc = labels.value_counts().to_dict()
    return {lbl: int(vc.get(lbl, 0)) for lbl in LABEL_ORDER}


def apply_smote_to_training(
    X_train_tfidf: csr_matrix,
    y_train: pd.Series,
    model_config: ProposedModelConfig | None = None,
    report_json_path: Path | None = None,
    paths: AppPaths | None = None,
) -> SmoteResult:
    """Apply SMOTE exclusively on training TF-IDF matrix and training labels."""
    start_time = time.perf_counter()
    app_paths = paths or get_app_paths()
    m_cfg = model_config or get_research_config().proposed
    out_json = report_json_path or app_paths.smote_report_file

    if X_train_tfidf.shape[0] != len(y_train):
        raise ValueError("Jumlah baris X_train_tfidf dan y_train tidak sama.")

    dist_before = _ordered_counts(y_train)
    min_class_count = min(dist_before.values())
    if min_class_count <= m_cfg.smote_k_neighbors:
        raise ValueError(
            f"SMOTE tidak dapat dijalankan: jumlah sampel kelas minoritas ({min_class_count}) "
            f"harus lebih besar dari k_neighbors ({m_cfg.smote_k_neighbors})."
        )

    smote = SMOTE(
        random_state=m_cfg.random_state,
        k_neighbors=m_cfg.smote_k_neighbors,
        sampling_strategy=m_cfg.smote_sampling_strategy,
    )
    X_res, y_res_arr = smote.fit_resample(X_train_tfidf, y_train.to_numpy())
    y_res = pd.Series(y_res_arr, name="sentiment_label")
    dist_after = _ordered_counts(y_res)

    synthetic_per_class = {
        lbl: int(dist_after[lbl] - dist_before[lbl]) for lbl in LABEL_ORDER
    }
    total_synthetic = int(sum(synthetic_per_class.values()))
    elapsed = round(time.perf_counter() - start_time, 4)

    report: Dict[str, Any] = {
        "applied_exclusively_to": "training_tfidf_features",
        "test_data_untouched": True,
        "smote_configuration": {
            "sampling_strategy": m_cfg.smote_sampling_strategy,
            "k_neighbors": m_cfg.smote_k_neighbors,
            "random_state": m_cfg.random_state,
            "status": "proposed_baseline_defaults",
        },
        "train_shape_before": [int(X_train_tfidf.shape[0]), int(X_train_tfidf.shape[1])],
        "train_shape_after": [int(X_res.shape[0]), int(X_res.shape[1])],
        "distribution_before": dist_before,
        "distribution_after": dist_after,
        "synthetic_samples_per_class": synthetic_per_class,
        "total_synthetic_samples": total_synthetic,
        "processing_time_seconds": elapsed,
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_json.replace(out_json)

    logger.info(
        "SMOTE complete: %d -> %d training samples (+%d synthetic) in %.4fs",
        X_train_tfidf.shape[0],
        X_res.shape[0],
        total_synthetic,
        elapsed,
    )
    return SmoteResult(
        X_train_resampled=X_res,
        y_train_resampled=y_res,
        report=report,
        report_json_path=out_json,
    )
