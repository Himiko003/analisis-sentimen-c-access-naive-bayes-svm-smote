"""TF-IDF feature extraction fitted exclusively on training text (Phase 4)."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config.logging_config import get_logger
from src.config.settings import AppPaths, ProposedModelConfig, get_app_paths, get_research_config
from src.data.loader import compute_file_sha256


logger = get_logger("features.tfidf")


@dataclass(frozen=True)
class TfidfResult:
    """Container for fitted TF-IDF vectorizer, sparse feature matrices, and metadata."""

    vectorizer: TfidfVectorizer
    X_train: csr_matrix
    X_test: csr_matrix
    metadata: Dict[str, Any]
    vectorizer_path: Path
    metadata_json_path: Path


def extract_tfidf_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "final_text",
    model_config: ProposedModelConfig | None = None,
    vectorizer_path: Path | None = None,
    metadata_json_path: Path | None = None,
    paths: AppPaths | None = None,
) -> TfidfResult:
    """Fit TfidfVectorizer exclusively on train_df[text_col] and transform train & test."""
    start_time = time.perf_counter()
    app_paths = paths or get_app_paths()
    m_cfg = model_config or get_research_config().proposed
    vec_path = vectorizer_path or app_paths.tfidf_vectorizer_file
    meta_path = metadata_json_path or app_paths.tfidf_metadata_file

    if text_col not in train_df.columns or text_col not in test_df.columns:
        raise ValueError(f"Kolom fitur '{text_col}' harus tersedia pada train dan test DataFrame.")

    # Use ONLY final_text strings — never score, date, sentiment_score, or labels
    train_texts: List[str] = train_df[text_col].fillna("").astype(str).tolist()
    test_texts: List[str] = test_df[text_col].fillna("").astype(str).tolist()

    vectorizer = TfidfVectorizer(
        ngram_range=m_cfg.tfidf_ngram_range,
        max_features=m_cfg.tfidf_max_features,
        min_df=m_cfg.tfidf_min_df,
        sublinear_tf=m_cfg.tfidf_sublinear_tf,
        token_pattern=r"(?u)\b\w+\b",
    )

    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    vocab_size = int(len(vectorizer.vocabulary_))
    feature_names = vectorizer.get_feature_names_out().tolist()

    train_nnz = int(X_train.nnz)
    test_nnz = int(X_test.nnz)
    train_total_cells = int(X_train.shape[0] * X_train.shape[1]) if X_train.shape[1] > 0 else 1
    test_total_cells = int(X_test.shape[0] * X_test.shape[1]) if X_test.shape[1] > 0 else 1

    train_row_sums = np.asarray(X_train.sum(axis=1)).ravel()
    test_row_sums = np.asarray(X_test.sum(axis=1)).ravel()
    train_zero_vectors = int((train_row_sums == 0).sum())
    test_zero_vectors = int((test_row_sums == 0).sum())

    # Sample top TF-IDF weights from the first non-empty training review
    sample_weights: List[Dict[str, Any]] = []
    if X_train.shape[0] > 0:
        row0 = X_train[0]
        for col_idx, val in sorted(zip(row0.indices, row0.data), key=lambda x: -x[1])[:10]:
            sample_weights.append({"term": feature_names[int(col_idx)], "tfidf_weight": round(float(val), 6)})

    vec_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_vec = vec_path.with_suffix(".joblib.tmp")
    joblib.dump(vectorizer, tmp_vec)
    tmp_vec.replace(vec_path)
    vec_sha = compute_file_sha256(vec_path)

    elapsed = round(time.perf_counter() - start_time, 4)
    metadata: Dict[str, Any] = {
        "feature_column_used": text_col,
        "fitted_exclusively_on": "train_dataset",
        "tfidf_configuration": {
            "ngram_range": list(m_cfg.tfidf_ngram_range),
            "max_features": m_cfg.tfidf_max_features,
            "min_df": m_cfg.tfidf_min_df,
            "sublinear_tf": m_cfg.tfidf_sublinear_tf,
            "token_pattern": r"(?u)\b\w+\b",
            "status": "proposed_baseline_defaults",
        },
        "train_matrix_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
        "test_matrix_shape": [int(X_test.shape[0]), int(X_test.shape[1])],
        "vocabulary_size": vocab_size,
        "train_non_zero_entries": train_nnz,
        "test_non_zero_entries": test_nnz,
        "train_sparse_density": round(train_nnz / train_total_cells, 6),
        "test_sparse_density": round(test_nnz / test_total_cells, 6),
        "train_all_zero_vectors": train_zero_vectors,
        "test_all_zero_vectors": test_zero_vectors,
        "sample_feature_names": feature_names[:25],
        "sample_first_train_review_weights": sample_weights,
        "vectorizer_file_name": vec_path.name,
        "vectorizer_checksum": vec_sha,
        "processing_time_seconds": elapsed,
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_meta.replace(meta_path)

    logger.info(
        "TF-IDF complete: train=%s, test=%s, vocab=%d in %.4fs",
        tuple(X_train.shape),
        tuple(X_test.shape),
        vocab_size,
        elapsed,
    )
    return TfidfResult(
        vectorizer=vectorizer,
        X_train=X_train,
        X_test=X_test,
        metadata=metadata,
        vectorizer_path=vec_path,
        metadata_json_path=meta_path,
    )
