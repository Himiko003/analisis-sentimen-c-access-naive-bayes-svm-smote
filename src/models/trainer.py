"""Four-scenario model training and experiment orchestration service (Phase 4)."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

import joblib
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

from src.config.logging_config import get_logger
from src.config.settings import (
    AppPaths,
    DataConfig,
    LABEL_ORDER,
    ProposedModelConfig,
    SCENARIO_DEFINITIONS,
    get_app_paths,
    get_research_config,
)
from src.data.loader import compute_file_sha256
from src.evaluation.metrics import build_experimental_comparison, evaluate_scenario
from src.features.eligibility import prepare_modeling_dataset
from src.features.resampling import apply_smote_to_training
from src.features.splitting import split_modeling_dataset
from src.features.tfidf import extract_tfidf_features


logger = get_logger("models.trainer")

PIPELINE_STAGE_NAMES: tuple[str, ...] = (
    "Validasi dataset",
    "Pembagian data latih dan data uji",
    "Pembobotan TF-IDF",
    "Training Naive Bayes tanpa SMOTE",
    "Penerapan SMOTE pada data latih",
    "Training Naive Bayes dengan SMOTE",
    "Training SVM tanpa SMOTE",
    "Training SVM dengan SMOTE",
    "Prediksi data uji",
    "Evaluasi model",
    "Penyimpanan hasil eksperimen",
)


@dataclass(frozen=True)
class ProgressEvent:
    """Real backend execution progress event."""

    stage_index: int
    total_stages: int
    stage_name: str
    status: str  # "Menunggu", "Sedang diproses", "Selesai", "Gagal"
    elapsed_seconds: float
    detail: str = ""


@dataclass(frozen=True)
class ExperimentRunResult:
    """Complete result container for an executed four-scenario experiment."""

    run_id: str
    run_dir: Path
    summary: Dict[str, Any]
    comparison: Dict[str, Any]
    scenario_results: Dict[str, Dict[str, Any]]
    config_snapshot: Dict[str, Any]


def _get_pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)


def _create_classifier(algorithm: str, m_cfg: ProposedModelConfig):
    """Instantiate baseline classifier with identical configuration across paired scenarios."""
    if algorithm == "Naive Bayes":
        return MultinomialNB(alpha=m_cfg.naive_bayes_alpha)
    if algorithm == "SVM":
        return SVC(
            kernel=m_cfg.svm_kernel,
            C=m_cfg.svm_c,
            random_state=m_cfg.random_state,
        )
    raise ValueError(f"Algoritma tidak dikenal: {algorithm}")


def run_all_experiments(
    input_csv_path: Path | None = None,
    data_config: DataConfig | None = None,
    model_config: ProposedModelConfig | None = None,
    paths: AppPaths | None = None,
    progress_callback: Optional[Callable[[ProgressEvent], None]] = None,
) -> ExperimentRunResult:
    """Execute the complete Phase 4 pipeline and persist validated artifacts.

    Preserves previous successful runs inside artifacts/runs/<run_id>/ and
    updates primary artifact paths only after all scenarios pass validation.
    """
    total_start = time.perf_counter()
    app_paths = paths or get_app_paths()
    app_paths.ensure_directories()
    res_cfg = get_research_config()
    d_cfg = data_config or res_cfg.data
    m_cfg = model_config or res_cfg.proposed

    src_final = input_csv_path or app_paths.final_preprocessed_file
    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = app_paths.experiment_runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    total_stages = len(PIPELINE_STAGE_NAMES)

    def _emit(idx: int, status: str, detail: str = "") -> None:
        if progress_callback is not None:
            progress_callback(
                ProgressEvent(
                    stage_index=idx,
                    total_stages=total_stages,
                    stage_name=PIPELINE_STAGE_NAMES[idx - 1],
                    status=status,
                    elapsed_seconds=round(time.perf_counter() - total_start, 3),
                    detail=detail,
                )
            )

    current_stage = 1
    try:
        # Stage 1: Validasi dataset & modeling eligibility
        _emit(1, "Sedang diproses", "Memvalidasi final_preprocessed_dataset.csv dan kelayakan modeling...")
        eligibility = prepare_modeling_dataset(
            input_csv_path=src_final,
            output_csv_path=run_dir / "modeling_dataset.csv",
            audit_json_path=run_dir / "modeling_data_audit.json",
            paths=app_paths,
        )
        _emit(
            1,
            "Selesai",
            f"{eligibility.audit_report['eligible_modeling_rows']:,} ulasan layak modeling "
            f"({eligibility.audit_report['excluded_empty_final_text_count']} teks kosong dikecualikan).",
        )

        # Stage 2: Stratified train-test split (80:20)
        current_stage = 2
        _emit(2, "Sedang diproses", "Melakukan stratified train-test split 80:20...")
        split_res = split_modeling_dataset(
            modeling_csv_path=run_dir / "modeling_dataset.csv",
            train_csv_path=run_dir / "train_dataset.csv",
            test_csv_path=run_dir / "test_dataset.csv",
            manifest_json_path=run_dir / "split_manifest.json",
            data_config=d_cfg,
            model_config=m_cfg,
            paths=app_paths,
        )
        _emit(
            2,
            "Selesai",
            f"Train: {len(split_res.train_df):,} | Test: {len(split_res.test_df):,}",
        )

        # Stage 3: TF-IDF (fit exclusively on training data)
        current_stage = 3
        _emit(3, "Sedang diproses", "Menjalankan fit TF-IDF pada data latih saja...")
        tfidf_res = extract_tfidf_features(
            train_df=split_res.train_df,
            test_df=split_res.test_df,
            text_col="final_text",
            model_config=m_cfg,
            vectorizer_path=run_dir / "tfidf_vectorizer.joblib",
            metadata_json_path=run_dir / "tfidf_metadata.json",
            paths=app_paths,
        )
        _emit(
            3,
            "Selesai",
            f"Vocab: {tfidf_res.metadata['vocabulary_size']:,} | Train matrix: {tuple(tfidf_res.X_train.shape)}",
        )

        y_train = split_res.train_df["sentiment_label"]
        y_test = split_res.test_df["sentiment_label"]

        trained_models: Dict[str, Any] = {}
        train_times: Dict[str, float] = {}

        # Stage 4: Training Naive Bayes tanpa SMOTE
        current_stage = 4
        _emit(4, "Sedang diproses", "Melatih MultinomialNB tanpa SMOTE...")
        t0 = time.perf_counter()
        nb_base = _create_classifier("Naive Bayes", m_cfg)
        nb_base.fit(tfidf_res.X_train, y_train)
        train_times["nb_no_smote"] = round(time.perf_counter() - t0, 4)
        trained_models["nb_no_smote"] = nb_base
        _emit(4, "Selesai", f"Selesai dalam {train_times['nb_no_smote']}s")

        # Stage 5: SMOTE pada data latih setelah TF-IDF
        current_stage = 5
        _emit(5, "Sedang diproses", "Menerapkan SMOTE pada matriks TF-IDF data latih...")
        smote_res = apply_smote_to_training(
            X_train_tfidf=tfidf_res.X_train,
            y_train=y_train,
            model_config=m_cfg,
            report_json_path=run_dir / "smote_report.json",
            paths=app_paths,
        )
        _emit(
            5,
            "Selesai",
            f"Sampel latih: {tfidf_res.X_train.shape[0]:,} -> {smote_res.X_train_resampled.shape[0]:,} "
            f"(+{smote_res.report['total_synthetic_samples']:,} sintetis)",
        )

        # Stage 6: Training Naive Bayes dengan SMOTE
        current_stage = 6
        _emit(6, "Sedang diproses", "Melatih MultinomialNB dengan SMOTE...")
        t0 = time.perf_counter()
        nb_smote = _create_classifier("Naive Bayes", m_cfg)
        nb_smote.fit(smote_res.X_train_resampled, smote_res.y_train_resampled)
        train_times["nb_smote"] = round(time.perf_counter() - t0, 4)
        trained_models["nb_smote"] = nb_smote
        _emit(6, "Selesai", f"Selesai dalam {train_times['nb_smote']}s")

        # Stage 7: Training SVM tanpa SMOTE
        current_stage = 7
        _emit(7, "Sedang diproses", "Melatih SVC (linear) tanpa SMOTE...")
        t0 = time.perf_counter()
        svm_base = _create_classifier("SVM", m_cfg)
        svm_base.fit(tfidf_res.X_train, y_train)
        train_times["svm_no_smote"] = round(time.perf_counter() - t0, 4)
        trained_models["svm_no_smote"] = svm_base
        _emit(7, "Selesai", f"Selesai dalam {train_times['svm_no_smote']}s")

        # Stage 8: Training SVM dengan SMOTE
        current_stage = 8
        _emit(8, "Sedang diproses", "Melatih SVC (linear) dengan SMOTE...")
        t0 = time.perf_counter()
        svm_smote = _create_classifier("SVM", m_cfg)
        svm_smote.fit(smote_res.X_train_resampled, smote_res.y_train_resampled)
        train_times["svm_smote"] = round(time.perf_counter() - t0, 4)
        trained_models["svm_smote"] = svm_smote
        _emit(8, "Selesai", f"Selesai dalam {train_times['svm_smote']}s")

        # Stage 9: Prediksi data uji yang identik
        current_stage = 9
        _emit(9, "Sedang diproses", "Memprediksi data uji yang sama untuk 4 skenario...")
        predictions_by_id: Dict[str, Any] = {}
        predict_times: Dict[str, float] = {}
        for sid, _, _, _ in SCENARIO_DEFINITIONS:
            t0 = time.perf_counter()
            predictions_by_id[sid] = trained_models[sid].predict(tfidf_res.X_test)
            predict_times[sid] = round(time.perf_counter() - t0, 4)
        _emit(9, "Selesai", f"Prediksi selesai untuk {len(y_test):,} sampel uji.")

        # Stage 10: Evaluasi model & perbandingan
        current_stage = 10
        _emit(10, "Sedang diproses", "Menghitung metrik evaluasi dan confusion matrix...")
        eval_start = time.perf_counter()
        scenario_results_list: List[Dict[str, Any]] = []
        scenario_results_map: Dict[str, Dict[str, Any]] = {}
        for sid, sname, algo, use_smote in SCENARIO_DEFINITIONS:
            res_dict = evaluate_scenario(
                scenario_id=sid,
                scenario_name=sname,
                algorithm=algo,
                smote_applied=use_smote,
                y_true=y_test.tolist(),
                y_pred=predictions_by_id[sid].tolist(),
                train_time_seconds=train_times[sid],
                predict_time_seconds=predict_times[sid],
                label_order=LABEL_ORDER,
            )
            scenario_results_list.append(res_dict)
            scenario_results_map[sid] = res_dict

        comparison = build_experimental_comparison(scenario_results_list)
        eval_elapsed = round(time.perf_counter() - eval_start, 4)
        _emit(
            10,
            "Selesai",
            f"Macro F1 terbaik: {comparison['best_macro_f1']:.4f} ({', '.join(comparison['best_scenario_ids'])})",
        )

        # Stage 11: Penyimpanan hasil eksperimen & promosi artifact tervalidasi
        current_stage = 11
        _emit(11, "Sedang diproses", "Menyimpan model, laporan, dan manifest eksperimen...")

        config_snapshot: Dict[str, Any] = {
            "run_id": run_id,
            "input_dataset": src_final.name,
            "input_checksum": eligibility.audit_report["input_checksum"],
            "split": {
                "train_size": d_cfg.train_size,
                "test_size": d_cfg.test_size,
                "stratify": d_cfg.stratify,
                "random_state": m_cfg.random_state,
            },
            "tfidf": tfidf_res.metadata["tfidf_configuration"],
            "smote": smote_res.report["smote_configuration"],
            "classifiers": {
                "Naive Bayes": {"class": "MultinomialNB", "alpha": m_cfg.naive_bayes_alpha, "status": "proposed_baseline_default"},
                "SVM": {"class": "SVC", "kernel": m_cfg.svm_kernel, "C": m_cfg.svm_c, "random_state": m_cfg.random_state, "status": "proposed_baseline_default"},
            },
            "library_versions": {
                "python": _get_pkg_version("python") if False else f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
                "scikit-learn": _get_pkg_version("scikit-learn"),
                "imbalanced-learn": _get_pkg_version("imbalanced-learn"),
                "pandas": _get_pkg_version("pandas"),
                "numpy": _get_pkg_version("numpy"),
                "joblib": _get_pkg_version("joblib"),
            },
        }
        config_json_str = json.dumps(config_snapshot, sort_keys=True, ensure_ascii=False)
        config_checksum = hashlib.sha256(config_json_str.encode("utf-8")).hexdigest()
        config_snapshot["config_checksum"] = config_checksum

        model_checksums: Dict[str, str] = {}
        for sid, model_obj in trained_models.items():
            run_model_path = run_dir / f"{sid}.joblib"
            joblib.dump(model_obj, run_model_path)
            model_checksums[sid] = compute_file_sha256(run_model_path)

            pred_df = pd.DataFrame(
                {
                    "review_id": split_res.test_df["review_id"].astype(int),
                    "content": split_res.test_df["content"].astype(str),
                    "final_text": split_res.test_df["final_text"].astype(str),
                    "reference_label": y_test.astype(str),
                    "predicted_label": pd.Series(predictions_by_id[sid]).astype(str),
                }
            )
            pred_df["is_correct"] = pred_df["reference_label"] == pred_df["predicted_label"]
            _atomic_write_csv(pred_df, run_dir / f"predictions_{sid}.csv")

            res_s = scenario_results_map[sid]
            _atomic_write_json(
                run_dir / f"classification_report_{sid}.json",
                {
                    "scenario_id": sid,
                    "scenario_name": res_s["scenario_name"],
                    "test_sample_count": res_s["test_sample_count"],
                    "metrics": res_s["metrics"],
                    "per_class": res_s["per_class"],
                    "timing": res_s["timing"],
                    "zero_division_policy": res_s["zero_division_policy"],
                    "reference_label_note": res_s["reference_label_note"],
                },
            )
            _atomic_write_json(
                run_dir / f"confusion_matrix_{sid}.json",
                {
                    "scenario_id": sid,
                    "scenario_name": res_s["scenario_name"],
                    **res_s["confusion_matrix"],
                },
            )

        _atomic_write_json(run_dir / "evaluation_comparison.json", comparison)
        _atomic_write_json(run_dir / "experiment_config.json", config_snapshot)

        total_elapsed = round(time.perf_counter() - total_start, 4)
        summary: Dict[str, Any] = {
            "run_id": run_id,
            "status": "completed",
            "input_file_name": src_final.name,
            "input_checksum": eligibility.audit_report["input_checksum"],
            "modeling_dataset_checksum": eligibility.audit_report["output_checksum"],
            "config_checksum": config_checksum,
            "random_state": m_cfg.random_state,
            "run_dir": str(run_dir),
            "scenario_ids": [sid for sid, _, _, _ in SCENARIO_DEFINITIONS],
            "model_checksums": model_checksums,
            "best_macro_f1": comparison["best_macro_f1"],
            "best_scenario_ids": comparison["best_scenario_ids"],
            "timings": {
                "splitting_seconds": split_res.manifest["processing_time_seconds"],
                "tfidf_seconds": tfidf_res.metadata["processing_time_seconds"],
                "smote_seconds": smote_res.report["processing_time_seconds"],
                "training_seconds": train_times,
                "prediction_seconds": predict_times,
                "evaluation_seconds": eval_elapsed,
                "total_experiment_seconds": total_elapsed,
            },
            "completed_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(run_dir / "experiment_summary.json", summary)

        # Promote all validated artifacts atomically to primary Phase 4 paths
        shutil.copy2(run_dir / "modeling_dataset.csv", app_paths.modeling_dataset_file)
        shutil.copy2(run_dir / "modeling_data_audit.json", app_paths.modeling_data_audit_file)
        shutil.copy2(run_dir / "train_dataset.csv", app_paths.train_dataset_file)
        shutil.copy2(run_dir / "test_dataset.csv", app_paths.test_dataset_file)
        shutil.copy2(run_dir / "split_manifest.json", app_paths.split_manifest_file)
        shutil.copy2(run_dir / "tfidf_vectorizer.joblib", app_paths.tfidf_vectorizer_file)
        shutil.copy2(run_dir / "tfidf_metadata.json", app_paths.tfidf_metadata_file)
        shutil.copy2(run_dir / "smote_report.json", app_paths.smote_report_file)
        shutil.copy2(run_dir / "evaluation_comparison.json", app_paths.evaluation_results_file)
        shutil.copy2(run_dir / "experiment_config.json", app_paths.experiment_config_file)
        shutil.copy2(run_dir / "experiment_summary.json", app_paths.experiment_summary_file)
        for sid, _, _, _ in SCENARIO_DEFINITIONS:
            shutil.copy2(run_dir / f"{sid}.joblib", app_paths.models_dir / f"{sid}.joblib")
            shutil.copy2(run_dir / f"predictions_{sid}.csv", app_paths.metrics_dir / f"predictions_{sid}.csv")
            shutil.copy2(
                run_dir / f"classification_report_{sid}.json",
                app_paths.metrics_dir / f"classification_report_{sid}.json",
            )
            shutil.copy2(
                run_dir / f"confusion_matrix_{sid}.json",
                app_paths.metrics_dir / f"confusion_matrix_{sid}.json",
            )

        _emit(11, "Selesai", f"Seluruh artifact tersimpan (run_id={run_id}, total={total_elapsed}s).")
        logger.info("Experiment run %s completed in %.4fs", run_id, total_elapsed)

        return ExperimentRunResult(
            run_id=run_id,
            run_dir=run_dir,
            summary=summary,
            comparison=comparison,
            scenario_results=scenario_results_map,
            config_snapshot=config_snapshot,
        )
    except Exception as exc:
        _emit(current_stage, "Gagal", str(exc))
        _atomic_write_json(
            run_dir / "experiment_summary.json",
            {
                "run_id": run_id,
                "status": "failed",
                "failed_stage": PIPELINE_STAGE_NAMES[current_stage - 1],
                "error": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        logger.exception("Experiment run %s failed at stage %d: %s", run_id, current_stage, exc)
        raise
