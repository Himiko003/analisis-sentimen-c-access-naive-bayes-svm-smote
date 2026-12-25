"""Model evaluation and four-scenario experimental comparison (Phase 4)."""

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.config.settings import LABEL_ORDER


def evaluate_scenario(
    scenario_id: str,
    scenario_name: str,
    algorithm: str,
    smote_applied: bool,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    train_time_seconds: float,
    predict_time_seconds: float,
    label_order: Tuple[str, ...] = LABEL_ORDER,
) -> Dict[str, Any]:
    """Compute full classification metrics and reconciled confusion matrix for one scenario.

    Uses zero_division=0.0 when precision or recall is undefined for a class.
    """
    y_true_arr = np.asarray(list(y_true), dtype=object)
    y_pred_arr = np.asarray(list(y_pred), dtype=object)
    n_samples = int(len(y_true_arr))
    if n_samples == 0 or n_samples != len(y_pred_arr):
        raise ValueError("y_true dan y_pred harus berukuran sama dan tidak kosong.")

    labels_list = list(label_order)
    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels_list,
        average=None,
        zero_division=0,
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels_list,
        average="macro",
        zero_division=0,
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels_list,
        average="weighted",
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_list)

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, lbl in enumerate(labels_list):
        per_class[lbl] = {
            "precision": float(prec_cls[idx]),
            "recall": float(rec_cls[idx]),
            "f1_score": float(f1_cls[idx]),
            "support": int(sup_cls[idx]),
        }

    # Mathematical reconciliation assertions
    cm_total = int(cm.sum())
    support_total = int(sum(per_class[lbl]["support"] for lbl in labels_list))
    cm_diag_acc = float(np.trace(cm) / cm_total)
    mean_class_f1 = float(np.mean([per_class[lbl]["f1_score"] for lbl in labels_list]))

    if cm_total != n_samples or support_total != n_samples:
        raise RuntimeError(
            f"Rekonsiliasi metrik gagal pada {scenario_id}: cm_total={cm_total}, "
            f"support_total={support_total}, n_samples={n_samples}"
        )
    if abs(acc - cm_diag_acc) > 1e-9:
        raise RuntimeError(f"Akurasi tidak cocok dengan diagonal confusion matrix pada {scenario_id}.")
    if abs(float(macro_f1) - mean_class_f1) > 1e-9:
        raise RuntimeError(f"Macro F1-score tidak cocok dengan rata-rata F1 per kelas pada {scenario_id}.")

    return {
        "scenario_id": scenario_id,
        "scenario_name": scenario_name,
        "algorithm": algorithm,
        "smote_applied": smote_applied,
        "test_sample_count": n_samples,
        "label_order": labels_list,
        "zero_division_policy": 0.0,
        "reference_label_note": (
            "Evaluasi mengukur kesesuaian prediksi model terhadap label referensi berbasis "
            "InSet Lexicon, bukan ground truth yang divalidasi anotator manusia."
        ),
        "metrics": {
            "accuracy": float(acc),
            "macro_precision": float(macro_prec),
            "macro_recall": float(macro_rec),
            "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_prec),
            "weighted_recall": float(weighted_rec),
            "weighted_f1": float(weighted_f1),
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels_list,
            "matrix": cm.tolist(),
            "total_samples": cm_total,
        },
        "timing": {
            "train_time_seconds": round(float(train_time_seconds), 4),
            "predict_time_seconds": round(float(predict_time_seconds), 4),
        },
        "reconciliation": {
            "confusion_matrix_total_matches": cm_total == n_samples,
            "support_total_matches": support_total == n_samples,
            "accuracy_matches_cm_diagonal": abs(acc - cm_diag_acc) <= 1e-9,
            "macro_f1_matches_class_mean": abs(float(macro_f1) - mean_class_f1) <= 1e-9,
        },
    }


def _compute_pairwise_diff(
    baseline: Dict[str, Any],
    challenger: Dict[str, Any],
    comparison_name: str,
) -> Dict[str, Any]:
    """Compute absolute percentage-point differences (challenger - baseline) * 100."""
    m_base = baseline["metrics"]
    m_chal = challenger["metrics"]
    metric_deltas_pp = {
        key: round((m_chal[key] - m_base[key]) * 100.0, 2)
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    }
    per_class_deltas_pp = {
        lbl: {
            "precision_pp": round(
                (challenger["per_class"][lbl]["precision"] - baseline["per_class"][lbl]["precision"]) * 100.0,
                2,
            ),
            "recall_pp": round(
                (challenger["per_class"][lbl]["recall"] - baseline["per_class"][lbl]["recall"]) * 100.0,
                2,
            ),
            "f1_score_pp": round(
                (challenger["per_class"][lbl]["f1_score"] - baseline["per_class"][lbl]["f1_score"]) * 100.0,
                2,
            ),
        }
        for lbl in LABEL_ORDER
    }
    return {
        "comparison": comparison_name,
        "baseline_id": baseline["scenario_id"],
        "baseline_name": baseline["scenario_name"],
        "challenger_id": challenger["scenario_id"],
        "challenger_name": challenger["scenario_name"],
        "metric_differences_pp": metric_deltas_pp,
        "per_class_differences_pp": per_class_deltas_pp,
    }


def build_experimental_comparison(
    scenario_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build consolidated comparison across all four experimental scenarios."""
    by_id = {res["scenario_id"]: res for res in scenario_results}
    required_ids = ("nb_no_smote", "nb_smote", "svm_no_smote", "svm_smote")
    missing = [sid for sid in required_ids if sid not in by_id]
    if missing:
        raise ValueError(f"Skenario evaluasi belum lengkap: {', '.join(missing)}")

    summary_table = [
        {
            "scenario_id": res["scenario_id"],
            "scenario_name": res["scenario_name"],
            "algorithm": res["algorithm"],
            "smote_applied": res["smote_applied"],
            "accuracy": res["metrics"]["accuracy"],
            "macro_precision": res["metrics"]["macro_precision"],
            "macro_recall": res["metrics"]["macro_recall"],
            "macro_f1": res["metrics"]["macro_f1"],
            "weighted_f1": res["metrics"]["weighted_f1"],
            "train_time_seconds": res["timing"]["train_time_seconds"],
            "predict_time_seconds": res["timing"]["predict_time_seconds"],
        }
        for res in scenario_results
    ]

    max_macro_f1 = max(row["macro_f1"] for row in summary_table)
    best_scenarios = [
        row["scenario_id"]
        for row in summary_table
        if abs(row["macro_f1"] - max_macro_f1) <= 1e-12
    ]

    pairwise = {
        "nb_smote_impact": _compute_pairwise_diff(
            by_id["nb_no_smote"],
            by_id["nb_smote"],
            "Naive Bayes tanpa SMOTE vs Naive Bayes dengan SMOTE",
        ),
        "svm_smote_impact": _compute_pairwise_diff(
            by_id["svm_no_smote"],
            by_id["svm_smote"],
            "SVM tanpa SMOTE vs SVM dengan SMOTE",
        ),
        "nb_vs_svm_no_smote": _compute_pairwise_diff(
            by_id["nb_no_smote"],
            by_id["svm_no_smote"],
            "Naive Bayes tanpa SMOTE vs SVM tanpa SMOTE",
        ),
        "nb_vs_svm_with_smote": _compute_pairwise_diff(
            by_id["nb_smote"],
            by_id["svm_smote"],
            "Naive Bayes dengan SMOTE vs SVM dengan SMOTE",
        ),
    }

    return {
        "primary_comparison_metric": "macro_f1",
        "label_order": list(LABEL_ORDER),
        "test_sample_count": int(scenario_results[0]["test_sample_count"]),
        "summary_table": summary_table,
        "best_macro_f1": float(max_macro_f1),
        "best_scenario_ids": best_scenarios,
        "is_tie": len(best_scenarios) > 1,
        "pairwise_comparisons": pairwise,
        "statistical_note": (
            "Perbedaan performa dilaporkan sebagai selisih poin persentase absolut (pp) "
            "pada data uji yang identik; tidak diklaim signifikansi statistik tanpa uji hipotesis statistik."
        ),
    }
