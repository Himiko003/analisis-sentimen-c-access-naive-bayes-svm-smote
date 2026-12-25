"""Research-oriented chart builders and academic PNG exporters (Phase 5)."""

from io import BytesIO
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config.settings import LABEL_ORDER
from src.ui.theme import PALETTE


SENTIMENT_COLORS: Dict[str, str] = {
    "Positif": "#16A34A",
    "Negatif": "#DC2626",
    "Netral": "#64748B",
}

METRIC_LABEL_MAP: Dict[str, str] = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro Precision",
    "macro_recall": "Macro Recall",
    "macro_f1": "Macro F1-Score",
}


def build_sentiment_distribution_df(distribution: Dict[str, int]) -> pd.DataFrame:
    """Build ordered sentiment distribution table with exact counts and percentages."""
    order = ("Positif", "Negatif", "Netral")
    total = sum(int(distribution.get(k, 0)) for k in order)
    rows = []
    for label in order:
        count = int(distribution.get(label, 0))
        pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        rows.append(
            {
                "Sentimen": label,
                "Jumlah": count,
                "Persentase": pct,
                "Label": f"{count:,} ({pct:.2f}%)",
            }
        )
    return pd.DataFrame(rows)


def create_sentiment_distribution_chart(
    distribution: Dict[str, int],
    title: str,
) -> go.Figure:
    """Create sentiment distribution bar chart using Positif=Green, Negatif=Red, Netral=Gray."""
    df = build_sentiment_distribution_df(distribution)
    fig = px.bar(
        df,
        x="Sentimen",
        y="Jumlah",
        color="Sentimen",
        text="Label",
        title=title,
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig.update_layout(
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Kategori Sentimen",
        yaxis_title="Jumlah Ulasan",
        margin=dict(t=50, b=30, l=30, r=20),
    )
    return fig


def build_smote_distribution_df(smote_report: Dict[str, Any]) -> pd.DataFrame:
    """Build training class distribution DataFrame before and after SMOTE."""
    before = smote_report.get("distribution_before", {})
    after = smote_report.get("distribution_after", {})
    synth = smote_report.get("synthetic_samples_per_class", {})
    rows = []
    for label in LABEL_ORDER:
        b_cnt = int(before.get(label, 0))
        a_cnt = int(after.get(label, 0))
        s_cnt = int(synth.get(label, 0))
        rows.append(
            {
                "Kelas": label,
                "Tahap": "Sebelum SMOTE (Latih Asli)",
                "Jumlah": b_cnt,
                "Sintetis": 0,
            }
        )
        rows.append(
            {
                "Kelas": label,
                "Tahap": "Sesudah SMOTE (Latih Seimbang)",
                "Jumlah": a_cnt,
                "Sintetis": s_cnt,
            }
        )
    return pd.DataFrame(rows)


def create_smote_distribution_chart(smote_report: Dict[str, Any]) -> go.Figure:
    """Create grouped bar chart comparing training class distribution before vs after SMOTE."""
    df = build_smote_distribution_df(smote_report)
    fig = px.bar(
        df,
        x="Kelas",
        y="Jumlah",
        color="Tahap",
        barmode="group",
        text="Jumlah",
        title="Distribusi Kelas Data Latih (Sebelum vs Sesudah SMOTE)",
        color_discrete_map={
            "Sebelum SMOTE (Latih Asli)": PALETTE.navy_primary,
            "Sesudah SMOTE (Latih Seimbang)": PALETTE.blue_accent,
        },
    )
    fig.update_layout(
        title_font_size=14,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Kelas Sentimen",
        yaxis_title="Jumlah Sampel Latih",
        legend_title="",
        margin=dict(t=55, b=30, l=30, r=20),
    )
    return fig


def build_scenario_metrics_df(comparison: Dict[str, Any]) -> pd.DataFrame:
    """Build normalized scenario metrics DataFrame preserving canonical scenario order."""
    rows = []
    for item in comparison.get("summary_table", []):
        rows.append(
            {
                "scenario_id": item["scenario_id"],
                "Skenario": item["scenario_name"],
                "Accuracy": float(item["accuracy"]),
                "Macro Precision": float(item["macro_precision"]),
                "Macro Recall": float(item["macro_recall"]),
                "Macro F1-Score": float(item["macro_f1"]),
            }
        )
    return pd.DataFrame(rows)


def create_scenario_comparison_chart(
    comparison: Dict[str, Any],
    selected_metrics: Sequence[str] | None = None,
    title: str = "Perbandingan Kinerja Empat Skenario Eksperimen",
) -> go.Figure:
    """Create grouped bar chart of selected evaluation metrics across four scenarios."""
    metrics_cols = list(
        selected_metrics
        or ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]
    )
    df = build_scenario_metrics_df(comparison)
    melted = df.melt(
        id_vars=["scenario_id", "Skenario"],
        value_vars=metrics_cols,
        var_name="Metrik",
        value_name="Skor",
    )
    melted["Label"] = melted["Skor"].map(lambda v: f"{v:.4f}")
    palette_map = {
        "Accuracy": PALETTE.navy_primary,
        "Macro Precision": "#475569",
        "Macro Recall": "#0F766E",
        "Macro F1-Score": PALETTE.blue_accent,
    }
    fig = px.bar(
        melted,
        x="Skenario",
        y="Skor",
        color="Metrik",
        barmode="group",
        text="Label",
        title=title,
        color_discrete_map=palette_map,
    )
    fig.update_yaxes(range=[0, 1.05])
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Skenario Pengujian",
        yaxis_title="Nilai Skor (0–1)",
        legend_title="Metrik",
        margin=dict(t=55, b=30, l=30, r=20),
    )
    return fig


def build_smote_impact_df(comparison: Dict[str, Any]) -> pd.DataFrame:
    """Build percentage-point delta DataFrame for SMOTE impact on NB and SVM."""
    pw = comparison.get("pairwise_comparisons", {})
    rows = []
    for key, label in (
        ("nb_smote_impact", "Naive Bayes (Dengan - Tanpa SMOTE)"),
        ("svm_smote_impact", "SVM (Dengan - Tanpa SMOTE)"),
    ):
        item = pw.get(key, {})
        md = item.get("metric_differences_pp", {})
        pc = item.get("per_class_differences_pp", {})
        for metric_name, val in (
            ("Accuracy", md.get("accuracy", 0.0)),
            ("Macro Precision", md.get("macro_precision", 0.0)),
            ("Macro Recall", md.get("macro_recall", 0.0)),
            ("Macro F1-Score", md.get("macro_f1", 0.0)),
            ("Recall Netral", pc.get("Netral", {}).get("recall_pp", 0.0)),
            ("F1 Netral", pc.get("Netral", {}).get("f1_score_pp", 0.0)),
            ("Recall Positif", pc.get("Positif", {}).get("recall_pp", 0.0)),
            ("F1 Positif", pc.get("Positif", {}).get("f1_score_pp", 0.0)),
        ):
            rows.append(
                {
                    "Algoritma": label,
                    "Metrik": metric_name,
                    "Delta (pp)": float(val),
                    "Label": f"{float(val):+.2f} pp",
                }
            )
    return pd.DataFrame(rows)


def create_smote_impact_chart(comparison: Dict[str, Any]) -> go.Figure:
    """Create diverging bar chart showing positive and negative SMOTE deltas (pp)."""
    df = build_smote_impact_df(comparison)
    fig = px.bar(
        df,
        x="Metrik",
        y="Delta (pp)",
        color="Algoritma",
        barmode="group",
        text="Label",
        title="Dampak Penerapan SMOTE terhadap Kinerja (Poin Persentase)",
        color_discrete_map={
            "Naive Bayes (Dengan - Tanpa SMOTE)": PALETTE.blue_accent,
            "SVM (Dengan - Tanpa SMOTE)": PALETTE.navy_primary,
        },
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#64748B")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[-72, 60])
    fig.update_layout(
        title_font_size=14,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Metrik & Kelas Minoritas",
        yaxis_title="Perubahan (Poin Persentase)",
        legend_title="",
        margin=dict(t=55, b=30, l=30, r=20),
    )
    return fig


def create_confusion_matrix_figure(
    cm_data: Dict[str, Any],
    title: str | None = None,
) -> go.Figure:
    """Create confusion matrix heatmap with consistent label ordering."""
    labels = cm_data["labels"]
    matrix = cm_data["matrix"]
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Label Prediksi", y="Label Referensi", color="Jumlah"),
        title=title or f"Confusion Matrix — {cm_data.get('scenario_name', '')}",
    )
    fig.update_layout(
        title_font_size=14,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=50, b=30, l=30, r=20),
    )
    return fig


def export_chart_png_bytes(chart_kind: str, payload: Any) -> bytes:
    """Render a crisp 300-DPI academic PNG figure for report download."""
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if chart_kind == "sentiment":
        df = build_sentiment_distribution_df(payload["distribution"])
        colors = [SENTIMENT_COLORS[s] for s in df["Sentimen"]]
        bars = ax.bar(df["Sentimen"], df["Jumlah"], color=colors, width=0.55)
        for bar, lbl in zip(bars, df["Label"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(df["Jumlah"].max() * 0.015, 5),
                lbl,
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_title(payload.get("title", "Distribusi Sentimen"), fontsize=11, fontweight="bold")
        ax.set_ylabel("Jumlah Ulasan")

    elif chart_kind == "smote":
        df = build_smote_distribution_df(payload)
        classes = list(LABEL_ORDER)
        before_vals = [
            int(df[(df["Kelas"] == c) & (df["Tahap"].str.startswith("Sebelum"))]["Jumlah"].iloc[0])
            for c in classes
        ]
        after_vals = [
            int(df[(df["Kelas"] == c) & (df["Tahap"].str.startswith("Sesudah"))]["Jumlah"].iloc[0])
            for c in classes
        ]
        x = np.arange(len(classes))
        w = 0.35
        b1 = ax.bar(x - w / 2, before_vals, width=w, label="Sebelum SMOTE", color=PALETTE.navy_primary)
        b2 = ax.bar(x + w / 2, after_vals, width=w, label="Sesudah SMOTE", color=PALETTE.blue_accent)
        for bars in (b1, b2):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15, f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.set_ylabel("Jumlah Sampel Latih")
        ax.set_title("Distribusi Kelas Data Latih Sebelum vs Sesudah SMOTE", fontsize=11, fontweight="bold")
        ax.legend(frameon=False)

    elif chart_kind == "comparison":
        df = build_scenario_metrics_df(payload)
        x = np.arange(len(df))
        w = 0.2
        cols = [
            ("Accuracy", PALETTE.navy_primary),
            ("Macro Precision", "#475569"),
            ("Macro Recall", "#0F766E"),
            ("Macro F1-Score", PALETTE.blue_accent),
        ]
        for idx, (col_name, color) in enumerate(cols):
            offset = (idx - 1.5) * w
            bars = ax.bar(x + offset, df[col_name], width=w, label=col_name, color=color)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(df["Skenario"], rotation=10, fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Skor")
        ax.set_title("Perbandingan Kinerja Empat Skenario", fontsize=11, fontweight="bold")
        ax.legend(frameon=False, ncol=2, fontsize=8)

    elif chart_kind == "smote_impact":
        df = build_smote_impact_df(payload)
        metrics = df["Metrik"].unique().tolist()
        x = np.arange(len(metrics))
        w = 0.36
        nb_vals = [float(df[(df["Metrik"] == m) & (df["Algoritma"].str.startswith("Naive"))]["Delta (pp)"].iloc[0]) for m in metrics]
        svm_vals = [float(df[(df["Metrik"] == m) & (df["Algoritma"].str.startswith("SVM"))]["Delta (pp)"].iloc[0]) for m in metrics]
        ax.bar(x - w / 2, nb_vals, width=w, label="Naive Bayes", color=PALETTE.blue_accent)
        ax.bar(x + w / 2, svm_vals, width=w, label="SVM", color=PALETTE.navy_primary)
        ax.axhline(0, color="#64748B", linewidth=1, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Perubahan (pp)")
        ax.set_title("Dampak SMOTE (Selisih Poin Persentase)", fontsize=11, fontweight="bold")
        ax.legend(frameon=False)

    elif chart_kind == "confusion_matrix":
        mat = np.array(payload["matrix"])
        labels = payload["labels"]
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Label Prediksi")
        ax.set_ylabel("Label Referensi")
        ax.set_title(f"Confusion Matrix — {payload.get('scenario_name', '')}", fontsize=11, fontweight="bold")
        thresh = mat.max() / 2.0
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="white" if mat[i, j] > thresh else "#0F172A", fontsize=11, fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    return buf.getvalue()
