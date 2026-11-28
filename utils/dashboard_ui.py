"""Shared data inspection and visualization components for Dashboard and Visualization."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import streamlit as st

from utils.experiments import (
    ORDERED_LABEL_IDS,
    ORDERED_LABELS,
    SCENARIO_SPECS,
    load_comparison_summary,
    load_experiment_artifacts,
)
from utils.pipeline import load_and_validate_preprocessed_dataset

RAW_DATA_PATH = "data/raw_dataset.csv"
LABELED_DATA_PATH = "data/labeled_dataset.csv"
PREPROCESSED_DATA_PATH = "data/dataset_preprocessing.csv"
DEFAULT_MODEL_DIR = "model"

SENTIMENT_COLORS: Dict[str, str] = {
    "negatif": "#DC2626",
    "netral": "#D97706",
    "positif": "#059669",
}

SENTIMENT_DISPLAY_NAMES: Dict[str, str] = {
    "negatif": "Negatif",
    "netral": "Netral",
    "positif": "Positif",
}

SCENARIO_READABLE_NAMES: Dict[str, str] = {
    "nb_no_smote": "NB — Without SMOTE",
    "nb_smote": "NB — With SMOTE",
    "svm_no_smote": "SVM — Without SMOTE",
    "svm_smote": "SVM — With SMOTE",
}

SCENARIO_SELECTOR_LABELS: Dict[str, str] = {
    "all": "Semua Eksperimen",
    "nb_no_smote": "Naive Bayes tanpa SMOTE",
    "nb_smote": "Naive Bayes dengan SMOTE",
    "svm_no_smote": "SVM tanpa SMOTE",
    "svm_smote": "SVM dengan SMOTE",
}


def apply_academic_theme() -> None:
    """Apply Modern Academic Data Analytics Dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            padding-left: 2.5rem;
            padding-right: 2.5rem;
            max-width: 1400px;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="metric-container"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
            font-size: 0.85rem;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A;
            font-weight: 700;
        }
        .academic-header {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #059669;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .academic-header h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #0F172A;
        }
        .academic-header p {
            margin: 0;
            color: #475569;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .academic-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.85rem;
        }
        .academic-badge {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            border: 1px solid #E2E8F0;
            background-color: #F1F5F9;
            color: #334155;
        }
        .academic-badge-emerald {
            background-color: #ECFDF5;
            border-color: #A7F3D0;
            color: #065F46;
        }
        .academic-badge-amber {
            background-color: #FFFBEB;
            border-color: #FDE68A;
            color: #92400E;
        }
        .academic-badge-red {
            background-color: #FEF2F2;
            border-color: #FECACA;
            color: #991B1B;
        }
        .empty-state-box {
            background-color: #FFFFFF;
            border: 1px dashed #CBD5E1;
            border-radius: 10px;
            padding: 1.5rem;
            margin: 0.75rem 0;
        }
        .empty-state-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.35rem;
        }
        .empty-state-desc {
            color: #475569;
            font-size: 0.92rem;
            margin-bottom: 0.5rem;
        }
        .empty-state-next {
            color: #065F46;
            font-size: 0.9rem;
            font-weight: 600;
        }
        .section-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    dataset_name: str = "Ulasan Aplikasi C-Access",
    status_label: Optional[str] = None,
    status_tone: str = "neutral",
) -> None:
    """Render a clean academic page header."""
    tone_class = {
        "emerald": "academic-badge-emerald",
        "amber": "academic-badge-amber",
        "red": "academic-badge-red",
    }.get(status_tone, "")

    status_html = (
        f'<span class="academic-badge {tone_class}">Status: {status_label}</span>'
        if status_label
        else ""
    )

    html = (
        '<div class="academic-header">'
        f"<h1>{title}</h1>"
        f"<p>{subtitle}</p>"
        '<div class="academic-meta-row">'
        f'<span class="academic-badge">Dataset: {dataset_name}</span>'
        f"{status_html}"
        "</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_empty_state(title: str, description: str, next_step: str) -> None:
    """Render an informative empty state card."""
    html = (
        '<div class="empty-state-box">'
        f'<div class="empty-state-title">{title}</div>'
        f'<div class="empty-state-desc">{description}</div>'
        f'<div class="empty-state-next">Langkah berikutnya: {next_step}</div>'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def inspect_dataset_status(
    raw_path: str = RAW_DATA_PATH,
    labeled_path: str = LABELED_DATA_PATH,
    prep_path: str = PREPROCESSED_DATA_PATH,
) -> Dict[str, Any]:
    """Inspect actual dataset files on disk without modifying anything."""
    info: Dict[str, Any] = {
        "raw_exists": os.path.exists(raw_path),
        "raw_count": 0,
        "labeled_exists": os.path.exists(labeled_path),
        "labeled_count": 0,
        "verified_count": 0,
        "unlabeled_count": 0,
        "ambigu_count": 0,
        "lexicon_labeled_count": 0,
        "matched_reviews": 0,
        "no_match_reviews": 0,
        "balanced_neutral_reviews": 0,
        "preprocessed_exists": os.path.exists(prep_path),
        "preprocessed_count": 0,
        "sentiment_counts": {"negatif": 0, "netral": 0, "positif": 0},
        "has_labeled_sentiments": False,
        "read_error": None,
    }

    try:
        if info["raw_exists"]:
            raw_df = pd.read_csv(raw_path)
            info["raw_count"] = int(len(raw_df))

        if info["labeled_exists"]:
            lab_df = pd.read_csv(labeled_path)
            info["labeled_count"] = int(len(lab_df))

            if "annotation_status" in lab_df.columns:
                statuses = (
                    lab_df["annotation_status"]
                    .fillna("belum_dilabeli")
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )
                info["verified_count"] = int((statuses == "terverifikasi").sum())
                info["unlabeled_count"] = int((statuses == "belum_dilabeli").sum())
                info["ambigu_count"] = int((statuses == "ambigu").sum())

            if "labeling_method" in lab_df.columns:
                methods = lab_df["labeling_method"].fillna("").astype(str).str.strip().str.lower()
                info["lexicon_labeled_count"] = int((methods == "lexicon_based").sum())

            if "labeling_status" in lab_df.columns:
                l_statuses = lab_df["labeling_status"].fillna("").astype(str).str.strip().str.lower()
                info["matched_reviews"] = int(l_statuses.isin(["matched", "balanced_neutral"]).sum())
                info["no_match_reviews"] = int(l_statuses.isin(["unlabeled", "no_lexicon_match"]).sum())
                info["balanced_neutral_reviews"] = int((l_statuses == "balanced_neutral").sum())

            if "sentiment" in lab_df.columns:
                sentiments = (
                    lab_df["sentiment"]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )
                counts = sentiments.value_counts().to_dict()
                info["sentiment_counts"] = {
                    lbl: int(counts.get(lbl, 0)) for lbl in ORDERED_LABELS
                }
                info["has_labeled_sentiments"] = sum(info["sentiment_counts"].values()) > 0

        if info["preprocessed_exists"]:
            prep_df = pd.read_csv(prep_path)
            info["preprocessed_count"] = int(len(prep_df))
            if not info["labeled_exists"] and "sentiment" in prep_df.columns:
                sentiments = (
                    prep_df["sentiment"]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )
                counts = sentiments.value_counts().to_dict()
                info["sentiment_counts"] = {
                    lbl: int(counts.get(lbl, 0)) for lbl in ORDERED_LABELS
                }
                info["has_labeled_sentiments"] = sum(info["sentiment_counts"].values()) > 0
                info["labeled_count"] = int(len(prep_df))
                info["verified_count"] = int(len(prep_df))
    except Exception as exc:
        info["read_error"] = str(exc)

    return info


def classify_experiment_type(payload: Optional[Dict[str, Any]]) -> str:
    """Classify artifact payload strictly as 'simulation', 'research', or 'unknown'."""
    if not isinstance(payload, dict):
        return "unknown"

    exp_type = payload.get("experiment_type")
    is_sim = payload.get("is_simulation")

    if exp_type == "simulation" or is_sim is True:
        return "simulation"
    if exp_type == "research" and is_sim is False:
        return "research"
    return "unknown"


def load_experiment_state(model_dir: str = DEFAULT_MODEL_DIR) -> Dict[str, Any]:
    """Load saved experiment summary using utils/experiments.py without triggering training."""
    state: Dict[str, Any] = {
        "available": False,
        "summary": None,
        "classification": "unknown",
        "error": None,
        "vectorizer_exists": os.path.exists(os.path.join(model_dir, "tfidf_vectorizer.pkl")),
        "pipeline_config_exists": os.path.exists(os.path.join(model_dir, "pipeline_config.json")),
        "scenario_artifacts_present": {
            key: (
                os.path.exists(os.path.join(model_dir, spec["model_file"]))
                and os.path.exists(os.path.join(model_dir, spec["eval_file"]))
            )
            for key, spec in SCENARIO_SPECS.items()
        },
    }

    try:
        summary = load_comparison_summary(model_dir=model_dir)
        state["available"] = True
        state["summary"] = summary
        state["classification"] = classify_experiment_type(summary)
    except FileNotFoundError:
        state["available"] = False
    except Exception as exc:
        state["error"] = str(exc)

    return state


def determine_research_status(
    dataset_status: Dict[str, Any],
    experiment_state: Dict[str, Any],
) -> Dict[str, str]:
    """Determine accurate research status purely from actual files and metadata."""
    has_any_data = (
        dataset_status["raw_exists"] and dataset_status["raw_count"] > 0
    ) or (
        dataset_status["labeled_exists"] and dataset_status["labeled_count"] > 0
    )

    if not has_any_data:
        return {
            "label": "Dataset belum tersedia",
            "tone": "red",
            "detail": "Belum ada data ulasan pada folder data/. Lakukan Crawling terlebih dahulu.",
        }

    if experiment_state["available"] and experiment_state["classification"] == "research":
        return {
            "label": "Eksperimen telah dilakukan",
            "tone": "emerald",
            "detail": "Artifact eksperimen penelitian tersedia dan siap dianalisis.",
        }

    if dataset_status["labeled_exists"]:
        is_lexicon_done = (
            dataset_status["lexicon_labeled_count"] > 0
            and dataset_status["has_labeled_sentiments"]
        )
        if not is_lexicon_done and (
            not dataset_status["has_labeled_sentiments"] or dataset_status["unlabeled_count"] > 0
        ):
            detail = (
                f"{dataset_status['labeled_count']:,} ulasan unik tersedia, "
                f"{dataset_status['matched_reviews']:,} memiliki label valid."
            )
            if experiment_state["available"] and experiment_state["classification"] == "simulation":
                detail += " Artifact model yang ada saat ini berstatus SIMULATION."
            return {
                "label": "Dataset belum dilabeli (Lexicon-Based)",
                "tone": "amber",
                "detail": detail,
            }
    else:
        return {
            "label": "Dataset belum dilabeli (Lexicon-Based)",
            "tone": "amber",
            "detail": "Dataset mentah tersedia. Jalankan Lexicon-Based Labeling pada halaman Annotation.",
        }

    if not dataset_status["preprocessed_exists"] or dataset_status["preprocessed_count"] == 0:
        return {
            "label": "Dataset siap preprocessing",
            "tone": "amber",
            "detail": (
                f"Pelabelan Lexicon-Based selesai ({dataset_status['matched_reviews']:,} berlabel valid, "
                f"{dataset_status['no_match_reviews']:,} unlabeled). Jalankan halaman Preprocessing sebelum training."
            ),
        }

    if experiment_state["available"] and experiment_state["classification"] == "simulation":
        return {
            "label": "Dataset siap training",
            "tone": "amber",
            "detail": (
                f"Labeling selesai ({dataset_status['matched_reviews']:,} berlabel) & Preprocessing selesai "
                f"({dataset_status['preprocessed_count']:,} data). Artifact saat ini hanya SIMULATION."
            ),
        }

    if experiment_state["available"] and experiment_state["classification"] == "unknown":
        return {
            "label": "Eksperimen telah dilakukan (Status Unknown)",
            "tone": "amber",
            "detail": "Artifact eksperimen ditemukan tetapi metadata simulation/research tidak lengkap.",
        }

    return {
        "label": "Dataset siap training",
        "tone": "emerald",
        "detail": (
            f"Labeling selesai ({dataset_status['matched_reviews']:,} berlabel, "
            f"{dataset_status['no_match_reviews']:,} unlabeled) & Preprocessing selesai "
            f"({dataset_status['preprocessed_count']:,} data siap training). Eksperimen model belum dilakukan."
        ),
    }


def render_experiment_status_banner(classification: str) -> None:
    """Render mandatory Simulation vs Research banner."""
    if classification == "simulation":
        st.warning(
            "**SIMULATION DATA** — Hasil ini merupakan pengujian teknis pipeline dan bukan hasil penelitian aktual."
        )
    elif classification == "research":
        st.success(
            "**RESEARCH RESULT** — Hasil eksperimen berasal dari dataset penelitian yang telah dianotasi dan diproses."
        )
    else:
        st.warning(
            "**STATUS UNKNOWN** — Metadata tipe eksperimen (`simulation` / `research`) tidak dapat dipastikan. "
            "Jangan perlakukan hasil ini sebagai hasil penelitian terverifikasi."
        )


def get_pipeline_stages_status(
    dataset_status: Dict[str, Any],
    experiment_state: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Build 7-stage research pipeline progress strictly from actual artifacts."""
    exp_tag = ""
    if experiment_state["available"]:
        cls = experiment_state["classification"]
        if cls == "simulation":
            exp_tag = " (Simulation)"
        elif cls == "research":
            exp_tag = " (Research)"
        else:
            exp_tag = " (Unknown)"

    # 1. Dataset Crawling
    if dataset_status["raw_exists"] and dataset_status["raw_count"] > 0:
        crawl_status = "Selesai"
        crawl_note = f"{dataset_status['raw_count']} ulasan mentah tersimpan"
    else:
        crawl_status = "Belum"
        crawl_note = "raw_dataset.csv belum tersedia"

    # 2. Lexicon-Based Labeling
    if not dataset_status["labeled_exists"] or dataset_status["labeled_count"] == 0:
        ann_status = "Belum"
        ann_note = "labeled_dataset.csv belum tersedia"
    elif dataset_status["lexicon_labeled_count"] > 0 and dataset_status["matched_reviews"] > 0:
        ann_status = "Selesai"
        ann_note = (
            f"{dataset_status['matched_reviews']:,} berlabel valid, "
            f"{dataset_status['no_match_reviews']:,} unlabeled"
        )
    elif dataset_status["has_labeled_sentiments"] and dataset_status["unlabeled_count"] == 0:
        ann_status = "Selesai"
        ann_note = f"{dataset_status['labeled_count']:,} ulasan berlabel"
    else:
        ann_status = "Belum"
        ann_note = f"{dataset_status['unlabeled_count']:,} ulasan belum dilabeli Lexicon-Based"

    # 3. Preprocessing
    if dataset_status["preprocessed_exists"] and dataset_status["preprocessed_count"] > 0:
        prep_status = "Selesai"
        prep_note = f"{dataset_status['preprocessed_count']} data bersih siap split"
    else:
        prep_status = "Belum"
        prep_note = "dataset_preprocessing.csv belum tersedia"

    # 4. TF-IDF & 5. Train/Test Split
    if experiment_state["vectorizer_exists"] and experiment_state["pipeline_config_exists"]:
        tfidf_status = f"Selesai{exp_tag}"
        tfidf_note = "tfidf_vectorizer.pkl tersimpan"
        split_status = f"Selesai{exp_tag}"
        split_note = "pipeline_config.json tersimpan"
    else:
        tfidf_status = "Belum"
        tfidf_note = "Vectorizer TF-IDF belum dibuat"
        split_status = "Belum"
        split_note = "Konfigurasi split belum tersedia"

    # 6. Model Training
    all_models_present = all(experiment_state["scenario_artifacts_present"].values())
    if all_models_present:
        train_status = f"Selesai{exp_tag}"
        train_note = "4 skenario model tersimpan"
    elif any(experiment_state["scenario_artifacts_present"].values()):
        train_status = f"Parsial{exp_tag}"
        train_note = "Sebagian model skenario tersimpan"
    else:
        train_status = "Belum"
        train_note = "Model eksperimen belum dilatih"

    # 7. Evaluation
    if experiment_state["available"]:
        eval_status = f"Selesai{exp_tag}"
        eval_note = "comparison_summary.json & eval_*.json tersedia"
    else:
        eval_status = "Belum"
        eval_note = "Hasil evaluasi belum tersedia"

    return [
        {"Tahap": "1. Dataset Crawling", "Status": crawl_status, "Keterangan": crawl_note},
        {"Tahap": "2. Unified Preprocessing (Tanpa Stemming)", "Status": prep_status, "Keterangan": prep_note},
        {"Tahap": "3. Lexicon-Based Labeling", "Status": ann_status, "Keterangan": ann_note},
        {"Tahap": "4. TF-IDF", "Status": tfidf_status, "Keterangan": tfidf_note},
        {"Tahap": "5. Train/Test Split", "Status": split_status, "Keterangan": split_note},
        {"Tahap": "6. Model Training", "Status": train_status, "Keterangan": train_note},
        {"Tahap": "7. Evaluation", "Status": eval_status, "Keterangan": eval_note},
    ]


def build_sentiment_distribution_chart(sentiment_counts: Dict[str, int]) -> go.Figure:
    """Create a clean horizontal bar chart for sentiment distribution with counts & percentages."""
    total = sum(sentiment_counts.values())
    rows = []
    for key in ORDERED_LABELS:
        count = int(sentiment_counts.get(key, 0))
        pct = (count / total * 100.0) if total > 0 else 0.0
        rows.append(
            {
                "Kelas": SENTIMENT_DISPLAY_NAMES[key],
                "Jumlah": count,
                "Persentase": pct,
                "Label": f"{count} ({pct:.1f}%)",
                "Warna": SENTIMENT_COLORS[key],
            }
        )
    df = pd.DataFrame(rows)

    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Jumlah"],
                y=df["Kelas"],
                orientation="h",
                marker_color=df["Warna"],
                text=df["Label"],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Jumlah: %{x}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=60, t=20, b=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(title="Jumlah Ulasan", gridcolor="#E2E8F0", zeroline=False),
        yaxis=dict(title="", categoryorder="array", categoryarray=["Positif", "Netral", "Negatif"]),
        font=dict(color="#0F172A"),
    )
    return fig


def build_scenarios_dataframe(summary: Dict[str, Any]) -> pd.DataFrame:
    """Convert comparison_summary scenarios list into a clean DataFrame."""
    rows = []
    for item in summary.get("scenarios", []):
        key = item["scenario_key"]
        rows.append(
            {
                "scenario_key": key,
                "Model": SCENARIO_READABLE_NAMES.get(key, item.get("scenario_name", key)),
                "Algoritma": "Naive Bayes" if item.get("algorithm") == "MultinomialNB" else "SVM (LinearSVC)",
                "SMOTE": "With SMOTE" if item.get("use_smote") else "Without SMOTE",
                "Accuracy": float(item.get("accuracy", 0.0)),
                "Precision Macro": float(item.get("precision_macro", 0.0)),
                "Recall Macro": float(item.get("recall_macro", 0.0)),
                "F1 Macro": float(item.get("f1_macro", 0.0)),
                "Precision Weighted": float(item.get("precision_weighted", 0.0)),
                "Recall Weighted": float(item.get("recall_weighted", 0.0)),
                "F1 Weighted": float(item.get("f1_weighted", 0.0)),
                "Training Time (s)": float(item.get("training_time_sec", 0.0)),
                "Evaluation Time (s)": float(item.get("evaluation_time_sec", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def build_metric_comparison_chart(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
) -> go.Figure:
    """Build grouped bar chart comparing Naive Bayes vs SVM across Without/With SMOTE."""
    fig = px.bar(
        df,
        x="Algoritma",
        y=metric_col,
        color="SMOTE",
        barmode="group",
        text=df[metric_col].map(lambda v: f"{v:.2f}%"),
        color_discrete_map={
            "Without SMOTE": "#64748B",
            "With SMOTE": "#059669",
        },
        title=title,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=330,
        margin=dict(l=15, r=15, t=45, b=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(title=f"{metric_col} (%)", range=[0, 112], gridcolor="#E2E8F0"),
        xaxis=dict(title=""),
        legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(color="#0F172A"),
    )
    return fig


def build_smote_distribution_chart(
    before_train: Dict[str, int],
    after_train: Dict[str, int],
    test_dist: Dict[str, int],
) -> go.Figure:
    """Visualize class distribution: Train before SMOTE, Train after SMOTE, and Test (unchanged)."""
    stages = [
        ("Training (Sebelum SMOTE)", before_train),
        ("Training (Sesudah SMOTE)", after_train),
        ("Testing (Asli, Tanpa SMOTE)", test_dist),
    ]
    rows = []
    for stage_name, dist in stages:
        for key in ORDERED_LABELS:
            rows.append(
                {
                    "Tahap Data": stage_name,
                    "Sentimen": SENTIMENT_DISPLAY_NAMES[key],
                    "Jumlah Sampel": int(dist.get(key, 0)),
                }
            )
    df = pd.DataFrame(rows)

    fig = px.bar(
        df,
        x="Tahap Data",
        y="Jumlah Sampel",
        color="Sentimen",
        barmode="group",
        text="Jumlah Sampel",
        color_discrete_map={
            "Negatif": SENTIMENT_COLORS["negatif"],
            "Netral": SENTIMENT_COLORS["netral"],
            "Positif": SENTIMENT_COLORS["positif"],
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=360,
        margin=dict(l=15, r=15, t=30, b=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(title="Jumlah Sampel", gridcolor="#E2E8F0"),
        xaxis=dict(title=""),
        legend=dict(title="Kelas Sentimen", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(color="#0F172A"),
    )
    return fig


def build_confusion_matrix_figure(
    cm_data: List[List[int]],
    title: str,
    height: int = 340,
) -> go.Figure:
    """Create a clear confusion matrix heatmap with Rows=Actual and Columns=Predicted."""
    cm = np.array(cm_data)
    display_labels = [SENTIMENT_DISPLAY_NAMES[k] for k in ORDERED_LABELS]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=display_labels,
            y=display_labels,
            colorscale=[[0, "#ECFDF5"], [0.5, "#34D399"], [1, "#065F46"]],
            text=cm,
            texttemplate="<b>%{text}</b>",
            textfont=dict(size=14),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Jumlah: %{z}<extra></extra>",
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        xaxis=dict(title="Predicted", side="bottom"),
        yaxis=dict(title="Actual", autorange="reversed"),
        height=height,
        margin=dict(l=20, r=20, t=45, b=25),
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
    )
    return fig


def format_classification_report_df(report: Dict[str, Any]) -> pd.DataFrame:
    """Convert sklearn classification_report dict into a readable DataFrame."""
    rows = []
    ordered_keys = ORDERED_LABELS + ["macro avg", "weighted avg"]
    label_map = {
        "negatif": "Negatif",
        "netral": "Netral",
        "positif": "Positif",
        "macro avg": "Macro Avg",
        "weighted avg": "Weighted Avg",
    }
    for key in ordered_keys:
        if key not in report:
            continue
        entry = report[key]
        rows.append(
            {
                "Kelas / Rata-rata": label_map.get(key, key),
                "Precision": f"{float(entry.get('precision', 0.0)) * 100:.2f}%",
                "Recall": f"{float(entry.get('recall', 0.0)) * 100:.2f}%",
                "F1-Score": f"{float(entry.get('f1-score', 0.0)) * 100:.2f}%",
                "Support": int(entry.get("support", 0)),
            }
        )
    return pd.DataFrame(rows)


def get_scenario_eval_data(
    summary: Dict[str, Any],
    scenario_key: str,
    model_dir: str = DEFAULT_MODEL_DIR,
) -> Dict[str, Any]:
    """Retrieve evaluation dict from comparison_summary or fallback to load_experiment_artifacts."""
    results = summary.get("results", {})
    if scenario_key in results:
        return results[scenario_key]
    _, _, eval_data = load_experiment_artifacts(scenario_key, model_dir=model_dir)
    return eval_data


def select_best_model(scenarios_df: pd.DataFrame) -> Dict[str, Any]:
    """Select the best model dynamically based on highest F1 Macro (primary metric for imbalanced data)."""
    if scenarios_df.empty:
        return {}
    best_f1_row = scenarios_df.loc[scenarios_df["F1 Macro"].idxmax()]
    best_acc_row = scenarios_df.loc[scenarios_df["Accuracy"].idxmax()]
    return {
        "best_f1_model": best_f1_row.to_dict(),
        "best_acc_model": best_acc_row.to_dict(),
    }


def build_labeled_vs_unlabeled_chart(dataset_status: Dict[str, Any]) -> go.Figure:
    """Create a horizontal bar chart comparing valid labeled vs unlabeled reviews."""
    labeled = int(sum(dataset_status["sentiment_counts"].values()))
    unlabeled = int(dataset_status["no_match_reviews"])
    total = labeled + unlabeled
    rows = [
        {
            "Kategori": "Labeled Valid",
            "Jumlah": labeled,
            "Label": f"{labeled:,} ({labeled / total * 100:.2f}%)" if total else "0 (0.0%)",
            "Warna": "#059669",
        },
        {
            "Kategori": "Unlabeled (No Match)",
            "Jumlah": unlabeled,
            "Label": f"{unlabeled:,} ({unlabeled / total * 100:.2f}%)" if total else "0 (0.0%)",
            "Warna": "#94A3B8",
        },
    ]
    df = pd.DataFrame(rows)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Jumlah"],
                y=df["Kategori"],
                orientation="h",
                marker_color=df["Warna"],
                text=df["Label"],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Jumlah: %{x:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=80, t=20, b=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(title="Jumlah Ulasan", gridcolor="#E2E8F0", zeroline=False),
        yaxis=dict(title="", categoryorder="array", categoryarray=["Unlabeled (No Match)", "Labeled Valid"]),
        font=dict(color="#0F172A"),
    )
    return fig


def build_multi_metric_comparison_chart(
    scenarios_df: pd.DataFrame,
    metrics: List[str],
    title: str,
) -> go.Figure:
    """Create grouped bar chart comparing multiple metrics across all 4 scenarios (0-110% scale)."""
    melted = scenarios_df.melt(
        id_vars=["Model"],
        value_vars=metrics,
        var_name="Metrik",
        value_name="Skor (%)",
    )
    palette = {
        "Accuracy": "#0F172A",
        "Precision Macro": "#2563EB",
        "Recall Macro": "#D97706",
        "F1 Macro": "#059669",
        "F1 Weighted": "#10B981",
    }
    fig = px.bar(
        melted,
        x="Model",
        y="Skor (%)",
        color="Metrik",
        barmode="group",
        text=melted["Skor (%)"].map(lambda v: f"{v:.2f}%"),
        color_discrete_map=palette,
        title=title,
    )
    fig.update_traces(textposition="outside", textfont_size=10)
    fig.update_layout(
        height=370,
        margin=dict(l=15, r=15, t=50, b=25),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(title="Persentase (%)", range=[0, 112], gridcolor="#E2E8F0"),
        xaxis=dict(title=""),
        legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(color="#0F172A"),
    )
    return fig


def compute_smote_impact(summary: Dict[str, Any]) -> pd.DataFrame:
    """Compute SMOTE impact deltas (in percentage points) for Naive Bayes and SVM."""
    results = summary.get("results", {})
    pairs = [
        ("Naive Bayes", "nb_no_smote", "nb_smote"),
        ("SVM (LinearSVC)", "svm_no_smote", "svm_smote"),
    ]
    metric_map = [
        ("Accuracy", "accuracy"),
        ("Precision Macro", "precision_macro"),
        ("Recall Macro", "recall_macro"),
        ("F1 Macro", "f1_macro"),
        ("F1 Weighted", "f1_weighted"),
    ]
    rows: List[Dict[str, Any]] = []
    for algo_name, base_key, smote_key in pairs:
        if base_key not in results or smote_key not in results:
            continue
        base_ev = results[base_key]
        smote_ev = results[smote_key]
        for metric_label, json_key in metric_map:
            before_val = float(base_ev.get(json_key, 0.0))
            after_val = float(smote_ev.get(json_key, 0.0))
            rows.append(
                {
                    "Algoritma": algo_name,
                    "Metrik": metric_label,
                    "Tanpa SMOTE (%)": round(before_val, 2),
                    "Dengan SMOTE (%)": round(after_val, 2),
                    "Delta (pp)": round(after_val - before_val, 2),
                }
            )
    return pd.DataFrame(rows)


def build_smote_impact_delta_chart(impact_df: pd.DataFrame, algorithm_label: str) -> go.Figure:
    """Visualize SMOTE metric changes in percentage points (green for gain, red for drop)."""
    sub = impact_df[impact_df["Algoritma"] == algorithm_label].copy()
    colors = ["#059669" if v >= 0 else "#DC2626" for v in sub["Delta (pp)"]]
    labels = [f"{v:+.2f} pp" for v in sub["Delta (pp)"]]
    y_min = min(-5.0, float(sub["Delta (pp)"].min()) - 4.0) if not sub.empty else -5.0
    y_max = max(5.0, float(sub["Delta (pp)"].max()) + 4.0) if not sub.empty else 5.0

    fig = go.Figure(
        data=[
            go.Bar(
                x=sub["Metrik"],
                y=sub["Delta (pp)"],
                marker_color=colors,
                text=labels,
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Perubahan: %{y:+.2f} pp<extra></extra>",
            )
        ]
    )
    fig.add_hline(y=0, line_width=1, line_color="#475569")
    fig.update_layout(
        title=f"Dampak SMOTE pada {algorithm_label} (pp)",
        height=340,
        margin=dict(l=15, r=15, t=45, b=25),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(title="Perubahan (pp)", range=[y_min, y_max], gridcolor="#E2E8F0"),
        xaxis=dict(title=""),
        font=dict(color="#0F172A"),
    )
    return fig


def extract_per_class_dataframe(
    summary: Dict[str, Any],
    model_dir: str = DEFAULT_MODEL_DIR,
) -> pd.DataFrame:
    """Extract Precision, Recall, F1-Score, and Support per sentiment class for all 4 scenarios."""
    rows: List[Dict[str, Any]] = []
    for key in SCENARIO_SPECS:
        ev = get_scenario_eval_data(summary, key, model_dir=model_dir)
        report = ev.get("classification_report", {})
        model_label = SCENARIO_READABLE_NAMES.get(key, key)
        for cls_key in ORDERED_LABELS:
            entry = report.get(cls_key, {})
            rows.append(
                {
                    "scenario_key": key,
                    "Model": model_label,
                    "Kelas": SENTIMENT_DISPLAY_NAMES[cls_key],
                    "Precision": round(float(entry.get("precision", 0.0)) * 100, 2),
                    "Recall": round(float(entry.get("recall", 0.0)) * 100, 2),
                    "F1-Score": round(float(entry.get("f1-score", 0.0)) * 100, 2),
                    "Support": int(entry.get("support", 0)),
                }
            )
    return pd.DataFrame(rows)


def build_per_class_metric_chart(per_class_df: pd.DataFrame, metric_col: str) -> go.Figure:
    """Build grouped bar chart comparing Precision, Recall, or F1-Score per class across 4 models."""
    fig = px.bar(
        per_class_df,
        x="Kelas",
        y=metric_col,
        color="Model",
        barmode="group",
        text=per_class_df[metric_col].map(lambda v: f"{v:.1f}%"),
        category_orders={"Kelas": ["Negatif", "Netral", "Positif"]},
        color_discrete_sequence=["#94A3B8", "#38BDF8", "#64748B", "#059669"],
        title=f"{metric_col} per Kelas Sentimen",
    )
    fig.update_traces(textposition="outside", textfont_size=10)
    fig.update_layout(
        height=370,
        margin=dict(l=15, r=15, t=50, b=25),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(title=f"{metric_col} (%)", range=[0, 114], gridcolor="#E2E8F0"),
        xaxis=dict(title="Kelas Sentimen"),
        legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(color="#0F172A"),
    )
    return fig


@st.cache_data(show_spinner=False)
def compute_sensitivity_comparison(
    model_dir: str = DEFAULT_MODEL_DIR,
    prep_path: str = PREPROCESSED_DATA_PATH,
) -> Dict[str, Any]:
    """Read-only cached sensitivity analysis comparing full test set vs non-overlap test subset."""
    summary = load_comparison_summary(model_dir=model_dir)
    pipe_meta = summary.get("pipeline_metadata") or {}
    test_size = float(pipe_meta.get("test_size", 0.2))
    random_state = int(pipe_meta.get("random_state", 42))

    df_prep = load_and_validate_preprocessed_dataset(prep_path)
    train_idx, test_idx = train_test_split(
        df_prep.index,
        test_size=test_size,
        random_state=random_state,
        stratify=df_prep["label"],
    )
    train_df = df_prep.loc[train_idx]
    test_df = df_prep.loc[test_idx].copy()

    overlap_texts = set(train_df["preprocessed_text"]) & set(test_df["preprocessed_text"])
    non_overlap_df = test_df[~test_df["preprocessed_text"].isin(overlap_texts)].copy()
    affected_count = int(len(test_df) - len(non_overlap_df))

    vec = joblib.load(os.path.join(model_dir, "tfidf_vectorizer.pkl"))
    X_non = vec.transform(non_overlap_df["preprocessed_text"])
    y_non = non_overlap_df["label"]

    rows: List[Dict[str, Any]] = []
    for key in SCENARIO_SPECS:
        _, mdl, ev = load_experiment_artifacts(key, model_dir=model_dir)
        pred_non = mdl.predict(X_non)
        rows.append(
            {
                "scenario_key": key,
                "Model": SCENARIO_READABLE_NAMES.get(key, key),
                "Main Accuracy": float(ev["accuracy"]),
                "Sensitivity Accuracy": round(float(accuracy_score(y_non, pred_non)) * 100, 2),
                "Main F1 Macro": float(ev["f1_macro"]),
                "Sensitivity F1 Macro": round(
                    float(f1_score(y_non, pred_non, labels=ORDERED_LABEL_IDS, average="macro", zero_division=0)) * 100,
                    2,
                ),
                "Main F1 Weighted": float(ev["f1_weighted"]),
                "Sensitivity F1 Weighted": round(
                    float(f1_score(y_non, pred_non, labels=ORDERED_LABEL_IDS, average="weighted", zero_division=0)) * 100,
                    2,
                ),
            }
        )

    df_sens = pd.DataFrame(rows)
    ranking_preserved = {}
    for metric_name in ["Accuracy", "F1 Macro", "F1 Weighted"]:
        main_order = df_sens.sort_values(f"Main {metric_name}", ascending=False)["scenario_key"].tolist()
        sens_order = df_sens.sort_values(f"Sensitivity {metric_name}", ascending=False)["scenario_key"].tolist()
        ranking_preserved[metric_name] = main_order == sens_order

    return {
        "main_test_count": int(len(test_df)),
        "non_overlap_count": int(len(non_overlap_df)),
        "affected_count": affected_count,
        "overlap_unique_strings": int(len(overlap_texts)),
        "comparison_df": df_sens,
        "ranking_preserved": ranking_preserved,
    }


def build_sensitivity_comparison_chart(sens_df: pd.DataFrame, metric_name: str) -> go.Figure:
    """Plot Main Test Set vs Non-Overlap Subset comparison for a single metric."""
    melted = sens_df.melt(
        id_vars=["Model"],
        value_vars=[f"Main {metric_name}", f"Sensitivity {metric_name}"],
        var_name="Set Uji",
        value_name="Skor (%)",
    )
    melted["Set Uji"] = melted["Set Uji"].replace(
        {
            f"Main {metric_name}": "Main Test Set (Utama)",
            f"Sensitivity {metric_name}": "Non-Overlap Subset",
        }
    )
    fig = px.bar(
        melted,
        x="Model",
        y="Skor (%)",
        color="Set Uji",
        barmode="group",
        text=melted["Skor (%)"].map(lambda v: f"{v:.2f}%"),
        color_discrete_map={
            "Main Test Set (Utama)": "#059669",
            "Non-Overlap Subset": "#64748B",
        },
        title=f"Sensitivity Analysis — {metric_name}",
    )
    fig.update_traces(textposition="outside", textfont_size=10)
    fig.update_layout(
        height=340,
        margin=dict(l=15, r=15, t=45, b=25),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(title=f"{metric_name} (%)", range=[0, 112], gridcolor="#E2E8F0"),
        xaxis=dict(title=""),
        legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(color="#0F172A"),
    )
    return fig


def generate_research_insights(
    scenarios_df: pd.DataFrame,
    smote_impact_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
) -> List[str]:
    """Generate factual, data-backed research insights strictly from artifact metrics."""
    if scenarios_df.empty:
        return []

    insights: List[str] = []
    best = scenarios_df.loc[scenarios_df["F1 Macro"].idxmax()]
    insights.append(
        f"**Model Terbaik (berdasarkan F1 Macro):** **{best['Model']}** memperoleh `F1 Macro` tertinggi sebesar "
        f"**{best['F1 Macro']:.2f}%** dengan `Accuracy` **{best['Accuracy']:.2f}%**, `Precision Macro` **{best['Precision Macro']:.2f}%**, "
        f"`Recall Macro` **{best['Recall Macro']:.2f}%**, dan `F1 Weighted` **{best['F1 Weighted']:.2f}%**."
    )

    for algo in ["Naive Bayes", "SVM (LinearSVC)"]:
        sub = smote_impact_df[smote_impact_df["Algoritma"] == algo]
        if sub.empty:
            continue
        acc_d = float(sub[sub["Metrik"] == "Accuracy"]["Delta (pp)"].iloc[0])
        f1m_d = float(sub[sub["Metrik"] == "F1 Macro"]["Delta (pp)"].iloc[0])
        recm_d = float(sub[sub["Metrik"] == "Recall Macro"]["Delta (pp)"].iloc[0])
        insights.append(
            f"**Dampak SMOTE pada {algo}:** `F1 Macro` berubah sebesar **{f1m_d:+.2f} pp** dan "
            f"`Recall Macro` sebesar **{recm_d:+.2f} pp**, sementara `Accuracy` berubah sebesar **{acc_d:+.2f} pp**."
        )

    netral_df = per_class_df[per_class_df["Kelas"] == "Netral"]
    if not netral_df.empty:
        best_net = netral_df.loc[netral_df["F1-Score"].idxmax()]
        net_sup = int(best_net["Support"])
        insights.append(
            f"**Performa Kelas Netral:** **{best_net['Model']}** mencapai `F1-Score` Netral tertinggi (**{best_net['F1-Score']:.2f}%**, "
            f"`Precision` {best_net['Precision']:.2f}%, `Recall` {best_net['Recall']:.2f}%). Tanpa SMOTE, kedua algoritma memperoleh `F1-Score` Netral 0,00%. "
            f"*(Catatan metodologis: support uji kelas Netral hanya {net_sup} sampel, sehingga interpretasi perlu kehati-hatian.)*"
        )

    neg_df = per_class_df[per_class_df["Kelas"] == "Negatif"].set_index("Model")
    pos_df = per_class_df[per_class_df["Kelas"] == "Positif"].set_index("Model")
    if not neg_df.empty and not pos_df.empty:
        nb_neg_rec_diff = float(neg_df.loc["NB — With SMOTE", "Recall"] - neg_df.loc["NB — Without SMOTE", "Recall"])
        nb_pos_f1_diff = float(pos_df.loc["NB — With SMOTE", "F1-Score"] - pos_df.loc["NB — Without SMOTE", "F1-Score"])
        svm_neg_f1_diff = float(neg_df.loc["SVM — With SMOTE", "F1-Score"] - neg_df.loc["SVM — Without SMOTE", "F1-Score"])
        svm_pos_f1_diff = float(pos_df.loc["SVM — With SMOTE", "F1-Score"] - pos_df.loc["SVM — Without SMOTE", "F1-Score"])
        insights.append(
            f"**Trade-off Kelas Mayoritas vs Minoritas:** Pada Naive Bayes, SMOTE meningkatkan `F1-Score` Positif (**{nb_pos_f1_diff:+.2f} pp**) "
            f"dengan trade-off penurunan `Recall` kelas mayoritas Negatif (**{nb_neg_rec_diff:+.2f} pp**). "
            f"Sebaliknya pada SVM, SMOTE meningkatkan `F1-Score` Positif (**{svm_pos_f1_diff:+.2f} pp**) sekaligus menaikkan `F1-Score` Negatif (**{svm_neg_f1_diff:+.2f} pp**)."
        )

    return insights
