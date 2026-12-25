"""Navigation registry for the 8-page research dashboard."""

from dataclasses import dataclass
from typing import Callable, List
import streamlit as st

from src.ui.pages import (
    dataset_crawling,
    evaluation_comparison,
    overview,
    preprocessing_advanced,
    preprocessing_initial,
    sentiment_labeling,
    training_experiment,
    visualization,
)


@dataclass(frozen=True)
class PageSpec:
    """Metadata and renderer reference for a Streamlit page."""

    title: str
    url_path: str
    section: str
    renderer: Callable[[], None]
    default: bool = False


PAGE_SPECS: List[PageSpec] = [
    PageSpec(
        title="Dashboard Overview",
        url_path="overview",
        section="Ringkasan",
        renderer=overview.render,
        default=True,
    ),
    PageSpec(
        title="Dataset & Crawling",
        url_path="dataset-crawling",
        section="Akuisisi & Teks",
        renderer=dataset_crawling.render,
    ),
    PageSpec(
        title="Preprocessing Awal",
        url_path="preprocessing-awal",
        section="Akuisisi & Teks",
        renderer=preprocessing_initial.render,
    ),
    PageSpec(
        title="Pelabelan Sentimen",
        url_path="pelabelan-sentimen",
        section="Akuisisi & Teks",
        renderer=sentiment_labeling.render,
    ),
    PageSpec(
        title="Preprocessing Lanjutan",
        url_path="preprocessing-lanjutan",
        section="Akuisisi & Teks",
        renderer=preprocessing_advanced.render,
    ),
    PageSpec(
        title="Training & Experiment",
        url_path="training-experiment",
        section="Pemodelan & Evaluasi",
        renderer=training_experiment.render,
    ),
    PageSpec(
        title="Evaluation & Comparison",
        url_path="evaluation-comparison",
        section="Pemodelan & Evaluasi",
        renderer=evaluation_comparison.render,
    ),
    PageSpec(
        title="Visualization",
        url_path="visualization",
        section="Pemodelan & Evaluasi",
        renderer=visualization.render,
    ),
]


def build_navigation():
    """Build grouped st.navigation object from PAGE_SPECS."""
    grouped: dict[str, list] = {}
    for spec in PAGE_SPECS:
        page = st.Page(
            spec.renderer,
            title=spec.title,
            url_path=spec.url_path,
            default=spec.default,
        )
        grouped.setdefault(spec.section, []).append(page)
    return st.navigation(grouped)
