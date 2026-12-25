"""Streamlit application entry point.

Contains only page configuration, theme injection, sidebar branding, and navigation.
All research logic lives in dedicated modules under src/.
"""

import streamlit as st

from src.config.logging_config import get_logger
from src.ui.components import render_sidebar_brand
from src.ui.navigation import build_navigation
from src.ui.theme import inject_custom_css


logger = get_logger("app")


def main() -> None:
    """Initialize and run the Streamlit research dashboard."""
    st.set_page_config(
        page_title="C-Access Sentiment Analysis",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    render_sidebar_brand(
        app_title="C-Access Sentiment Research",
        subtitle="Naive Bayes & SVM dengan SMOTE (InSet Lexicon)",
    )
    navigation = build_navigation()
    navigation.run()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - top-level UI guard
        logger.exception("Unhandled application error: %s", exc)
        st.error(
            "Terjadi kesalahan pada aplikasi. Periksa log pada artifacts/logs/application.log."
        )
