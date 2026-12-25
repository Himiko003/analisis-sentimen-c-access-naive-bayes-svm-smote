"""Reusable UI components for the C-Access Sentiment Analysis dashboard."""

from html import escape
from typing import Iterable, Sequence, Tuple
import streamlit as st

from src.artifacts.manager import StageStatus


def render_sidebar_brand(app_title: str, subtitle: str) -> None:
    """Render clean academic branding inside the Streamlit sidebar."""
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">{escape(app_title)}</div>
            <div class="sidebar-brand-sub">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    phase_label: str = "",
    status_label: str = "Belum Tersedia",
    is_ready: bool = False,
    show_phase: bool = False,
) -> None:
    """Render standardized academic page header with optional phase and status badges."""
    status_class = "badge-ready" if is_ready else "badge-pending"
    phase_badge = (
        f'<span class="badge badge-phase">{escape(phase_label)}</span>'
        if show_phase and phase_label
        else ""
    )
    html = (
        '<div class="academic-header">'
        '<div class="academic-header-top">'
        f'<h1 class="academic-header-title">{escape(title)}</h1>'
        f'<div class="badge-group">{phase_badge}<span class="badge {status_class}">{escape(status_label)}</span></div>'
        '</div>'
        f'<p class="academic-header-subtitle">{escape(subtitle)}</p>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_empty_state(
    title: str,
    description: str,
    next_action: str,
    expected_output: str,
) -> None:
    """Render an honest empty state when research stage artifacts are not yet available."""
    st.markdown(
        f"""
        <div class="empty-state-box">
            <div class="empty-state-tag">Empty State — Menunggu Eksekusi Tahapan</div>
            <div class="empty-state-title">{escape(title)}</div>
            <div class="empty-state-desc">{escape(description)}</div>
            <div class="empty-state-meta">
                <strong>Langkah Selanjutnya:</strong> {escape(next_action)}<br/>
                <strong>Output yang Akan Ditampilkan:</strong> {escape(expected_output)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_methodology_notice(
    title: str,
    message: str,
    variant: str = "info",
) -> None:
    """Render a research integrity or methodology reminder callout."""
    css_class = "notice-warning" if variant == "warning" else "notice-info"
    st.markdown(
        f"""
        <div class="notice-box {css_class}">
            <div class="notice-title">{escape(title)}</div>
            <div>{escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_cards(cards: Sequence[Tuple[str, str, str]]) -> None:
    """Render a responsive row of informational cards (label, value, caption)."""
    if not cards:
        return
    cols = st.columns(len(cards))
    for col, (label, value, caption) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="academic-card">
                    <div class="academic-card-label">{escape(label)}</div>
                    <div class="academic-card-value">{escape(value)}</div>
                    <div class="academic-card-caption">{escape(caption)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_pipeline_tracker(
    statuses: Iterable[StageStatus],
    show_phase: bool = False,
) -> None:
    """Render a structured list showing readiness of every research pipeline stage."""
    rows_html: list[str] = ['<div style="border:1px solid #CBD5E1; border-radius:10px; overflow:hidden;">']
    for stage in statuses:
        badge_cls = "badge-ready" if stage.exists and not stage.stale else "badge-pending"
        phase_badge = (
            f'<span class="badge badge-phase">{escape(stage.phase)}</span>'
            if show_phase and stage.phase
            else ""
        )
        row = (
            '<div class="pipeline-row">'
            '<div>'
            f'<div class="pipeline-title">{escape(stage.title)}</div>'
            f'<div class="pipeline-desc">{escape(stage.description)}</div>'
            '</div>'
            '<div class="badge-group">'
            f'{phase_badge}'
            f'<span class="badge {badge_cls}">{escape(stage.status_label)}</span>'
            '</div>'
            '</div>'
        )
        rows_html.append(row)
    rows_html.append("</div>")
    st.markdown("".join(rows_html), unsafe_allow_html=True)
