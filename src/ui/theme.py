"""UI design tokens and CSS theme for Modern Academic Analytics Dashboard."""

from dataclasses import dataclass
import streamlit as st


@dataclass(frozen=True)
class ColorPalette:
    """Academic navy, blue, white, and slate color tokens."""

    navy_primary: str = "#0F172A"
    navy_secondary: str = "#1E293B"
    blue_accent: str = "#1D4ED8"
    blue_hover: str = "#1E40AF"
    blue_soft: str = "#EFF6FF"
    white_surface: str = "#FFFFFF"
    slate_bg: str = "#F8FAFC"
    slate_border: str = "#CBD5E1"
    slate_text: str = "#334155"
    slate_muted: str = "#64748B"
    status_success: str = "#0F766E"
    status_success_bg: str = "#F0FDFA"
    status_warning: str = "#B45309"
    status_warning_bg: str = "#FFFBEB"
    status_pending: str = "#475569"
    status_pending_bg: str = "#F1F5F9"


PALETTE = ColorPalette()


def get_custom_css() -> str:
    """Return CSS rules aligned with docs/DESIGN_SYSTEM.md."""
    p = PALETTE
    return f"""
    <style>
        /* Global app surface */
        .stApp {{
            background-color: {p.slate_bg};
            color: {p.slate_text};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        /* Sidebar styling */
        [data-testid="stSidebar"] {{
            background-color: {p.navy_primary};
            border-right: 1px solid {p.navy_secondary};
        }}
        [data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}
        [data-testid="stSidebar"] .sidebar-brand {{
            padding: 0.75rem 0.5rem 1rem 0.5rem;
            border-bottom: 1px solid {p.navy_secondary};
            margin-bottom: 0.75rem;
        }}
        [data-testid="stSidebar"] .sidebar-brand-title {{
            font-size: 1rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.01em;
            margin-bottom: 0.25rem;
        }}
        [data-testid="stSidebar"] .sidebar-brand-sub {{
            font-size: 0.78rem;
            color: #94A3B8;
            line-height: 1.4;
        }}

        /* Main container spacing */
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }}

        /* Page header */
        .academic-header {{
            background-color: {p.white_surface};
            border: 1px solid {p.slate_border};
            border-left: 4px solid {p.blue_accent};
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }}
        .academic-header-top {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.5rem;
        }}
        .academic-header-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {p.navy_primary};
            margin: 0;
            line-height: 1.25;
        }}
        .academic-header-subtitle {{
            font-size: 0.94rem;
            color: {p.slate_muted};
            margin: 0;
            line-height: 1.55;
        }}

        /* Badges */
        .badge-group {{
            display: inline-flex;
            gap: 0.5rem;
            align-items: center;
        }}
        .badge {{
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            letter-spacing: 0.01em;
        }}
        .badge-phase {{
            background-color: {p.blue_soft};
            color: {p.blue_accent};
            border: 1px solid #BFDBFE;
        }}
        .badge-pending {{
            background-color: {p.status_pending_bg};
            color: {p.status_pending};
            border: 1px solid {p.slate_border};
        }}
        .badge-ready {{
            background-color: {p.status_success_bg};
            color: {p.status_success};
            border: 1px solid #99F6E4;
        }}

        /* Cards */
        .academic-card {{
            background-color: {p.white_surface};
            border: 1px solid {p.slate_border};
            border-radius: 10px;
            padding: 1.05rem 1.15rem;
            margin-bottom: 1rem;
            min-height: 118px;
        }}
        .academic-card-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: {p.slate_muted};
            margin-bottom: 0.35rem;
            overflow-wrap: break-word;
        }}
        .academic-card-value {{
            font-size: 1.08rem;
            font-weight: 700;
            color: {p.navy_primary};
            margin-bottom: 0.25rem;
            overflow-wrap: break-word;
            line-height: 1.3;
        }}
        .academic-card-caption {{
            font-size: 0.8rem;
            color: {p.slate_muted};
            line-height: 1.45;
            overflow-wrap: break-word;
        }}

        /* Empty state */
        .empty-state-box {{
            background-color: {p.white_surface};
            border: 1px dashed {p.slate_border};
            border-radius: 10px;
            padding: 2rem 1.75rem;
            margin: 1rem 0;
        }}
        .empty-state-tag {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {p.blue_accent};
            background-color: {p.blue_soft};
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            margin-bottom: 0.75rem;
        }}
        .empty-state-title {{
            font-size: 1.12rem;
            font-weight: 700;
            color: {p.navy_primary};
            margin-bottom: 0.45rem;
        }}
        .empty-state-desc {{
            font-size: 0.92rem;
            color: {p.slate_text};
            line-height: 1.6;
            margin-bottom: 0.9rem;
        }}
        .empty-state-meta {{
            font-size: 0.84rem;
            color: {p.slate_muted};
            background-color: {p.slate_bg};
            border: 1px solid {p.slate_border};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            line-height: 1.55;
        }}

        /* Notice callouts */
        .notice-box {{
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin: 0.75rem 0 1rem 0;
            font-size: 0.88rem;
            line-height: 1.55;
        }}
        .notice-info {{
            background-color: {p.blue_soft};
            border: 1px solid #BFDBFE;
            color: {p.navy_secondary};
        }}
        .notice-warning {{
            background-color: {p.status_warning_bg};
            border: 1px solid #FDE68A;
            color: #78350F;
        }}
        .notice-title {{
            font-weight: 700;
            margin-bottom: 0.25rem;
        }}

        /* Pipeline table rows */
        .pipeline-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.75rem 1rem;
            border-bottom: 1px solid #E2E8F0;
            background-color: {p.white_surface};
        }}
        .pipeline-row:first-child {{
            border-top-left-radius: 10px;
            border-top-right-radius: 10px;
        }}
        .pipeline-row:last-child {{
            border-bottom: none;
            border-bottom-left-radius: 10px;
            border-bottom-right-radius: 10px;
        }}
        .pipeline-title {{
            font-weight: 600;
            font-size: 0.92rem;
            color: {p.navy_primary};
        }}
        .pipeline-desc {{
            font-size: 0.82rem;
            color: {p.slate_muted};
        }}
    </style>
    """


def inject_custom_css() -> None:
    """Inject the academic dashboard CSS into the active Streamlit page."""
    st.markdown(get_custom_css(), unsafe_allow_html=True)
