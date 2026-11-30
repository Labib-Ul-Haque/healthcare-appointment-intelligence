"""Light clinical styling and chart theme helpers for the Healthcare Appointment UI."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st


CLINICAL_PALETTE = {
    "primary": "#0F766E",       # Deep clinical teal
    "secondary": "#1D4ED8",     # Calm medical blue
    "accent": "#0284C7",        # Sky slate
    "danger": "#DC2626",        # No-show / High risk coral-red
    "warning": "#D97706",       # Medium risk amber
    "success": "#059669",       # Attendance / Low risk emerald
    "bg_canvas": "#F6F9FB",     # Soft clinical off-white
    "card_bg": "#FFFFFF",
    "text_primary": "#102A43",
    "text_muted": "#486581",
    "border": "#D9E2EC",
}

CLINICAL_CSS = """
<style>
    .stApp {
        background-color: #F6F9FB;
        color: #102A43;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #D9E2EC;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #D9E2EC;
        border-left: 4px solid #0F766E;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 1px 3px rgba(16, 42, 67, 0.05);
    }
    div[data-testid="stMetric"] label {
        color: #486581;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #102A43;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }
    .clinical-hero {
        background: linear-gradient(125deg, #0F4C5C 0%, #0F766E 60%, #14919B 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 12px rgba(15, 76, 92, 0.14);
    }
    .clinical-hero .badge {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.16);
        color: #E6FFFA;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .clinical-hero h1 {
        color: #FFFFFF;
        font-size: 1.65rem;
        margin: 0 0 0.25rem 0;
        font-weight: 700;
    }
    .clinical-hero p {
        color: #E6FFFA;
        margin: 0;
        font-size: 0.94rem;
    }
    .filter-pill {
        background-color: #E6FFFA;
        color: #0F4C5C;
        border: 1px solid #99F6E4;
        border-radius: 8px;
        padding: 0.5rem 0.85rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    div[data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #D9E2EC;
    }
    button[data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #D9E2EC;
        border-bottom: none;
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        color: #486581;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #0F766E;
        color: #FFFFFF;
        border-color: #0F766E;
    }
</style>
"""


def apply_clinical_theme() -> None:
    """Inject light clinical CSS styling into the Streamlit app."""
    st.markdown(CLINICAL_CSS, unsafe_allow_html=True)


def render_clinical_header(total_records: int, filtered_records: int) -> None:
    """Render the top clinical banner and active cohort summary pill."""
    st.markdown(
        """
        <div class="clinical-hero">
            <div class="badge">Clinical Operations &amp; Patient Flow</div>
            <h1>Healthcare Appointment Intelligence System</h1>
            <p>Attendance analytics, booking lead-time diagnostics, and ML-powered patient outreach triage.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="filter-pill">Active Cohort: <strong>{filtered_records:,}</strong> of <strong>{total_records:,}</strong> validated clinic appointments</div>',
        unsafe_allow_html=True,
    )


def style_clinical_chart(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply clean, light clinical styling to a Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#102A43", "size": 12},
        title={"font": {"size": 15, "color": "#102A43"}, "x": 0.01},
        margin={"l": 18, "r": 18, "t": 48, "b": 18},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        hoverlabel={"bgcolor": "#FFFFFF", "font_color": "#102A43"},
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", tickfont={"color": "#486581"})
    fig.update_yaxes(showgrid=True, gridcolor="#EDF2F7", linecolor="#CBD5E1", tickfont={"color": "#486581"})
    return fig