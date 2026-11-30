"""Healthcare Appointment Intelligence System — Light Clinical Streamlit Dashboard."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.appointment_analytics import (
    compute_kpi_summary,
    get_department_summary,
    get_hourly_patterns,
    get_monthly_trends,
    get_waiting_time_distribution,
    get_weekday_patterns,
)
from src.data_validation import validate_appointments_df
from src.database import AppointmentDatabase
from src.no_show_model import (
    DEFAULT_MODEL_PATH,
    load_trained_model,
    score_appointments,
    train_no_show_model,
)

SAMPLE_CSV_PATH = Path("data/sample_appointments.csv")

CLINICAL_PALETTE = {
    "primary": "#0F766E",
    "secondary": "#1D4ED8",
    "accent": "#0284C7",
    "danger": "#DC2626",
    "warning": "#D97706",
    "success": "#059669",
}

CLINICAL_CSS = """
<style>
    header[data-testid="stHeader"] {
        background-color: #F6F9FB !important;
        border-bottom: 1px solid #E2E8F0 !important;
    }
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"],
    div[data-testid="stStatusWidget"] {
        background-color: #F6F9FB !important;
        color: #102A43 !important;
    }
    .stApp, .stApp p, .stApp span, .stApp label, .stApp div {
        color: #102A43;
        opacity: 1 !important;
    }
    .stApp {
        background-color: #F6F9FB !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #D9E2EC !important;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #102A43 !important;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-testid="stDateInput"] input {
        background-color: #F8FAFC !important;
        border-color: #CBD5E1 !important;
        color: #102A43 !important;
    }
    span[data-baseweb="tag"] {
        background-color: #CCFBF1 !important;
        color: #0F4C5C !important;
        border: 1px solid #5EEAD4 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        max-width: 100% !important;
    }
    span[data-baseweb="tag"] span {
        color: #0F4C5C !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    span[data-baseweb="tag"] svg {
        color: #0F4C5C !important;
        fill: #0F4C5C !important;
        flex-shrink: 0 !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] ul,
    div[data-baseweb="popover"] li,
    div[data-baseweb="calendar"] {
        background-color: #FFFFFF !important;
        color: #102A43 !important;
    }
    div[data-testid="stExpander"] details,
    div[data-testid="stExpander"] summary {
        background-color: #FFFFFF !important;
        color: #102A43 !important;
        border-color: #E2E8F0 !important;
    }
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 1px dashed #94A3B8 !important;
        color: #102A43 !important;
    }
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] div {
        color: #102A43 !important;
    }
    section[data-testid="stFileUploaderDropzone"] button,
    section[data-testid="stSidebar"] button {
        background-color: #EEF2F6 !important;
        color: #102A43 !important;
        border: 1px solid #CBD5E1 !important;
    }
    div[data-testid="stAlert"] {
        background-color: #E6FFFA !important;
        border: 1px solid #5EEAD4 !important;
        border-left: 4px solid #0F766E !important;
        border-radius: 8px !important;
    }
    div[data-testid="stAlert"],
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] strong,
    div[data-testid="stAlert"] div {
        color: #0F4C5C !important;
    }
    .block-container {
        padding-top: 2.6rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }

    /* Full text without ellipsis regardless of length or width */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #D9E2EC !important;
        border-left: 4px solid #0F766E !important;
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
        box-shadow: 0 1px 3px rgba(16, 42, 67, 0.05);
        overflow: visible !important;
        min-width: 0 !important;
    }
    div[data-testid="stMetric"] *,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: break-word !important;
        overflow-wrap: anywhere !important;
        max-width: 100% !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
        color: #102A43 !important;
        font-size: 0.72rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.02em;
        line-height: 1.25 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
        color: #102A43 !important;
        font-size: clamp(1.1rem, 1.35vw, 1.45rem) !important;
        font-weight: 700 !important;
        line-height: 1.25 !important;
        font-variant-numeric: tabular-nums;
    }

    .clinical-hero {
        background: linear-gradient(125deg, #0F4C5C 0%, #0F766E 65%, #14919B 100%);
        padding: 1.35rem 1.7rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(15, 76, 92, 0.14);
    }
    .clinical-hero, .clinical-hero h1, .clinical-hero p, .clinical-hero .badge {
        color: #FFFFFF !important;
    }
    .clinical-hero .badge {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.18);
        color: #FFFFFF !important;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .clinical-hero h1 {
        font-size: 1.6rem;
        margin: 0 0 0.25rem 0;
        font-weight: 700;
    }
    .clinical-hero p {
        color: #E6FFFA !important;
        margin: 0;
        font-size: 0.94rem;
    }
    .filter-pill {
        background-color: #E6FFFA !important;
        color: #0F4C5C !important;
        border: 1px solid #5EEAD4 !important;
        border-radius: 8px;
        padding: 0.5rem 0.9rem;
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .filter-pill strong {
        color: #0F4C5C !important;
    }

    div[data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 2px solid #CBD5E1;
        padding-bottom: 0.25rem;
    }
    button[data-baseweb="tab"] {
        background-color: #EEF2F6 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 0.55rem 1.05rem !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"] p,
    button[data-baseweb="tab"] span,
    button[data-baseweb="tab"] div {
        color: #1E293B !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #0F766E !important;
        border-color: #0F766E !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p,
    button[data-baseweb="tab"][aria-selected="true"] span,
    button[data-baseweb="tab"][aria-selected="true"] div {
        color: #FFFFFF !important;
    }

    /* Chart card container with dedicated header & clear modebar */
    .chart-card {
        background-color: #FFFFFF !important;
        border: 1px solid #D9E2EC !important;
        border-radius: 10px;
        padding: 0.85rem 0.95rem 0.35rem 0.95rem;
        box-shadow: 0 1px 3px rgba(16, 42, 67, 0.05);
        margin-bottom: 0.75rem;
    }
    .chart-title {
        color: #102A43 !important;
        font-size: 0.98rem !important;
        font-weight: 700 !important;
        line-height: 1.3 !important;
        margin: 0 0 0.35rem 0 !important;
        padding-right: 140px;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    div[data-testid="stPlotlyChart"] .modebar-container {
        top: 2px !important;
        right: 4px !important;
    }
    div[data-testid="stPlotlyChart"] .modebar {
        background-color: rgba(255, 255, 255, 0.95) !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 6px !important;
    }
</style>
"""


def apply_clinical_theme() -> None:
    st.markdown(CLINICAL_CSS, unsafe_allow_html=True)


def render_clinical_header(total_records: int, filtered_records: int) -> None:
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


def render_chart_card_header(title: str) -> None:
    st.markdown(f'<div class="chart-title">{title}</div>', unsafe_allow_html=True)


def style_clinical_chart(fig: go.Figure, height: int = 360, legend_bottom: bool = False) -> go.Figure:
    legend_cfg = (
        {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "left",
            "x": 0.0,
            "font": {"color": "#102A43", "size": 11},
        }
        if legend_bottom
        else {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.0,
            "font": {"color": "#102A43", "size": 11},
        }
    )
    fig.update_layout(
        title=None,
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#102A43", "size": 12},
        margin={
            "l": 16,
            "r": 24,
            "t": 36 if not legend_bottom else 28,
            "b": 68 if legend_bottom else 28,
        },
        legend=legend_cfg,
        hoverlabel={"bgcolor": "#FFFFFF", "font_color": "#102A43"},
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", tickfont={"color": "#334E68"})
    fig.update_yaxes(showgrid=True, gridcolor="#EDF2F7", linecolor="#CBD5E1", tickfont={"color": "#334E68"})
    return fig


st.set_page_config(
    page_title="Healthcare Appointment Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_db() -> AppointmentDatabase:
    return AppointmentDatabase()


def load_initial_data(db: AppointmentDatabase) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    existing = db.fetch_appointments()
    if not existing.empty:
        return existing, pd.DataFrame(), [], []
    if SAMPLE_CSV_PATH.exists():
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
        val = validate_appointments_df(raw_df)
        if val.is_valid:
            db.upsert_appointments(val.valid_df)
            db.log_ingestion(
                source_name=str(SAMPLE_CSV_PATH),
                total_rows=len(raw_df),
                valid_rows=len(val.valid_df),
                rejected_rows=len(val.rejected_df),
                warnings=val.warnings,
            )
        return val.valid_df, val.rejected_df, val.errors, val.warnings
    return pd.DataFrame(), pd.DataFrame(), ["No sample dataset found."], []


def apply_filters(
    df: pd.DataFrame,
    departments: list[str],
    age_groups: list[str],
    reminders: list[str],
    statuses: list[str],
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> pd.DataFrame:
    if df.empty:
        return df
    filtered = df.copy()
    if departments:
        filtered = filtered[filtered["department"].isin(departments)]
    if age_groups:
        filtered = filtered[filtered["age_group"].isin(age_groups)]
    if reminders:
        filtered = filtered[filtered["reminder_status"].isin(reminders)]
    if statuses:
        filtered = filtered[filtered["status"].isin(statuses)]
    if date_range is not None and len(date_range) == 2:
        start_d, end_d = date_range
        appt_dates = pd.to_datetime(filtered["appointment_date"], errors="coerce")
        filtered = filtered[(appt_dates >= start_d) & (appt_dates <= end_d)]
    return filtered.reset_index(drop=True)


def main() -> None:
    apply_clinical_theme()
    db = get_db()
    valid_df, rejected_df, errors, warnings = load_initial_data(db)
    if errors and valid_df.empty:
        st.error(" / ".join(errors))
        return

    with st.sidebar:
        st.markdown("### 🩺 Clinic Cohort Filters")
        dept_options = sorted(valid_df["department"].dropna().unique().tolist())
        age_options = sorted(valid_df["age_group"].dropna().unique().tolist())
        reminder_options = sorted(valid_df["reminder_status"].dropna().unique().tolist())
        status_options = sorted(valid_df["status"].dropna().unique().tolist())

        with st.expander("Clinical Scope", expanded=True):
            selected_depts = st.multiselect("Specialty Department", dept_options, default=dept_options)
            selected_ages = st.multiselect("Patient Age Group", age_options, default=age_options)

        with st.expander("Schedule & Outreach", expanded=True):
            selected_reminders = st.multiselect("Reminder Channel", reminder_options, default=reminder_options)
            selected_statuses = st.multiselect("Visit Outcome", status_options, default=status_options)
            min_date = pd.to_datetime(valid_df["appointment_date"]).min()
            max_date = pd.to_datetime(valid_df["appointment_date"]).max()
            selected_dates = st.date_input(
                "Appointment Window",
                value=(min_date.date(), max_date.date()),
                min_value=min_date.date(),
                max_value=max_date.date(),
            )

        st.divider()
        st.markdown("### 📥 Data Ingestion")
        uploaded_file = st.file_uploader("Import Clinic CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                uploaded_raw = pd.read_csv(uploaded_file)
                val_res = validate_appointments_df(uploaded_raw)
                rejected_df = val_res.rejected_df
                warnings = val_res.warnings
                if val_res.errors:
                    for err in val_res.errors:
                        st.error(err)
                else:
                    saved_count = db.upsert_appointments(val_res.valid_df)
                    db.log_ingestion(
                        source_name=uploaded_file.name,
                        total_rows=len(uploaded_raw),
                        valid_rows=len(val_res.valid_df),
                        rejected_rows=len(val_res.rejected_df),
                        warnings=val_res.warnings,
                    )
                    st.success(f"Validated & stored {saved_count:,} records.")
                    valid_df = db.fetch_appointments()
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV: {exc}")

        if st.button("Reset Sample Cohort", use_container_width=True):
            if SAMPLE_CSV_PATH.exists():
                sample_raw = pd.read_csv(SAMPLE_CSV_PATH)
                val_res = validate_appointments_df(sample_raw)
                db.clear_appointments()
                db.upsert_appointments(val_res.valid_df)
                valid_df = db.fetch_appointments()
                rejected_df = val_res.rejected_df
                st.success("Restored 6,000 synthetic clinic appointments.")

    date_bounds = (
        (pd.Timestamp(selected_dates[0]), pd.Timestamp(selected_dates[1]))
        if isinstance(selected_dates, (list, tuple)) and len(selected_dates) == 2
        else None
    )
    filtered_df = apply_filters(
        valid_df,
        departments=selected_depts,
        age_groups=selected_ages,
        reminders=selected_reminders,
        statuses=selected_statuses,
        date_range=date_bounds,
    )

    render_clinical_header(total_records=len(valid_df), filtered_records=len(filtered_df))
    for warn in warnings:
        st.warning(warn)
    if filtered_df.empty:
        st.info("No appointment records match the current filter selection.")
        return

    kpis = compute_kpi_summary(filtered_df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Scheduled Visits", f"{kpis['total_appointments']:,}")
    c2.metric("Attendance", f"{kpis['attendance_rate_pct']}%")
    c3.metric("No-Show Rate", f"{kpis['no_show_rate_pct']}%")
    c4.metric("Cancellations", f"{kpis['cancellation_rate_pct']}%")
    c5.metric("Avg Lead Time", f"{kpis['avg_waiting_days']} d")

    st.write("")
    tab_flow, tab_drivers, tab_triage, tab_audit = st.tabs([
        "Clinic Flow & Trends",
        "Lead-Time & Schedule Drivers",
        "Patient Outreach Triage (ML)",
        "Data Audit & Export",
    ])

    with tab_flow:
        dept_df = get_department_summary(filtered_df)
        monthly_df = get_monthly_trends(filtered_df)
        col_left, col_right = st.columns(2)
        with col_left:
            render_chart_card_header("No-Show Rate (%) by Clinical Specialty")
            max_dept_rate = float(dept_df["no_show_rate_pct"].max()) if not dept_df.empty else 40.0
            fig_dept = px.bar(
                dept_df.sort_values("no_show_rate_pct", ascending=True),
                x="no_show_rate_pct",
                y="department",
                orientation="h",
                text="no_show_rate_pct",
                labels={"no_show_rate_pct": "No-Show Rate (%)", "department": ""},
                color="no_show_rate_pct",
                color_continuous_scale=["#99F6E4", "#0F766E", "#DC2626"],
            )
            fig_dept.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
            fig_dept.update_xaxes(range=[0, max(max_dept_rate * 1.18, 10.0)])
            fig_dept.update_coloraxes(showscale=False)
            st.plotly_chart(style_clinical_chart(fig_dept, height=365), use_container_width=True)

        with col_right:
            render_chart_card_header("Monthly Attendance vs. Missed Visit Rate (%)")
            fig_month = px.line(
                monthly_df,
                x="appointment_month",
                y=["attendance_rate_pct", "no_show_rate_pct"],
                markers=True,
                labels={"value": "Rate (%)", "appointment_month": "Month", "variable": "Metric"},
                color_discrete_map={
                    "attendance_rate_pct": CLINICAL_PALETTE["primary"],
                    "no_show_rate_pct": CLINICAL_PALETTE["danger"],
                },
            )
            st.plotly_chart(style_clinical_chart(fig_month, height=365, legend_bottom=True), use_container_width=True)

        st.markdown("#### Specialty Utilization & Attendance Breakdown")
        st.dataframe(
            dept_df.rename(columns={
                "department": "Department",
                "total_appointments": "Total Visits",
                "completed": "Completed",
                "cancelled": "Cancelled",
                "no_shows": "No-Shows",
                "attendance_rate_pct": "Attendance (%)",
                "no_show_rate_pct": "No-Show (%)",
                "avg_waiting_days": "Avg Lead Time (d)",
            }),
            use_container_width=True,
            hide_index=True,
        )

    with tab_drivers:
        wait_df = get_waiting_time_distribution(filtered_df)
        weekday_df = get_weekday_patterns(filtered_df)
        hourly_df = get_hourly_patterns(filtered_df)

        render_chart_card_header("No-Show Rate Escalation Across Booking Lead-Time Windows")
        fig_wait = px.bar(
            wait_df,
            x="wait_bucket",
            y="no_show_rate_pct",
            text="no_show_rate_pct",
            labels={"wait_bucket": "Booking-to-Visit Lead Time", "no_show_rate_pct": "No-Show Rate (%)"},
            color="no_show_rate_pct",
            color_continuous_scale=["#CCFBF1", "#0284C7", "#DC2626"],
        )
        fig_wait.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
        fig_wait.update_coloraxes(showscale=False)
        st.plotly_chart(style_clinical_chart(fig_wait, height=350), use_container_width=True)

        col_w, col_h = st.columns(2)
        with col_w:
            render_chart_card_header("Missed Visit Rate (%) by Day of Week")
            fig_week = px.bar(
                weekday_df,
                x="appointment_weekday",
                y="no_show_rate_pct",
                labels={"no_show_rate_pct": "No-Show Rate (%)", "appointment_weekday": ""},
                color_discrete_sequence=[CLINICAL_PALETTE["accent"]],
            )
            st.plotly_chart(style_clinical_chart(fig_week, height=350), use_container_width=True)

        with col_h:
            render_chart_card_header("Clinic Visit Volume Across Operating Hours")
            fig_hour = px.area(
                hourly_df,
                x="hour_label",
                y="total_appointments",
                markers=True,
                labels={"total_appointments": "Scheduled Visits", "hour_label": "Appointment Hour"},
                color_discrete_sequence=[CLINICAL_PALETTE["primary"]],
            )
            st.plotly_chart(style_clinical_chart(fig_hour, height=350), use_container_width=True)

    with tab_triage:
        ctrl_col, info_col = st.columns([1, 2.2])
        with ctrl_col:
            model_choice = st.selectbox(
                "Risk Scoring Model",
                options=["random_forest", "logistic_regression"],
                format_func=lambda x: "Random Forest Classifier" if x == "random_forest" else "Logistic Regression",
            )
            train_clicked = st.button("Train & Refresh Risk Model", type="primary", use_container_width=True)

        with info_col:
            st.info(
                "Patients flagged as **High Risk (≥60%)** or **Medium Risk (35–59%)** can be prioritized "
                "for pre-visit phone confirmation or SMS reminders."
            )

        bundle = load_trained_model(DEFAULT_MODEL_PATH)
        if train_clicked:
            with st.spinner("Fitting classification pipeline on validated cohort..."):
                _, report = train_no_show_model(
                    valid_df,
                    model_type=model_choice,
                    save_path=DEFAULT_MODEL_PATH,
                )
            bundle = load_trained_model(DEFAULT_MODEL_PATH)
            st.success(f"Model updated using {report.test_size:,} hold-out validation records.")

        if bundle is not None:
            metrics = bundle.get("metrics", {})
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("Accuracy", f"{metrics.get('accuracy', 0.0):.1%}")
            mc2.metric("Precision", f"{metrics.get('precision', 0.0):.1%}")
            mc3.metric("Recall", f"{metrics.get('recall', 0.0):.1%}")
            mc4.metric("F1 Score", f"{metrics.get('f1', 0.0):.1%}")
            mc5.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.3f}")

            scored_df = score_appointments(bundle["pipeline"], filtered_df)
            tier_counts = scored_df["risk_tier"].value_counts()

            t1, t2, t3 = st.columns(3)
            t1.metric("High Risk (Call Priority)", f"{int(tier_counts.get('High Risk', 0)):,}")
            t2.metric("Medium Risk (SMS Priority)", f"{int(tier_counts.get('Medium Risk', 0)):,}")
            t3.metric("Low Risk (Standard Flow)", f"{int(tier_counts.get('Low Risk', 0)):,}")

            imp_df = bundle.get("feature_importances", pd.DataFrame())
            if not imp_df.empty:
                render_chart_card_header("Primary Clinical & Scheduling Risk Drivers")
                fig_imp = px.bar(
                    imp_df.head(10),
                    x="importance",
                    y="feature",
                    orientation="h",
                    labels={"importance": "Relative Importance", "feature": ""},
                    color_discrete_sequence=[CLINICAL_PALETTE["primary"]],
                )
                fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(style_clinical_chart(fig_imp, height=340), use_container_width=True)

            if st.button("Save Triage Run to Audit Log"):
                db.log_prediction_run(
                    model_type=bundle.get("model_type", model_choice),
                    scored_df=scored_df,
                    metrics=metrics,
                )
                st.success("Saved triage summary to SQLite audit log.")

            st.markdown("#### Priority Patient Outreach Queue (Top 100 Highest Risk)")
            st.dataframe(
                scored_df[[
                    "appointment_id",
                    "appointment_date",
                    "scheduled_time",
                    "department",
                    "age_group",
                    "waiting_days",
                    "previous_attendance_rate",
                    "reminder_status",
                    "no_show_probability",
                    "risk_tier",
                ]].head(100),
                use_container_width=True,
                hide_index=True,
            )

            runs_df = db.fetch_prediction_runs()
            if not runs_df.empty:
                st.markdown("#### Logged Triage Runs (SQLite)")
                st.dataframe(runs_df, use_container_width=True, hide_index=True)
        else:
            st.warning("No trained risk model found yet. Click **Train & Refresh Risk Model** above.")

    with tab_audit:
        st.markdown("#### Validated Clinic Records Preview")
        st.dataframe(filtered_df.head(200), use_container_width=True, hide_index=True)

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Filtered Cohort (CSV)",
            data=csv_bytes,
            file_name="clinical_appointments_export.csv",
            mime="text/csv",
        )

        if not rejected_df.empty:
            st.markdown("#### Rejected Records From Latest Upload")
            st.dataframe(rejected_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()