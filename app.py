"""Healthcare Appointment Intelligence System — Streamlit Dashboard."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.appointment_analytics import (
    compute_kpi_summary,
    get_daily_trends,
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


st.set_page_config(
    page_title="Healthcare Appointment Intelligence System",
    page_icon="🏥",
    layout="wide",
)


@st.cache_resource
def get_db() -> AppointmentDatabase:
    """Initialize a singleton SQLite database handler."""
    return AppointmentDatabase()


def load_initial_data(db: AppointmentDatabase) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Load data from SQLite or seed it from data/sample_appointments.csv."""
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
    """Filter appointment records based on sidebar selections."""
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
    """Render the Streamlit dashboard."""
    st.title("🏥 Healthcare Appointment Intelligence System")
    st.caption(
        "Clinic attendance analytics, data validation, SQLite persistence, and ML no-show risk scoring."
    )

    db = get_db()
    valid_df, rejected_df, errors, warnings = load_initial_data(db)

    if errors and valid_df.empty:
        st.error(" / ".join(errors))
        return

    # Sidebar: CSV Upload & Actions
    with st.sidebar:
        st.header("Data & Pipeline Controls")

        uploaded_file = st.file_uploader("Upload Appointments CSV", type=["csv"])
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
                    st.success(f"Validated & saved {saved_count} records to SQLite.")
                    valid_df = db.fetch_appointments()
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV: {exc}")

        if st.button("Reset to Synthetic Sample Data", use_container_width=True):
            if SAMPLE_CSV_PATH.exists():
                sample_raw = pd.read_csv(SAMPLE_CSV_PATH)
                val_res = validate_appointments_df(sample_raw)
                db.clear_appointments()
                db.upsert_appointments(val_res.valid_df)
                valid_df = db.fetch_appointments()
                rejected_df = val_res.rejected_df
                st.success("Restored 6,000 synthetic clinic records in SQLite.")

        st.divider()
        st.subheader("Filters")

        dept_options = sorted(valid_df["department"].dropna().unique().tolist())
        age_options = sorted(valid_df["age_group"].dropna().unique().tolist())
        reminder_options = sorted(valid_df["reminder_status"].dropna().unique().tolist())
        status_options = sorted(valid_df["status"].dropna().unique().tolist())

        selected_depts = st.multiselect("Department", dept_options, default=dept_options)
        selected_ages = st.multiselect("Age Group", age_options, default=age_options)
        selected_reminders = st.multiselect("Reminder Status", reminder_options, default=reminder_options)
        selected_statuses = st.multiselect("Appointment Status", status_options, default=status_options)

        min_date = pd.to_datetime(valid_df["appointment_date"]).min()
        max_date = pd.to_datetime(valid_df["appointment_date"]).max()
        selected_dates = st.date_input(
            "Appointment Date Range",
            value=(min_date.date(), max_date.date()),
            min_value=min_date.date(),
            max_value=max_date.date(),
        )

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

    for warn in warnings:
        st.warning(warn)

    if filtered_df.empty:
        st.info("No appointment records match the current filter selection.")
        return

    kpis = compute_kpi_summary(filtered_df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Appointments", f"{kpis['total_appointments']:,}")
    c2.metric("Attendance Rate", f"{kpis['attendance_rate_pct']}%")
    c3.metric("No-Show Rate", f"{kpis['no_show_rate_pct']}%")
    c4.metric("Cancellation Rate", f"{kpis['cancellation_rate_pct']}%")
    c5.metric("Avg Wait Time", f"{kpis['avg_waiting_days']} days")

    tab_overview, tab_ml, tab_data = st.tabs(
        ["📊 Analytics Overview", "🤖 No-Show Risk Predictor", "🗂️ Data & Validation"]
    )

    with tab_overview:
        dept_df = get_department_summary(filtered_df)
        monthly_df = get_monthly_trends(filtered_df)
        weekday_df = get_weekday_patterns(filtered_df)
        hourly_df = get_hourly_patterns(filtered_df)
        wait_df = get_waiting_time_distribution(filtered_df)

        col_left, col_right = st.columns(2)
        with col_left:
            fig_dept = px.bar(
                dept_df,
                x="department",
                y="no_show_rate_pct",
                color="no_show_rate_pct",
                title="No-Show Rate (%) by Department",
                labels={"no_show_rate_pct": "No-Show Rate (%)", "department": "Department"},
            )
            st.plotly_chart(fig_dept, use_container_width=True)

        with col_right:
            fig_month = px.line(
                monthly_df,
                x="appointment_month",
                y=["attendance_rate_pct", "no_show_rate_pct"],
                markers=True,
                title="Monthly Attendance vs. No-Show Rate (%)",
                labels={"value": "Rate (%)", "appointment_month": "Month"},
            )
            st.plotly_chart(fig_month, use_container_width=True)

        col_w, col_h = st.columns(2)
        with col_w:
            fig_week = px.bar(
                weekday_df,
                x="appointment_weekday",
                y="no_show_rate_pct",
                title="No-Show Rate (%) by Day of Week",
                labels={"no_show_rate_pct": "No-Show Rate (%)", "appointment_weekday": "Weekday"},
            )
            st.plotly_chart(fig_week, use_container_width=True)

        with col_h:
            fig_hour = px.bar(
                hourly_df,
                x="hour_label",
                y="total_appointments",
                color="no_show_rate_pct",
                title="Appointment Volume by Scheduled Hour",
                labels={"total_appointments": "Appointments", "hour_label": "Hour"},
            )
            st.plotly_chart(fig_hour, use_container_width=True)

        fig_wait = px.bar(
            wait_df,
            x="wait_bucket",
            y="no_show_rate_pct",
            text="total_appointments",
            title="No-Show Rate (%) by Booking Lead / Waiting Time",
            labels={"wait_bucket": "Waiting Time Bucket", "no_show_rate_pct": "No-Show Rate (%)"},
        )
        st.plotly_chart(fig_wait, use_container_width=True)

        st.subheader("Department Performance Summary")
        st.dataframe(dept_df, use_container_width=True, hide_index=True)

    with tab_ml:
        st.subheader("No-Show Risk Prediction Model")
        m_col1, m_col2 = st.columns([1, 2])

        with m_col1:
            model_choice = st.selectbox(
                "Classifier Algorithm",
                options=["random_forest", "logistic_regression"],
                format_func=lambda x: "Random Forest" if x == "random_forest" else "Logistic Regression",
            )
            train_clicked = st.button("Train & Evaluate Model", type="primary", use_container_width=True)

        bundle = load_trained_model(DEFAULT_MODEL_PATH)
        if train_clicked:
            with st.spinner("Training model on validated records..."):
                _, report = train_no_show_model(
                    valid_df,
                    model_type=model_choice,
                    save_path=DEFAULT_MODEL_PATH,
                )
            bundle = load_trained_model(DEFAULT_MODEL_PATH)
            st.success(f"Trained {model_choice} model ({report.test_size} test rows).")

        if bundle is not None:
            metrics = bundle.get("metrics", {})
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("Accuracy", f"{metrics.get('accuracy', 0.0):.2%}")
            mc2.metric("Precision", f"{metrics.get('precision', 0.0):.2%}")
            mc3.metric("Recall", f"{metrics.get('recall', 0.0):.2%}")
            mc4.metric("F1 Score", f"{metrics.get('f1', 0.0):.2%}")
            mc5.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.4f}")

            imp_df = bundle.get("feature_importances", pd.DataFrame())
            if not imp_df.empty:
                fig_imp = px.bar(
                    imp_df.head(12),
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Top Feature Drivers of No-Show Risk",
                )
                fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_imp, use_container_width=True)

            scored_df = score_appointments(bundle["pipeline"], filtered_df)
            if st.button("Log Current Scoring Run to SQLite"):
                db.log_prediction_run(
                    model_type=bundle.get("model_type", model_choice),
                    scored_df=scored_df,
                    metrics=metrics,
                )
                st.success("Logged scoring summary to SQLite.")

            st.subheader("High-Risk & Scored Appointments")
            st.dataframe(
                scored_df[
                    [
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
                    ]
                ].head(100),
                use_container_width=True,
                hide_index=True,
            )

            runs_df = db.fetch_prediction_runs()
            if not runs_df.empty:
                st.subheader("Recent Prediction Runs (SQLite)")
                st.dataframe(runs_df, use_container_width=True, hide_index=True)
        else:
            st.info("Click **Train & Evaluate Model** to fit a no-show risk classifier.")

    with tab_data:
        st.subheader("Filtered Appointment Records")
        st.dataframe(filtered_df.head(200), use_container_width=True, hide_index=True)

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Records (CSV)",
            data=csv_bytes,
            file_name="filtered_appointments.csv",
            mime="text/csv",
        )

        if not rejected_df.empty:
            st.subheader("Rejected Rows During Latest Validation")
            st.dataframe(rejected_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()