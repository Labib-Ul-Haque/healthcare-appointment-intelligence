"""Analytics computations for healthcare appointment attendance and no-shows."""

from __future__ import annotations

import pandas as pd


WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

WAITING_BINS = [-1, 0, 3, 7, 14, 30, 10_000]
WAITING_LABELS = [
    "Same Day (0d)",
    "1-3 Days",
    "4-7 Days",
    "8-14 Days",
    "15-30 Days",
    "31+ Days",
]


def _ensure_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure calendar and no-show helper columns exist on a working copy."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    appt_dt = pd.to_datetime(out["appointment_date"], errors="coerce")

    if "appointment_weekday" not in out.columns:
        out["appointment_weekday"] = appt_dt.dt.day_name()

    if "appointment_hour" not in out.columns:
        parsed_time = pd.to_datetime(out["scheduled_time"], format="%H:%M", errors="coerce")
        out["appointment_hour"] = parsed_time.dt.hour

    if "appointment_month" not in out.columns:
        out["appointment_month"] = appt_dt.dt.to_period("M").astype(str)

    if "no_show" not in out.columns:
        out["no_show"] = (out["status"] == "No-Show").astype(int)

    return out


def compute_kpi_summary(df: pd.DataFrame) -> dict[str, float | int]:
    """Calculate top-level appointment counts, attendance rate, and no-show rate."""
    clean = _ensure_derived_columns(df)
    total = int(len(clean))
    if total == 0:
        return {
            "total_appointments": 0,
            "completed_appointments": 0,
            "cancelled_appointments": 0,
            "missed_appointments": 0,
            "attendance_rate_pct": 0.0,
            "no_show_rate_pct": 0.0,
            "cancellation_rate_pct": 0.0,
            "avg_waiting_days": 0.0,
        }

    completed = int((clean["status"] == "Completed").sum())
    cancelled = int((clean["status"] == "Cancelled").sum())
    missed = int((clean["status"] == "No-Show").sum())

    attendance_rate = (completed / total) * 100.0
    no_show_rate = (missed / total) * 100.0
    cancellation_rate = (cancelled / total) * 100.0
    avg_wait = float(pd.to_numeric(clean["waiting_days"], errors="coerce").mean())

    return {
        "total_appointments": total,
        "completed_appointments": completed,
        "cancelled_appointments": cancelled,
        "missed_appointments": missed,
        "attendance_rate_pct": round(attendance_rate, 2),
        "no_show_rate_pct": round(no_show_rate, 2),
        "cancellation_rate_pct": round(cancellation_rate, 2),
        "avg_waiting_days": round(avg_wait, 1),
    }


def get_department_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute appointment volume, completed count, no-shows, and rates by department."""
    clean = _ensure_derived_columns(df)
    if clean.empty:
        return pd.DataFrame(
            columns=[
                "department",
                "total_appointments",
                "completed",
                "cancelled",
                "no_shows",
                "attendance_rate_pct",
                "no_show_rate_pct",
                "avg_waiting_days",
            ]
        )

    grouped = (
        clean.groupby("department", as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            completed=("status", lambda s: int((s == "Completed").sum())),
            cancelled=("status", lambda s: int((s == "Cancelled").sum())),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
            avg_waiting_days=("waiting_days", "mean"),
        )
    )
    grouped["attendance_rate_pct"] = (
        (grouped["completed"] / grouped["total_appointments"]) * 100.0
    ).round(2)
    grouped["no_show_rate_pct"] = (
        (grouped["no_shows"] / grouped["total_appointments"]) * 100.0
    ).round(2)
    grouped["avg_waiting_days"] = grouped["avg_waiting_days"].round(1)

    return grouped.sort_values("no_show_rate_pct", ascending=False).reset_index(drop=True)


def get_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Return daily appointment volume, completed visits, and no-show counts."""
    clean = _ensure_derived_columns(df)
    if clean.empty:
        return pd.DataFrame(
            columns=["appointment_date", "total_appointments", "completed", "no_shows", "no_show_rate_pct"]
        )

    daily = (
        clean.groupby("appointment_date", as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            completed=("status", lambda s: int((s == "Completed").sum())),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
        )
        .sort_values("appointment_date")
    )
    daily["no_show_rate_pct"] = (
        (daily["no_shows"] / daily["total_appointments"]) * 100.0
    ).round(2)
    return daily.reset_index(drop=True)


def get_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Return monthly appointment volume, attendance rate, and no-show rate."""
    clean = _ensure_derived_columns(df)
    if clean.empty:
        return pd.DataFrame(
            columns=[
                "appointment_month",
                "total_appointments",
                "completed",
                "no_shows",
                "attendance_rate_pct",
                "no_show_rate_pct",
            ]
        )

    monthly = (
        clean.groupby("appointment_month", as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            completed=("status", lambda s: int((s == "Completed").sum())),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
        )
        .sort_values("appointment_month")
    )
    monthly["attendance_rate_pct"] = (
        (monthly["completed"] / monthly["total_appointments"]) * 100.0
    ).round(2)
    monthly["no_show_rate_pct"] = (
        (monthly["no_shows"] / monthly["total_appointments"]) * 100.0
    ).round(2)
    return monthly.reset_index(drop=True)


def get_weekday_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute appointment volume and no-show rate across weekdays Monday-Sunday."""
    clean = _ensure_derived_columns(df)
    if clean.empty:
        return pd.DataFrame(
            columns=["appointment_weekday", "total_appointments", "no_shows", "no_show_rate_pct"]
        )

    weekday_df = (
        clean.groupby("appointment_weekday", as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
        )
    )
    weekday_df["no_show_rate_pct"] = (
        (weekday_df["no_shows"] / weekday_df["total_appointments"]) * 100.0
    ).round(2)
    weekday_df["appointment_weekday"] = pd.Categorical(
        weekday_df["appointment_weekday"],
        categories=WEEKDAY_ORDER,
        ordered=True,
    )
    return weekday_df.sort_values("appointment_weekday").reset_index(drop=True)


def get_hourly_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute appointment volume and no-show rate by scheduled hour (0-23)."""
    clean = _ensure_derived_columns(df)
    if clean.empty:
        return pd.DataFrame(
            columns=["appointment_hour", "hour_label", "total_appointments", "no_shows", "no_show_rate_pct"]
        )

    hourly_df = (
        clean.groupby("appointment_hour", as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
        )
        .sort_values("appointment_hour")
    )
    hourly_df["hour_label"] = hourly_df["appointment_hour"].apply(lambda h: f"{int(h):02d}:00")
    hourly_df["no_show_rate_pct"] = (
        (hourly_df["no_shows"] / hourly_df["total_appointments"]) * 100.0
    ).round(2)
    return hourly_df.reset_index(drop=True)


def get_waiting_time_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Bucket booking-to-appointment waiting days and calculate no-show rate per bucket."""
    clean = _ensure_derived_columns(df)
    if clean.empty:
        return pd.DataFrame(
            columns=["wait_bucket", "total_appointments", "no_shows", "no_show_rate_pct"]
        )

    clean["wait_bucket"] = pd.cut(
        pd.to_numeric(clean["waiting_days"], errors="coerce"),
        bins=WAITING_BINS,
        labels=WAITING_LABELS,
    )

    wait_df = (
        clean.groupby("wait_bucket", observed=False, as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
        )
    )
    wait_df["no_show_rate_pct"] = (
        (wait_df["no_shows"] / wait_df["total_appointments"].replace(0, pd.NA)) * 100.0
    ).fillna(0.0).round(2)
    return wait_df.reset_index(drop=True)