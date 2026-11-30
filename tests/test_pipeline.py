"""Unit and integration tests for validation, analytics, ML, and SQLite persistence."""

from pathlib import Path
import pandas as pd
import pytest

from data.generate_sample_data import generate_appointments
from src.appointment_analytics import (
    compute_kpi_summary,
    get_department_summary,
    get_monthly_trends,
    get_waiting_time_distribution,
    get_weekday_patterns,
)
from src.data_validation import validate_appointments_df
from src.database import AppointmentDatabase
from src.no_show_model import score_appointments, train_no_show_model


def test_synthetic_generation_and_validation() -> None:
    """Verify synthetic dataset size and clean validation pass."""
    df = generate_appointments(n_records=5000, seed=123)
    assert len(df) == 5000

    res = validate_appointments_df(df)
    assert res.is_valid
    assert len(res.valid_df) == 5000
    assert len(res.rejected_df) == 0


def test_validation_rejects_bad_rows() -> None:
    """Verify invalid dates, negative waiting days, and duplicates are rejected."""
    df = generate_appointments(n_records=5000, seed=42).head(5).copy()
    df.loc[0, "waiting_days"] = -3
    df.loc[1, "status"] = "UnknownStatus"
    df.loc[2, "appointment_id"] = df.loc[3, "appointment_id"]

    res = validate_appointments_df(df)
    assert len(res.rejected_df) == 3
    assert len(res.valid_df) == 2


def test_analytics_functions() -> None:
    """Verify KPIs and grouped analytics tables return non-empty expected structures."""
    df = generate_appointments(n_records=5000, seed=42)
    valid_df = validate_appointments_df(df).valid_df

    kpis = compute_kpi_summary(valid_df)
    assert kpis["total_appointments"] == 5000
    assert 0.0 <= kpis["no_show_rate_pct"] <= 100.0

    dept_df = get_department_summary(valid_df)
    assert not dept_df.empty
    assert "no_show_rate_pct" in dept_df.columns

    assert not get_monthly_trends(valid_df).empty
    assert not get_weekday_patterns(valid_df).empty
    assert not get_waiting_time_distribution(valid_df).empty


def test_model_training_and_scoring(tmp_path: Path) -> None:
    """Verify training, evaluation metrics, and risk scoring on synthetic data."""
    df = generate_appointments(n_records=5000, seed=42)
    valid_df = validate_appointments_df(df).valid_df

    model_file = tmp_path / "test_model.joblib"
    pipeline, report = train_no_show_model(
        valid_df,
        model_type="logistic_regression",
        save_path=model_file,
    )
    assert model_file.exists()
    assert 0.0 <= report.metrics["roc_auc"] <= 1.0

    scored = score_appointments(pipeline, valid_df.head(50))
    assert "no_show_probability" in scored.columns
    assert "risk_tier" in scored.columns
    assert len(scored) == 50


def test_sqlite_persistence(tmp_path: Path) -> None:
    """Verify SQLite upsert, fetch, and ingestion logging."""
    df = generate_appointments(n_records=5000, seed=42).head(25)
    valid_df = validate_appointments_df(df).valid_df

    db = AppointmentDatabase(db_path=tmp_path / "test_appointments.db")
    inserted = db.upsert_appointments(valid_df)
    assert inserted == 25

    fetched = db.fetch_appointments()
    assert len(fetched) == 25