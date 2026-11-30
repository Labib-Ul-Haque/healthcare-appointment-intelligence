"""SQLite persistence layer for appointment records, logs, and prediction runs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import pandas as pd


DEFAULT_DB_PATH = Path("data/appointments.db")


class AppointmentDatabase:
    """Manage SQLite tables for validated appointments, ingestion logs, and risk runs."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create required tables if they do not yet exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS appointments (
                    appointment_id TEXT PRIMARY KEY,
                    appointment_date TEXT NOT NULL,
                    scheduled_time TEXT NOT NULL,
                    creation_date TEXT NOT NULL,
                    age_group TEXT NOT NULL,
                    gender TEXT NOT NULL,
                    department TEXT NOT NULL,
                    status TEXT NOT NULL,
                    previous_attendance_rate REAL NOT NULL,
                    previous_attendance_tier TEXT,
                    waiting_days INTEGER NOT NULL,
                    reminder_status TEXT NOT NULL,
                    no_show INTEGER NOT NULL,
                    appointment_weekday TEXT,
                    appointment_hour INTEGER,
                    appointment_month TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_name TEXT NOT NULL,
                    total_rows INTEGER NOT NULL,
                    valid_rows INTEGER NOT NULL,
                    rejected_rows INTEGER NOT NULL,
                    warnings_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_type TEXT NOT NULL,
                    records_scored INTEGER NOT NULL,
                    high_risk_count INTEGER NOT NULL,
                    medium_risk_count INTEGER NOT NULL,
                    low_risk_count INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def upsert_appointments(self, df: pd.DataFrame) -> int:
        """Insert or update validated appointment records and return affected row count."""
        if df is None or df.empty:
            return 0

        now_iso = datetime.now(timezone.utc).isoformat()
        records = []
        for _, row in df.iterrows():
            records.append(
                (
                    str(row["appointment_id"]),
                    str(row["appointment_date"]),
                    str(row["scheduled_time"]),
                    str(row["creation_date"]),
                    str(row["age_group"]),
                    str(row.get("gender", "Not Specified")),
                    str(row["department"]),
                    str(row["status"]),
                    float(row["previous_attendance_rate"]),
                    str(row.get("previous_attendance_tier", "")),
                    int(row["waiting_days"]),
                    str(row["reminder_status"]),
                    int(row.get("no_show", 1 if row["status"] == "No-Show" else 0)),
                    str(row.get("appointment_weekday", "")),
                    int(row["appointment_hour"]) if pd.notna(row.get("appointment_hour")) else None,
                    str(row.get("appointment_month", "")),
                    now_iso,
                )
            )

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO appointments (
                    appointment_id, appointment_date, scheduled_time, creation_date,
                    age_group, gender, department, status, previous_attendance_rate,
                    previous_attendance_tier, waiting_days, reminder_status, no_show,
                    appointment_weekday, appointment_hour, appointment_month, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(appointment_id) DO UPDATE SET
                    appointment_date = excluded.appointment_date,
                    scheduled_time = excluded.scheduled_time,
                    creation_date = excluded.creation_date,
                    age_group = excluded.age_group,
                    gender = excluded.gender,
                    department = excluded.department,
                    status = excluded.status,
                    previous_attendance_rate = excluded.previous_attendance_rate,
                    previous_attendance_tier = excluded.previous_attendance_tier,
                    waiting_days = excluded.waiting_days,
                    reminder_status = excluded.reminder_status,
                    no_show = excluded.no_show,
                    appointment_weekday = excluded.appointment_weekday,
                    appointment_hour = excluded.appointment_hour,
                    appointment_month = excluded.appointment_month,
                    updated_at = excluded.updated_at
                """,
                records,
            )

        return len(records)

    def fetch_appointments(self) -> pd.DataFrame:
        """Fetch all stored appointment records ordered by appointment_date."""
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM appointments ORDER BY appointment_date ASC, scheduled_time ASC",
                conn,
            )

    def log_ingestion(
        self,
        source_name: str,
        total_rows: int,
        valid_rows: int,
        rejected_rows: int,
        warnings: list[str] | None = None,
    ) -> None:
        """Record a CSV validation/ingestion event."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_logs (
                    source_name, total_rows, valid_rows, rejected_rows, warnings_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    source_name,
                    int(total_rows),
                    int(valid_rows),
                    int(rejected_rows),
                    json.dumps(warnings or []),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def log_prediction_run(
        self,
        model_type: str,
        scored_df: pd.DataFrame,
        metrics: dict[str, float] | None = None,
    ) -> None:
        """Save summary counts and evaluation metrics for a scoring run."""
        if scored_df is None or scored_df.empty:
            return

        tier_counts = scored_df["risk_tier"].value_counts().to_dict() if "risk_tier" in scored_df.columns else {}
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_runs (
                    model_type, records_scored, high_risk_count, medium_risk_count,
                    low_risk_count, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_type,
                    int(len(scored_df)),
                    int(tier_counts.get("High Risk", 0)),
                    int(tier_counts.get("Medium Risk", 0)),
                    int(tier_counts.get("Low Risk", 0)),
                    json.dumps(metrics or {}),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def fetch_prediction_runs(self, limit: int = 10) -> pd.DataFrame:
        """Retrieve recent ML scoring and evaluation runs."""
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM prediction_runs ORDER BY id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )

    def clear_appointments(self) -> None:
        """Remove all rows from appointments table."""
        with self._connect() as conn:
            conn.execute("DELETE FROM appointments")