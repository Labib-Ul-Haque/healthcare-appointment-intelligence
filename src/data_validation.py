"""Validation and standardization utilities for healthcare appointment records."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


REQUIRED_COLUMNS = [
    "appointment_id",
    "appointment_date",
    "scheduled_time",
    "creation_date",
    "age_group",
    "department",
    "status",
    "previous_attendance_rate",
    "waiting_days",
    "reminder_status",
]

VALID_STATUSES = {"Completed", "Cancelled", "No-Show"}


@dataclass
class ValidationResult:
    """Container holding cleaned records and detailed validation feedback."""

    valid_df: pd.DataFrame
    rejected_df: pd.DataFrame
    errors: list[str]
    warnings: list[str]

    @property
    def is_valid(self) -> bool:
        """Return True when schema checks pass and at least one valid row exists."""
        return len(self.errors) == 0 and len(self.valid_df) > 0


def validate_appointments_df(df: pd.DataFrame) -> ValidationResult:
    """Validate, standardize, and split appointment records into valid and rejected rows.

    Args:
        df: Raw DataFrame loaded from CSV or database.

    Returns:
        ValidationResult containing cleaned valid rows, rejected rows with reasons,
        schema-level errors, and non-fatal warnings.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or df.empty:
        return ValidationResult(
            valid_df=pd.DataFrame(),
            rejected_df=pd.DataFrame(),
            errors=["Uploaded or loaded dataset is empty."],
            warnings=[],
        )

    working = df.copy()
    working.columns = [str(col).strip() for col in working.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in working.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return ValidationResult(
            valid_df=pd.DataFrame(),
            rejected_df=working,
            errors=errors,
            warnings=warnings,
        )

    # Optional gender column fallback so downstream modules stay consistent
    if "gender" not in working.columns:
        working["gender"] = "Not Specified"
        warnings.append("Optional 'gender' column not found; defaulted to 'Not Specified'.")

    # Standardize text fields
    for text_col in [
        "appointment_id",
        "age_group",
        "gender",
        "department",
        "status",
        "reminder_status",
    ]:
        working[text_col] = working[text_col].astype("string").str.strip()

    # Parse dates and times
    parsed_appt_date = pd.to_datetime(working["appointment_date"], errors="coerce")
    parsed_create_date = pd.to_datetime(working["creation_date"], errors="coerce")
    parsed_time = pd.to_datetime(working["scheduled_time"], format="%H:%M", errors="coerce")

    # Fallback time parsing if HH:MM:SS is provided
    needs_hms = parsed_time.isna() & working["scheduled_time"].notna()
    if needs_hms.any():
        hms_parsed = pd.to_datetime(
            working.loc[needs_hms, "scheduled_time"], format="%H:%M:%S", errors="coerce"
        )
        parsed_time.loc[needs_hms] = hms_parsed

    numeric_wait = pd.to_numeric(working["waiting_days"], errors="coerce")
    numeric_prev_rate = pd.to_numeric(working["previous_attendance_rate"], errors="coerce")

    # Track duplicate appointment_id values (keeping the first occurrence)
    non_empty_id = working["appointment_id"].notna() & (working["appointment_id"] != "")
    duplicate_mask = non_empty_id & working.duplicated(subset=["appointment_id"], keep="first")

    # Collect per-row rejection reasons
    row_reasons: list[list[str]] = [[] for _ in range(len(working))]

    for idx in range(len(working)):
        if not bool(non_empty_id.iloc[idx]):
            row_reasons[idx].append("Missing appointment_id")
        elif bool(duplicate_mask.iloc[idx]):
            row_reasons[idx].append(f"Duplicate appointment_id '{working['appointment_id'].iloc[idx]}'")

        if pd.isna(parsed_appt_date.iloc[idx]):
            row_reasons[idx].append("Invalid or missing appointment_date")
        if pd.isna(parsed_create_date.iloc[idx]):
            row_reasons[idx].append("Invalid or missing creation_date")
        if pd.isna(parsed_time.iloc[idx]):
            row_reasons[idx].append("Invalid scheduled_time (expected HH:MM)")

        if (
            pd.notna(parsed_appt_date.iloc[idx])
            and pd.notna(parsed_create_date.iloc[idx])
            and parsed_appt_date.iloc[idx] < parsed_create_date.iloc[idx]
        ):
            row_reasons[idx].append("appointment_date is earlier than creation_date")

        status_val = working["status"].iloc[idx]
        if pd.isna(status_val) or str(status_val) not in VALID_STATUSES:
            row_reasons[idx].append(
                f"Invalid status '{status_val}' (allowed: Completed, Cancelled, No-Show)"
            )

        wait_val = numeric_wait.iloc[idx]
        if pd.isna(wait_val) or wait_val < 0:
            row_reasons[idx].append("waiting_days must be a non-negative number")

        rate_val = numeric_prev_rate.iloc[idx]
        if pd.isna(rate_val) or not (0.0 <= float(rate_val) <= 1.0):
            row_reasons[idx].append("previous_attendance_rate must be between 0.0 and 1.0")

        if pd.isna(working["department"].iloc[idx]) or str(working["department"].iloc[idx]) == "":
            row_reasons[idx].append("Missing department")

        if pd.isna(working["reminder_status"].iloc[idx]) or str(working["reminder_status"].iloc[idx]) == "":
            row_reasons[idx].append("Missing reminder_status")

    reasons_series = pd.Series(["; ".join(r) for r in row_reasons], index=working.index)
    rejected_mask = reasons_series != ""

    rejected_df = working.loc[rejected_mask].copy()
    if not rejected_df.empty:
        rejected_df["rejection_reason"] = reasons_series.loc[rejected_mask]
        warnings.append(f"{len(rejected_df)} invalid or duplicate row(s) were separated.")

    valid_df = working.loc[~rejected_mask].copy()
    if not valid_df.empty:
        valid_df["appointment_date"] = parsed_appt_date.loc[~rejected_mask].dt.strftime("%Y-%m-%d")
        valid_df["creation_date"] = parsed_create_date.loc[~rejected_mask].dt.strftime("%Y-%m-%d")
        valid_df["scheduled_time"] = parsed_time.loc[~rejected_mask].dt.strftime("%H:%M")
        valid_df["waiting_days"] = numeric_wait.loc[~rejected_mask].round().astype(int)
        valid_df["previous_attendance_rate"] = numeric_prev_rate.loc[~rejected_mask].astype(float)
        valid_df["appointment_dt"] = pd.to_datetime(valid_df["appointment_date"])
        valid_df["appointment_weekday"] = valid_df["appointment_dt"].dt.day_name()
        valid_df["appointment_hour"] = parsed_time.loc[~rejected_mask].dt.hour.astype(int)
        valid_df["appointment_month"] = valid_df["appointment_dt"].dt.to_period("M").astype(str)

        if "no_show" not in valid_df.columns:
            valid_df["no_show"] = (valid_df["status"] == "No-Show").astype(int)
        else:
            valid_df["no_show"] = (valid_df["status"] == "No-Show").astype(int)

        if "previous_attendance_tier" not in valid_df.columns:
            valid_df["previous_attendance_tier"] = pd.cut(
                valid_df["previous_attendance_rate"],
                bins=[-0.01, 0.39, 0.74, 1.0],
                labels=["Low (<40%)", "Moderate (40-74%)", "High (>=75%)"],
            ).astype(str)

        valid_df = valid_df.drop(columns=["appointment_dt"]).reset_index(drop=True)

    if valid_df.empty:
        errors.append("No valid appointment records remained after validation.")

    return ValidationResult(
        valid_df=valid_df.reset_index(drop=True),
        rejected_df=rejected_df.reset_index(drop=True),
        errors=errors,
        warnings=warnings,
    )