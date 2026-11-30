"""Generate a synthetic healthcare appointment dataset for analytics and ML."""

from pathlib import Path
import numpy as np
import pandas as pd


DEPARTMENTS = [
    "General Medicine",
    "Cardiology",
    "Dermatology",
    "Orthopedics",
    "Pediatrics",
    "Ophthalmology",
]

AGE_GROUPS = ["0-17", "18-29", "30-44", "45-64", "65+"]
GENDERS = ["Female", "Male", "Other/Undisclosed"]
REMINDER_STATUSES = ["Sent (SMS)", "Sent (Call)", "Not Sent"]
APPOINTMENT_HOURS = [8, 9, 10, 11, 13, 14, 15, 16, 17]


def generate_appointments(n_records: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic dataset of clinic appointments with realistic patterns."""
    if n_records < 5000:
        raise ValueError("n_records must be at least 5,000 for this project.")

    rng = np.random.default_rng(seed)

    start_date = pd.Timestamp("2025-01-01")
    day_offsets = rng.integers(0, 365, size=n_records)
    appointment_dates = start_date + pd.to_timedelta(day_offsets, unit="D")

    waiting_days = rng.choice(
        np.arange(0, 91),
        size=n_records,
        p=_waiting_time_weights(),
    )
    creation_dates = appointment_dates - pd.to_timedelta(waiting_days, unit="D")

    hours = rng.choice(
        APPOINTMENT_HOURS,
        size=n_records,
        p=[0.11, 0.14, 0.14, 0.12, 0.11, 0.13, 0.11, 0.08, 0.06],
    )
    minutes = rng.choice([0, 15, 30, 45], size=n_records)
    scheduled_times = [f"{h:02d}:{m:02d}" for h, m in zip(hours, minutes)]

    departments = rng.choice(
        DEPARTMENTS,
        size=n_records,
        p=[0.28, 0.15, 0.14, 0.16, 0.15, 0.12],
    )
    age_groups = rng.choice(
        AGE_GROUPS,
        size=n_records,
        p=[0.14, 0.20, 0.25, 0.24, 0.17],
    )
    genders = rng.choice(
        GENDERS,
        size=n_records,
        p=[0.52, 0.45, 0.03],
    )

    prev_attendance_rate = np.clip(rng.beta(a=4.5, b=1.5, size=n_records), 0.0, 1.0)
    prev_attendance_label = np.where(
        prev_attendance_rate >= 0.75,
        "High (>=75%)",
        np.where(prev_attendance_rate >= 0.40, "Moderate (40-74%)", "Low (<40%)"),
    )

    short_wait_mask = waiting_days <= 1
    reminder_probs = np.empty((n_records, 3), dtype=float)
    reminder_probs[short_wait_mask] = [0.25, 0.05, 0.70]
    reminder_probs[~short_wait_mask] = [0.58, 0.22, 0.20]
    reminders = [
        rng.choice(REMINDER_STATUSES, p=probs) for probs in reminder_probs
    ]

    weekdays = appointment_dates.day_of_week
    dept_shift = np.array([
        {
            "General Medicine": 0.00,
            "Cardiology": -0.15,
            "Dermatology": 0.22,
            "Orthopedics": 0.05,
            "Pediatrics": -0.10,
            "Ophthalmology": 0.08,
        }[d]
        for d in departments
    ])
    weekday_shift = np.where(weekdays.isin([0, 4]), 0.18, np.where(weekdays >= 5, 0.25, -0.05))
    wait_shift = np.clip(waiting_days / 35.0, 0.0, 1.4) * 0.85
    history_shift = (0.75 - prev_attendance_rate) * 1.35
    reminder_shift = np.array([
        {"Sent (SMS)": -0.25, "Sent (Call)": -0.40, "Not Sent": 0.25}[r]
        for r in reminders
    ])
    hour_shift = np.where((hours <= 8) | (hours >= 16), 0.15, 0.0)

    log_odds = -1.55 + dept_shift + weekday_shift + wait_shift + history_shift + reminder_shift + hour_shift
    no_show_prob = 1.0 / (1.0 + np.exp(-log_odds))

    missed_draw = rng.random(n_records) < no_show_prob
    cancelled_draw = (~missed_draw) & (rng.random(n_records) < 0.08)

    statuses = np.where(
        missed_draw,
        "No-Show",
        np.where(cancelled_draw, "Cancelled", "Completed"),
    )
    no_show_flag = np.where(statuses == "No-Show", 1, 0)

    return pd.DataFrame({
        "appointment_id": [f"APT-{i:06d}" for i in range(1, n_records + 1)],
        "appointment_date": appointment_dates.strftime("%Y-%m-%d"),
        "scheduled_time": scheduled_times,
        "creation_date": creation_dates.strftime("%Y-%m-%d"),
        "age_group": age_groups,
        "gender": genders,
        "department": departments,
        "status": statuses,
        "previous_attendance_rate": np.round(prev_attendance_rate, 2),
        "previous_attendance_tier": prev_attendance_label,
        "waiting_days": waiting_days.astype(int),
        "reminder_status": reminders,
        "no_show": no_show_flag.astype(int),
    })


def _waiting_time_weights() -> np.ndarray:
    """Create smoothly decaying probability weights across 0 to 90 waiting days."""
    days = np.arange(0, 91, dtype=float)
    weights = np.exp(-days / 22.0)
    return weights / weights.sum()


def main() -> None:
    """Generate and save the sample synthetic appointments CSV."""
    output_path = Path("data/sample_appointments.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_appointments(n_records=6000, seed=42)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} synthetic records to {output_path}")
    print(df["status"].value_counts())


if __name__ == "__main__":
    main()
