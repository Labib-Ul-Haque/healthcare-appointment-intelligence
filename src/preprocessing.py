"""Feature engineering and scikit-learn preprocessing for no-show prediction."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "waiting_days",
    "previous_attendance_rate",
    "appointment_hour",
    "appointment_month_num",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "age_group",
    "gender",
    "department",
    "reminder_status",
    "appointment_weekday",
]

MODEL_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare engineered model features from validated appointment records."""
    if df is None or df.empty:
        return pd.DataFrame(columns=MODEL_FEATURE_COLUMNS)

    features = df.copy()
    appt_dt = pd.to_datetime(features["appointment_date"], errors="coerce")

    if "appointment_hour" not in features.columns:
        parsed_time = pd.to_datetime(features["scheduled_time"], format="%H:%M", errors="coerce")
        features["appointment_hour"] = parsed_time.dt.hour.fillna(12).astype(int)
    else:
        features["appointment_hour"] = pd.to_numeric(features["appointment_hour"], errors="coerce").fillna(12).astype(int)

    if "appointment_weekday" not in features.columns:
        features["appointment_weekday"] = appt_dt.dt.day_name().fillna("Monday")
    else:
        features["appointment_weekday"] = features["appointment_weekday"].astype(str)

    features["appointment_month_num"] = appt_dt.dt.month.fillna(1).astype(int)
    features["is_weekend"] = appt_dt.dt.day_of_week.isin([5, 6]).fillna(False).astype(int)
    features["waiting_days"] = pd.to_numeric(features["waiting_days"], errors="coerce").fillna(0)
    features["previous_attendance_rate"] = pd.to_numeric(
        features["previous_attendance_rate"], errors="coerce"
    ).fillna(0.75)

    if "gender" not in features.columns:
        features["gender"] = "Not Specified"

    for col in ["age_group", "gender", "department", "reminder_status"]:
        features[col] = features[col].fillna("Unknown").astype(str)

    return features[MODEL_FEATURE_COLUMNS].copy()


def create_preprocessor() -> ColumnTransformer:
    """Build a reusable ColumnTransformer scaling numeric features and one-hot encoding categories."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )