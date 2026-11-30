"""No-show risk classification training, evaluation, persistence, and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import build_feature_table, create_preprocessor


DEFAULT_MODEL_PATH = Path("models/no_show_model.joblib")


@dataclass
class TrainingReport:
    """Evaluation summary for trained no-show prediction models."""

    model_type: str
    metrics: dict[str, float]
    feature_importances: pd.DataFrame
    test_size: int


def _make_estimator(model_type: str) -> Any:
    """Instantiate a supported classifier."""
    normalized = model_type.strip().lower()
    if normalized in {"logistic", "logistic_regression", "logreg"}:
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    if normalized in {"rf", "random_forest", "randomforest"}:
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(
        f"Unsupported model_type '{model_type}'. Choose 'logistic_regression' or 'random_forest'."
    )


def train_no_show_model(
    df: pd.DataFrame,
    model_type: str = "random_forest",
    test_size: float = 0.2,
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
) -> tuple[Pipeline, TrainingReport]:
    """Train a no-show classifier pipeline, compute metrics, and optionally persist to disk."""
    if df is None or len(df) < 50:
        raise ValueError("At least 50 appointment records are required to train the model.")

    target = (
        pd.to_numeric(df["no_show"], errors="coerce").fillna(0).astype(int)
        if "no_show" in df.columns
        else (df["status"] == "No-Show").astype(int)
    )
    if target.nunique() < 2:
        raise ValueError("Target variable 'no_show' must contain both 0 and 1 classes.")

    X = build_feature_table(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        target,
        test_size=test_size,
        random_state=42,
        stratify=target,
    )

    estimator = _make_estimator(model_type)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("classifier", estimator),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    }

    importances_df = extract_feature_importances(pipeline)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": pipeline,
                "model_type": model_type,
                "metrics": metrics,
                "feature_importances": importances_df,
            },
            out_path,
        )

    report = TrainingReport(
        model_type=model_type,
        metrics=metrics,
        feature_importances=importances_df,
        test_size=int(len(y_test)),
    )
    return pipeline, report


def extract_feature_importances(pipeline: Pipeline) -> pd.DataFrame:
    """Extract sorted feature importances or absolute standardized coefficients."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):
        scores = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        scores = np.abs(np.asarray(classifier.coef_[0], dtype=float))
    else:
        scores = np.zeros(len(feature_names), dtype=float)

    cleaned_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]
    imp_df = pd.DataFrame({"feature": cleaned_names, "importance": scores})
    return imp_df.sort_values("importance", ascending=False).reset_index(drop=True)


def load_trained_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any] | None:
    """Load a saved model bundle from disk if it exists."""
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)


def risk_tier_from_probability(prob: float) -> str:
    """Map a predicted no-show probability (0.0 to 1.0) to a clinic risk tier."""
    if prob >= 0.60:
        return "High Risk"
    if prob >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def score_appointments(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Append predicted no-show probability and risk tier to appointment records."""
    if df is None or df.empty:
        return pd.DataFrame()

    scored = df.copy()
    X = build_feature_table(scored)
    probs = pipeline.predict_proba(X)[:, 1]
    scored["no_show_probability"] = np.round(probs, 4)
    scored["risk_tier"] = [risk_tier_from_probability(float(p)) for p in probs]
    return scored.sort_values("no_show_probability", ascending=False).reset_index(drop=True)