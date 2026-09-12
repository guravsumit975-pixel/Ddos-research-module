"""Machine-learning attack-type classifier for the cybersecurity dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis_module import DEFAULT_DATASET, load_data


TARGET_COLUMN = "Attack Type"
NUMERIC_FEATURES = ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"]
CATEGORICAL_FEATURES = [
    "Protocol", "Packet Type", "Traffic Type", "Malware Indicators", "Alerts/Warnings",
    "Attack Signature", "Action Taken", "Severity Level", "Network Segment", "Firewall Logs",
    "IDS/IPS Alerts", "Log Source",
]


def build_pipeline() -> Pipeline:
    """Create the preprocessing and classifier pipeline."""
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]
    )
    preprocess = ColumnTransformer(
        [("numeric", numeric_pipeline, NUMERIC_FEATURES), ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)],
        remainder="drop",
    )
    return Pipeline(
        [("preprocess", preprocess), ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))]
    )


def train_model(
    data: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train the classifier and return it with holdout-set metrics."""
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    clean_data = data.dropna(subset=[TARGET_COLUMN]).copy()
    features = clean_data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    target = clean_data[TARGET_COLUMN].astype(str)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state, stratify=target
    )
    model = build_pipeline()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    labels = sorted(target.unique())
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "labels": labels,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }
    return model, metrics


def predict_attack(model: Pipeline, record: dict[str, Any]) -> dict[str, Any]:
    """Predict an attack type and class probabilities for one network record."""
    features = pd.DataFrame([record])
    prediction = str(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    classes = model.named_steps["classifier"].classes_
    return {
        "attack_type": prediction,
        "probabilities": {str(label): float(probability) for label, probability in zip(classes, probabilities)},
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an attack-type prediction model.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=Path("attack_type_model.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("model_metrics.json"))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    model, metrics = train_model(load_data(args.csv))
    joblib.dump(model, args.model)
    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"accuracy": metrics["accuracy"], "model": str(args.model), "metrics": str(args.metrics)}, indent=2))


if __name__ == "__main__":
    main()