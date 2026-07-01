from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from model_utils import (
    ARTIFACT_DIR,
    EDA_DIR,
    METRICS_PATH,
    MODEL_PATH,
    build_preprocessor,
    clean_dataset,
    create_eda_plots,
    get_feature_columns,
    load_dataset,
)


def train_and_evaluate() -> dict:
    df = clean_dataset(load_dataset())
    create_eda_plots(df)

    X = df[get_feature_columns()]
    y = df["survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", RandomForestClassifier(random_state=42)),
        ]
    )

    param_grid = {
        "model__n_estimators": [80, 120],
        "model__max_depth": [None, 6, 8],
        "model__min_samples_leaf": [1, 2],
    }

    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)

    model = search.best_estimator_
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_test, predictions, zero_division=0), 4),
        "f1": round(f1_score(y_test, predictions, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "best_params": search.best_params_,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": get_feature_columns()}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Model trained successfully.")
    print(json.dumps(metrics, indent=2))
    print(f"Artifacts saved to {ARTIFACT_DIR}")
    print(f"EDA plots saved to {EDA_DIR}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
