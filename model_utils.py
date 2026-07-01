from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET_NAME = "titanic"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "titanic_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
EDA_DIR = ARTIFACT_DIR / "eda"


def load_dataset() -> pd.DataFrame:
    """Load the Titanic dataset from seaborn."""
    df = sns.load_dataset(DATASET_NAME).copy()
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Titanic dataset and engineer a few useful features."""
    df = df.copy()
    df = df.drop(columns=[col for col in ["alive", "who", "class", "deck"] if col in df.columns], errors="ignore")

    df["embarked"] = df["embarked"].fillna("S")
    df["age"] = df["age"].fillna(df["age"].median())
    df["fare"] = df["fare"].fillna(df["fare"].median())
    df["sex"] = df["sex"].fillna("unknown")
    df["embarked"] = df["embarked"].fillna("unknown")

    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)

    if "name" in df.columns:
        df["title"] = df["name"].str.extract(r",\s*([A-Za-z]+)\.", expand=False).fillna("Other")
        title_map = {
            "Mlle": "Miss",
            "Ms": "Miss",
            "Mme": "Mrs",
            "Lady": "Other",
            "Countess": "Other",
            "Capt": "Other",
            "Col": "Other",
            "Don": "Other",
            "Dr": "Other",
            "Major": "Other",
            "Rev": "Other",
            "Sir": "Other",
            "Jonkheer": "Other",
            "Dona": "Other",
        }
        df["title"] = df["title"].replace(title_map)
    else:
        df["title"] = "Other"

    df = df.drop(columns=[col for col in ["name", "ticket", "cabin", "body"] if col in df.columns], errors="ignore")
    return df


def create_eda_plots(df: pd.DataFrame) -> None:
    """Create and save a handful of plots that summarize the data."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x="survived", hue="sex")
    plt.title("Survival by Sex")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "survival_by_sex.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="age", hue="survived", kde=True, bins=20)
    plt.title("Age Distribution by Survival")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "age_distribution.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="survived", y="fare")
    plt.title("Fare Distribution by Survival")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "fare_boxplot.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.heatmap(df[["survived", "pclass", "age", "sibsp", "parch", "fare", "family_size"]].corr(numeric_only=True), annot=True, cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "correlation_heatmap.png")
    plt.close()


def get_feature_columns() -> List[str]:
    return ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "family_size", "is_alone", "title"]


def build_preprocessor() -> ColumnTransformer:
    numeric_features = ["age", "fare", "family_size", "sibsp", "parch", "pclass"]
    categorical_features = ["sex", "embarked", "title"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def build_input_frame(raw_inputs: Dict[str, object]) -> pd.DataFrame:
    payload = {
        "pclass": int(raw_inputs.get("pclass", 3)),
        "sex": str(raw_inputs.get("sex", "male")).lower(),
        "age": float(raw_inputs.get("age", 30)),
        "sibsp": int(raw_inputs.get("sibsp", 0)),
        "parch": int(raw_inputs.get("parch", 0)),
        "fare": float(raw_inputs.get("fare", 20)),
        "embarked": str(raw_inputs.get("embarked", "S")).capitalize(),
        "name": str(raw_inputs.get("name", "Doe, Mr. John")),
    }
    payload["family_size"] = payload["sibsp"] + payload["parch"] + 1
    payload["is_alone"] = 1 if payload["family_size"] == 1 else 0

    title = "Other"
    match = re.search(r",\s*([A-Za-z]+)\.", payload["name"])
    if match:
        title = match.group(1)
        title = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}.get(title, title)
    payload["title"] = title if title in {"Mr", "Mrs", "Miss", "Master", "Other"} else "Other"

    return pd.DataFrame([payload])[get_feature_columns()]
