import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


EXPECTED_COLUMNS = [
    "CustomerID", "Age", "Gender", "Tenure", "Usage Frequency",
    "Support Calls", "Payment Delay", "Subscription Type",
    "Contract Length", "Total Spend", "Last Interaction", "Churn"
]


def make_tiny_dataset():
    return pd.DataFrame({
        "CustomerID": [1, 2, 3, 4, 5, 6],
        "Age": [22, 35, 48, 41, 29, 55],
        "Gender": ["Female", "Male", "Female", "Male", "Female", "Male"],
        "Tenure": [5, 12, 24, 36, 8, 42],
        "Usage Frequency": [20, 15, 10, 25, 18, 8],
        "Support Calls": [1, 5, 2, 7, 1, 8],
        "Payment Delay": [2, 15, 5, 20, 3, 25],
        "Subscription Type": ["Basic", "Standard", "Premium", "Standard", "Basic", "Premium"],
        "Contract Length": ["Annual", "Monthly", "Annual", "Monthly", "Quarterly", "Monthly"],
        "Total Spend": [900, 500, 750, 300, 820, 250],
        "Last Interaction": [5, 15, 10, 20, 7, 25],
        "Churn": [0, 1, 0, 1, 0, 1],
    })


def make_pipeline():
    df = make_tiny_dataset()
    X = df.drop(columns=["Churn", "CustomerID"])

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(include="object").columns.tolist()

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def test_expected_schema():
    df = make_tiny_dataset()
    assert list(df.columns) == EXPECTED_COLUMNS


def test_target_is_binary():
    df = make_tiny_dataset()
    assert set(df["Churn"].unique()).issubset({0, 1})


def test_preprocessing_handles_missing_values():
    df = make_tiny_dataset()
    df.loc[0, "Age"] = np.nan
    df.loc[1, "Subscription Type"] = np.nan

    X = df.drop(columns=["Churn", "CustomerID"])
    y = df["Churn"]

    pipe = make_pipeline()
    pipe.fit(X, y)

    predictions = pipe.predict(X)
    assert len(predictions) == len(y)


def test_model_training_and_prediction():
    df = make_tiny_dataset()
    X = df.drop(columns=["Churn", "CustomerID"])
    y = df["Churn"]

    pipe = make_pipeline()
    pipe.fit(X, y)
    predictions = pipe.predict(X)

    assert len(predictions) == len(y)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_repository_artifacts_exist_after_training():
    # This test is intentionally skipped until the notebook has been run.
    # It becomes useful locally after generating the model/report artifacts.
    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "models" / "best_customer_churn_pipeline.joblib"
    report_path = project_root / "reports" / "model_metrics.json"

    if not model_path.exists() or not report_path.exists():
        pytest.skip("Run the notebook first to generate model/report artifacts.")

    assert model_path.stat().st_size > 0
    payload = json.loads(report_path.read_text())
    assert "selected_model" in payload
    assert "test_metrics" in payload
