import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

# Project configuration

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "churn_cleaned.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.25

NUMERICAL_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "late_payments",
]

CATEGORICAL_FEATURES = ["contract", "internet_service", "payment_method"]

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Load dataset


def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    df["churned"] = df["churned"].map({"No": 0, "Yes": 1})

    if df["churned"].isna().any():
        raise ValueError("Invalid target values found in dataset.")

    return df


# Build preprocessing pipeline


def build_preprocessor():

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


# Build selected model pipeline


def build_model_pipeline():

    model = LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
    )

    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])


# Calculate top 20% metrics


def calculate_top_20_metrics(y_true, probabilities):

    results = pd.DataFrame({"actual": y_true.to_numpy(), "probability": probabilities})

    results = results.sort_values("probability", ascending=False)

    top_count = max(1, int(len(results) * 0.20))

    top_customers = results.head(top_count)

    true_positives = int(top_customers["actual"].sum())

    total_churners = int(results["actual"].sum())

    precision_at_20 = true_positives / top_count

    recall_at_20 = true_positives / total_churners if total_churners > 0 else 0.0

    return precision_at_20, recall_at_20


# --------------------------------------------------
# Evaluate on validation data
# --------------------------------------------------


def evaluate_model(X_train, X_val, y_train, y_val):

    validation_pipeline = build_model_pipeline()

    validation_pipeline.fit(X_train, y_train)

    probabilities = validation_pipeline.predict_proba(X_val)[:, 1]

    predictions = validation_pipeline.predict(X_val)

    precision_at_20, recall_at_20 = calculate_top_20_metrics(y_val, probabilities)

    metrics = {
        "precision_at_20": float(precision_at_20),
        "recall_at_20": float(recall_at_20),
        "average_precision": float(average_precision_score(y_val, probabilities)),
        "roc_auc": float(roc_auc_score(y_val, probabilities)),
        "precision": float(precision_score(y_val, predictions, zero_division=0)),
        "recall": float(recall_score(y_val, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_val, predictions, zero_division=0)),
    }

    return metrics


# Train and save final model


def train_and_save_model():

    print("Loading cleaned dataset...")

    df = load_dataset()

    X = df[FEATURE_COLUMNS].copy()
    y = df["churned"].copy()

    print("Total records:", len(df))

    # Create validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("Training records for validation:", len(X_train))
    print("Validation records:", len(X_val))

    # Evaluate selected model
    print("\nEvaluating Logistic Regression...")

    metrics = evaluate_model(X_train, X_val, y_train, y_val)

    print("\nValidation metrics:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Train final pipeline using all records
    print("\nTraining final model on all records...")

    final_pipeline = build_model_pipeline()

    final_pipeline.fit(X, y)

    # Generate model version
    training_date = datetime.now(timezone.utc)

    model_version = "logistic-regression-" + training_date.strftime("%Y%m%d-%H%M%S")

    # Prepare output directory
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Save trained pipeline
    joblib.dump(final_pipeline, MODEL_PATH)

    # Save metadata
    metadata = {
        "model_version": model_version,
        "model_type": "Logistic Regression",
        "training_date": training_date.isoformat(),
        "training_records": len(X),
        "validation_records": len(X_val),
        "features_used": FEATURE_COLUMNS,
        "validation_metrics": metrics,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nFinal model saved successfully.")
    print("Model path:", MODEL_PATH)
    print("Metadata path:", METADATA_PATH)
    print("Model version:", model_version)

    return metadata


if __name__ == "__main__":
    train_and_save_model()
