import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

# 1. Project configuration

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "churn_cleaned.csv"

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


# 2. Load dataset

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # Convert target labels to binary values
    df["churned"] = df["churned"].map({"No": 0, "Yes": 1})

    if df["churned"].isna().any():
        raise ValueError("Invalid target values found.")

    return df

# 3. Build preprocessing pipeline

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

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return preprocessor

# 4. Define machine learning models

def build_models():

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    return models

# 5. Calculate Precision@20% and Recall@20%

def calculate_top_20_metrics(y_true, probabilities):

    results = pd.DataFrame({"actual": y_true.to_numpy(), "probability": probabilities})

    results = results.sort_values(by="probability", ascending=False)

    top_count = max(1, int(len(results) * 0.20))

    top_customers = results.head(top_count)

    true_positives = int(top_customers["actual"].sum())

    total_churners = int(results["actual"].sum())

    precision_at_20 = true_positives / top_count

    recall_at_20 = true_positives / total_churners if total_churners > 0 else 0.0

    return precision_at_20, recall_at_20

# 6. Evaluate a model

def evaluate_model(name, pipeline, X_train, X_val, y_train, y_val):

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    predictions = pipeline.predict(X_val)

    precision_at_20, recall_at_20 = calculate_top_20_metrics(y_val, probabilities)

    metrics = {
        "precision_at_20": precision_at_20,
        "recall_at_20": recall_at_20,
        "average_precision": average_precision_score(y_val, probabilities),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1_score": f1_score(y_val, predictions, zero_division=0),
    }

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    return metrics

# 7. Main training and comparison

def main():

    print("Loading cleaned dataset...")

    df = load_dataset()

    X = df[FEATURE_COLUMNS].copy()
    y = df["churned"].copy()

    print("Dataset shape:", df.shape)
    print("Feature count:", len(FEATURE_COLUMNS))

    print("\nTarget distribution:")
    print(y.value_counts())

    # Stratified split maintains class proportions
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Validation records:", len(X_val))

    print("Actual churners in validation:", int(y_val.sum()))

    models = build_models()

    all_results = {}

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", model)]
        )

        metrics = evaluate_model(name, pipeline, X_train, X_val, y_train, y_val)

        all_results[name] = metrics

    # Compare models using the main business metric
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    comparison = pd.DataFrame(all_results).T

    print(comparison.round(4).to_string())

    print("\nModel comparison completed.")
    print("No final model artifact saved yet.")


if __name__ == "__main__":
    main()
