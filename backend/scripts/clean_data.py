import pandas as pd
import numpy as np
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "churn_train.csv"
OUTPUT_PATH = BASE_DIR / "data" / "churn_cleaned.csv"


def load_data():
    """Load the original dataset."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

    return pd.read_csv(INPUT_PATH)


def clean_column_text(df):
    """Remove unnecessary spaces from text columns."""

    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    return df


def remove_duplicates(df):
    """Remove only exact duplicate records."""

    before = len(df)

    df = df.drop_duplicates().copy()

    removed = before - len(df)

    print(f"Exact duplicate rows removed: {removed}")

    return df


def clean_target(df):
    """Standardize the churn target into Yes and No."""

    target_mapping = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}

    df["churned"] = (
        df["churned"].astype("string").str.strip().str.lower().map(target_mapping)
    )

    if df["churned"].isna().any():
        invalid_values = df.loc[df["churned"].isna(), "churned"]

        raise ValueError(f"Invalid churn target values found: {invalid_values}")

    return df


def clean_contract(df):
    """Standardize contract category formatting."""

    def normalize_contract(value):
        if pd.isna(value):
            return np.nan

        value = str(value).strip().lower()

        # Normalize spaces and hyphens
        value = value.replace("-", " ")
        value = " ".join(value.split())

        mapping = {
            "month to month": "Month-to-month",
            "monthly": "Month-to-month",
            "one year": "One year",
            "two year": "Two year",
        }

        return mapping.get(value, value)

    df["contract"] = df["contract"].apply(normalize_contract)

    return df


def clean_numerical_columns(df):
    """Convert numeric columns and handle known anomalies."""

    numerical_columns = [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "num_support_calls",
        "late_payments",
    ]

    for column in numerical_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Handle the specific invalid tenure values found
    df["tenure_months"] = df["tenure_months"].replace([-3, 999], np.nan)

    # Handle the suspicious support-call sentinel
    df["num_support_calls"] = df["num_support_calls"].replace(99, np.nan)

    return df


def validate_data(df):
    """Check whether the cleaned data is valid."""

    allowed_targets = {"Yes", "No"}

    actual_targets = set(df["churned"].dropna().unique())

    if not actual_targets.issubset(allowed_targets):
        raise ValueError(f"Unexpected target values: {actual_targets}")

    print("\nRemaining exact duplicates:", df.duplicated().sum())

    print("\nRemaining missing values:")
    print(df.isnull().sum())

    print("\nChurn distribution:")
    print(df["churned"].value_counts())

    print("\nContract categories:")
    print(df["contract"].value_counts(dropna=False))

    print("\nNumerical summary:")
    print(df.select_dtypes(include="number").describe().T)


def main():
    print("Loading original dataset...")

    df = load_data()

    print("Original dataset shape:", df.shape)

    df = clean_column_text(df)

    df = remove_duplicates(df)

    df = clean_target(df)

    df = clean_contract(df)

    df = clean_numerical_columns(df)

    validate_data(df)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nCleaned dataset saved successfully.")
    print("Output location:", OUTPUT_PATH)
    print("Final dataset shape:", df.shape)


if __name__ == "__main__":
    main()
