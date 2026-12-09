
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "churn_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "artifacts" / "eda"


def load_data():
    """Load the cleaned dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


def prepare_target(df):
    """Convert churn labels into numerical values."""

    df["churn_flag"] = df["churned"].map({
        "Yes": 1,
        "No": 0
    })

    return df


def analyze_target(df):
    print("\n" + "=" * 60)
    print("1. CHURN DISTRIBUTION")
    print("=" * 60)

    print(df["churned"].value_counts())

    print("\nChurn percentage:")
    print(
        df["churned"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )


def analyze_numerical_features(df):
    print("\n" + "=" * 60)
    print("2. NUMERICAL FEATURES BY CHURN")
    print("=" * 60)

    numerical_columns = [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "num_support_calls",
        "late_payments"
    ]

    print(
        df.groupby("churned")[numerical_columns]
        .agg(["mean", "median"])
        .round(2)
        .to_string()
    )


def analyze_categorical_features(df):
    print("\n" + "=" * 60)
    print("3. CATEGORICAL FEATURES VS CHURN")
    print("=" * 60)

    categorical_columns = [
        "contract",
        "internet_service",
        "payment_method"
    ]

    for column in categorical_columns:
        print(f"\nChurn rate by {column}:")

        result = (
            df.groupby(column, dropna=False)["churn_flag"]
            .agg(["count", "mean"])
        )

        result["churn_rate_percent"] = (
            result["mean"] * 100
        ).round(2)

        print(result.to_string())


def analyze_retention_leakage(df):
    print("\n" + "=" * 60)
    print("4. RETENTION OUTCOME ANALYSIS")
    print("=" * 60)

    print(
        pd.crosstab(
            df["retention_call_outcome"],
            df["churned"],
            normalize="index"
        ).mul(100).round(2)
    )

    print(
        "\nReminder: retention_call_outcome is excluded "
        "from model features because it may contain "
        "post-interaction information."
    )


def save_churn_distribution(df):
    plt.figure(figsize=(7, 5))

    counts = df["churned"].value_counts().reindex(
        ["No", "Yes"]
    )

    plt.bar(counts.index, counts.values)

    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "churn_distribution.png",
        dpi=150
    )

    plt.close()


def save_contract_churn_chart(df):
    churn_rates = (
        df.groupby("contract", dropna=False)["churn_flag"]
        .mean()
        .mul(100)
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        churn_rates.index.astype(str),
        churn_rates.values
    )

    plt.title("Churn Rate by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate (%)")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "churn_by_contract.png",
        dpi=150
    )

    plt.close()


def save_tenure_churn_chart(df):
    groups = [
        df.loc[
            df["churned"] == "No",
            "tenure_months"
        ].dropna(),

        df.loc[
            df["churned"] == "Yes",
            "tenure_months"
        ].dropna()
    ]

    plt.figure(figsize=(7, 5))

    plt.boxplot(
        groups,
        tick_labels=["No Churn", "Churn"]
    )

    plt.title("Customer Tenure by Churn Status")
    plt.xlabel("Churn Status")
    plt.ylabel("Tenure (Months)")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "tenure_by_churn.png",
        dpi=150
    )

    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    df = prepare_target(df)

    analyze_target(df)
    analyze_numerical_features(df)
    analyze_categorical_features(df)
    analyze_retention_leakage(df)

    save_churn_distribution(df)
    save_contract_churn_chart(df)
    save_tenure_churn_chart(df)

    print("\nEDA completed successfully.")
    print("Charts saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
