
import pandas as pd
from pathlib import Path


# Locate the dataset relative to this script
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "churn_train.csv"


def load_data():
    """Load the original training dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully.")
    return df


def inspect_basic_information(df):
    print("\n" + "=" * 60)
    print("1. BASIC DATASET INFORMATION")
    print("=" * 60)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst five records:")
    print(df.head())


def inspect_missing_values(df):
    print("\n" + "=" * 60)
    print("2. MISSING VALUES")
    print("=" * 60)

    missing = df.isnull().sum()

    print(missing[missing > 0])

    # Check empty strings separately
    print("\nBlank string counts:")

    for column in df.select_dtypes(include="object").columns:
        blank_count = (
            df[column]
            .astype("string")
            .str.strip()
            .eq("")
            .sum()
        )

        if blank_count > 0:
            print(f"{column}: {blank_count}")


def inspect_duplicates(df):
    print("\n" + "=" * 60)
    print("3. DUPLICATE RECORDS")
    print("=" * 60)

    print("Exact duplicate rows:", df.duplicated().sum())

    if "customer_id" in df.columns:
        print(
            "Unique customer IDs:",
            df["customer_id"].nunique()
        )

        print(
            "Duplicate customer IDs:",
            df["customer_id"].duplicated().sum()
        )


def inspect_target(df):
    print("\n" + "=" * 60)
    print("4. TARGET VARIABLE DISTRIBUTION")
    print("=" * 60)

    if "churned" not in df.columns:
        print("Target column 'churned' not found.")
        return

    print("\nOriginal target values:")
    print(df["churned"].value_counts(dropna=False))

    print("\nTarget percentages:")
    print(
        df["churned"]
        .value_counts(normalize=True, dropna=False)
        .mul(100)
        .round(2)
    )


def inspect_categories(df):
    print("\n" + "=" * 60)
    print("5. CATEGORICAL COLUMN VALUES")
    print("=" * 60)

    categorical_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in categorical_columns:
        print(f"\n{column}")
        print(df[column].value_counts(dropna=False))


def inspect_numerical_columns(df):
    print("\n" + "=" * 60)
    print("6. NUMERICAL COLUMN SUMMARY")
    print("=" * 60)

    numerical_df = df.copy()

    for column in [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "num_support_calls",
        "late_payments"
    ]:
        if column in numerical_df.columns:
            numerical_df[column] = pd.to_numeric(
                numerical_df[column],
                errors="coerce"
            )

    print(
        numerical_df.select_dtypes(
            include="number"
        ).describe().T
    )


def inspect_suspicious_values(df):
    print("\n" + "=" * 60)
    print("7. POSSIBLE DATA QUALITY ISSUES")
    print("=" * 60)

    checks = {
        "tenure_months": lambda x: (x < 0) | (x > 72),
        "num_support_calls": lambda x: x > 8,
    }

    for column, condition in checks.items():
        if column not in df.columns:
            continue

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        suspicious = df.loc[condition(values), column]

        print(f"\n{column}:")
        print(suspicious.value_counts(dropna=False))


def inspect_retention_outcome(df):
    print("\n" + "=" * 60)
    print("8. RETENTION OUTCOME VS CHURN")
    print("=" * 60)

    required = {"retention_call_outcome", "churned"}

    if required.issubset(df.columns):
        print(
            pd.crosstab(
                df["retention_call_outcome"],
                df["churned"],
                dropna=False
            )
        )


def main():
    df = load_data()

    inspect_basic_information(df)
    inspect_missing_values(df)
    inspect_duplicates(df)
    inspect_target(df)
    inspect_categories(df)
    inspect_numerical_columns(df)
    inspect_suspicious_values(df)
    inspect_retention_outcome(df)

    print("\n" + "=" * 60)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
