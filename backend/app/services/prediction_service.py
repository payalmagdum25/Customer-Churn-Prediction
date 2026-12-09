
import logging

import pandas as pd

from app.ml.training import FEATURE_COLUMNS
from app.schemas.customer import CustomerInput


logger = logging.getLogger(__name__)


def prepare_customer_data(customer: CustomerInput):
    """
    Convert validated customer input into the
    exact feature format expected by the ML model.
    """

    customer_data = customer.model_dump()

    # Select only the eight features used during training
    features = {
        column: customer_data.get(column)
        for column in FEATURE_COLUMNS
    }

    # Normalize contract categories using training rules
    contract = features.get("contract")

    if isinstance(contract, str):
        contract = contract.strip().lower()
        contract = contract.replace("-", " ")
        contract = " ".join(contract.split())

        contract_mapping = {
            "month to month": "Month-to-month",
            "monthly": "Month-to-month",
            "one year": "One year",
            "two year": "Two year"
        }

        features["contract"] = contract_mapping.get(
            contract,
            contract
        )

    # Handle the same known anomalies as training data
    if features["tenure_months"] in (-3, 999):
        features["tenure_months"] = None

    if features["num_support_calls"] == 99:
        features["num_support_calls"] = None

    # Create a single-row DataFrame
    input_df = pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS
    )

    return input_df


def predict_churn(customer, model, metadata):
    """
    Generate churn probability and binary prediction.
    """

    input_df = prepare_customer_data(customer)

    # Predict probability of churn (class 1)
    probability = float(
        model.predict_proba(input_df)[0][1]
    )

    # Use 0.5 as the initial classification threshold
    prediction = (
        "Yes" if probability >= 0.5 else "No"
    )

    logger.info(
        "Churn prediction generated successfully."
    )

    return {
        "churn_probability": probability,
        "churn_prediction": prediction,
        "model_version": metadata["model_version"]
    }
