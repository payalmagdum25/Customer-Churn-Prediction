import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# Test 1: Health endpoint
def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model_loaded"] is True


# Test 2: Valid customer prediction
def test_predict_customer(client):
    customer = {
        "customer_id": "TEST_API_001",
        "gender": "Female",
        "senior_citizen": 0,
        "tenure_months": 12,
        "contract": "Month-to-month",
        "internet_service": "Fiber optic",
        "monthly_charges": 85.50,
        "total_charges": 1026.00,
        "num_support_calls": 4,
        "late_payments": 2,
        "payment_method": "Credit card",
        "retention_call_outcome": "Not contacted",
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["churn_probability"] <= 1
    assert data["churn_prediction"] in ["Yes", "No"]
    assert "model_version" in data


# Test 3: Invalid customer input
def test_invalid_customer_input(client):
    customer = {"customer_id": "TEST_INVALID", "tenure_months": "invalid_number"}

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


# Test 4: Prediction history
def test_prediction_history(client):
    customer = {
        "customer_id": "TEST_HISTORY_001",
        "tenure_months": 10,
        "contract": "Month-to-month",
        "internet_service": "DSL",
        "monthly_charges": 60.0,
        "total_charges": 600.0,
        "num_support_calls": 2,
        "late_payments": 1,
        "payment_method": "UPI",
    }

    # Create a prediction first
    prediction_response = client.post("/predict", json=customer)

    assert prediction_response.status_code == 200

    # Retrieve prediction history
    history_response = client.get("/predictions?limit=10")

    assert history_response.status_code == 200

    history = history_response.json()

    assert isinstance(history, list)
    assert any(
        item["customer_input"]["customer_id"] == "TEST_HISTORY_001" for item in history
    )


# Test 5: Model information
def test_model_info(client):
    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_type"] == "Logistic Regression"
    assert "training_date" in data
    assert len(data["features_used"]) > 0
    assert "roc_auc" in data["validation_metrics"]
