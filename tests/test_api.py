import pytest
from fastapi.testclient import TestClient

from churn_api.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan, which loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["threshold"] == 0.34 and "roc_auc" in info["test_metrics"]


def test_predict_high_risk_customer(client, customer):
    r = client.post("/predict", json=customer)
    assert r.status_code == 200
    body = r.json()
    assert body["customer_id"] == "TEST-1"
    assert 0 <= body["churn_risk_score"] <= 1
    assert body["flag_for_retention"] is True  # new month-to-month fiber customer paying by e-check
    assert "X-Request-ID" in r.headers


def test_low_risk_customer_not_flagged(client, customer):
    loyal = {**customer, "tenure": 70, "Contract": "Two year", "PaymentMethod": "Credit card (automatic)",
             "InternetService": "DSL", "OnlineSecurity": "Yes", "TechSupport": "Yes",
             "MonthlyCharges": 60.0, "TotalCharges": 4200.0}
    assert client.post("/predict", json=loyal).json()["flag_for_retention"] is False


def test_missing_field_is_rejected(client, customer):
    customer.pop("Contract")
    assert client.post("/predict", json=customer).status_code == 422


@pytest.mark.parametrize("field,value", [("tenure", "three"), ("tenure", -1), ("Contract", "Monthly"), ("MonthlyCharges", 0)])
def test_invalid_values_are_rejected(client, customer, field, value):
    customer[field] = value
    assert client.post("/predict", json=customer).status_code == 422


def test_batch(client, customer):
    r = client.post("/predict/batch", json={"customers": [customer, {**customer, "customer_id": "TEST-2"}]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 2 and body["flagged"] == 2


def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
