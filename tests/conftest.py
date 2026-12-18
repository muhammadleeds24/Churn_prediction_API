import pandas as pd
import pytest

from churn_api.config import MODEL_PATH, RAW_DATA


@pytest.fixture(scope="session", autouse=True)
def trained_model():
    """Train once per test session if no model exists (e.g. a fresh CI checkout)."""
    if not MODEL_PATH.exists():
        from churn_api.train import main
        main(track=False)


@pytest.fixture(scope="session")
def raw_df():
    return pd.read_csv(RAW_DATA)


@pytest.fixture
def customer():
    return {"customer_id": "TEST-1", "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
            "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 255.0}
