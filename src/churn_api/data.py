"""Cleaning and feature engineering (same logic as Project 1)."""
import pandas as pd

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "num_services", "avg_monthly_spend"]
CATEGORICAL = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
               "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
               "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
TARGET = "Churn"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix TotalCharges blanks (new customers -> 0), make SeniorCitizen Yes/No, encode Churn 0/1."""
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].astype(str).str.strip(), errors="coerce")
    out.loc[out["TotalCharges"].isna() & (out["tenure"] == 0), "TotalCharges"] = 0.0
    if pd.api.types.is_numeric_dtype(out["SeniorCitizen"]):  # raw data has 0/1, the API sends Yes/No
        out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes"})
    if TARGET in out and not pd.api.types.is_numeric_dtype(out[TARGET]):
        out[TARGET] = out[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return out.drop_duplicates(subset="customerID") if "customerID" in out else out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["num_services"] = (out[SERVICE_COLS] == "Yes").sum(axis=1) + (out["InternetService"] != "No")
    out["avg_monthly_spend"] = (out["TotalCharges"] / out["tenure"].where(out["tenure"] > 0)).fillna(out["MonthlyCharges"])
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw customer rows -> model input columns."""
    return add_features(clean(df))[NUMERIC + CATEGORICAL]
