from churn_api.data import CATEGORICAL, NUMERIC, add_features, clean, prepare


def test_clean_fills_blank_total_charges_for_new_customers(raw_df):
    out = clean(raw_df)
    assert out["TotalCharges"].isna().sum() == 0
    assert (out.loc[out["tenure"] == 0, "TotalCharges"] == 0).all()


def test_clean_encodes_target_and_senior(raw_df):
    out = clean(raw_df)
    assert set(out["Churn"].unique()) == {0, 1}
    assert set(out["SeniorCitizen"].unique()) == {"Yes", "No"}


def test_features_for_new_customer_use_monthly_charge(raw_df):
    out = add_features(clean(raw_df))
    new = out[out["tenure"] == 0]
    assert (new["avg_monthly_spend"] == new["MonthlyCharges"]).all()
    assert out["num_services"].between(0, 9).all()


def test_prepare_returns_model_columns_only(raw_df):
    X = prepare(raw_df)
    assert list(X.columns) == NUMERIC + CATEGORICAL
    assert X.isna().sum().sum() == 0


def test_clean_keeps_yes_no_senior_citizen_from_api():
    """Regression test: API requests send SeniorCitizen as Yes/No, which must not become NaN."""
    import pandas as pd
    df = pd.DataFrame({"SeniorCitizen": ["Yes", "No"], "TotalCharges": ["10", "20"], "tenure": [1, 2]})
    assert clean(df)["SeniorCitizen"].tolist() == ["Yes", "No"]
