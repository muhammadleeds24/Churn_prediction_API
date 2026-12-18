import json

from churn_api.config import METADATA_PATH


def test_model_meets_quality_bar():
    """Fail the build if a retrained model is clearly worse than Project 1's (~0.845 ROC-AUC)."""
    meta = json.loads(METADATA_PATH.read_text())
    assert meta["test_metrics"]["roc_auc"] >= 0.82
    assert meta["test_metrics"]["recall"] >= 0.70  # retention campaigns care most about catching churners


def test_drift_check_is_stable_on_training_data(raw_df):
    from churn_api.data import prepare
    from churn_api.monitoring import drift_report
    report = drift_report(prepare(raw_df))
    assert (report["status"] == "stable").all()


def test_drift_check_flags_shifted_data(raw_df):
    from churn_api.data import prepare
    from churn_api.monitoring import drift_report
    shifted = prepare(raw_df)
    shifted["Contract"] = "Month-to-month"
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"] * 1.5
    report = drift_report(shifted).set_index("feature")
    assert report.loc["Contract", "status"] == "drift"
    assert report.loc["MonthlyCharges", "status"] == "drift"
