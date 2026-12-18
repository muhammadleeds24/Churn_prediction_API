import json

from churn_api.config import METADATA_PATH


def test_model_meets_quality_bar():
    """Fail the build if a retrained model is clearly worse than Project 1's (~0.845 ROC-AUC)."""
    meta = json.loads(METADATA_PATH.read_text())
    assert meta["test_metrics"]["roc_auc"] >= 0.82
    assert meta["test_metrics"]["recall"] >= 0.70  # retention campaigns care most about catching churners

