# Churn Prediction API

**Status:** Week 1 complete. Packaged training pipeline with MLflow tracking.

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| XGBoost (selected) | 0.847 | 0.845 |
| Logistic regression | 0.846 | 0.842 |

```bash
pip install -r requirements-dev.txt
set PYTHONPATH=src
python -m churn_api.train
pytest -q
```
