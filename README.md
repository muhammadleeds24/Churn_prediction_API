# Churn Prediction API

The customer churn model from [Customer_churn_prediction](https://github.com/muhammadleeds24/Customer_churn_prediction), turned into a **production-style service**: packaged code, experiment tracking, a validated REST API, tests, a Docker image, CI/CD and data-drift monitoring.

[![CI](https://github.com/muhammadleeds24/Churn_prediction_API/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammadleeds24/Churn_prediction_API/actions/workflows/ci.yml)

## What it does

```
POST /predict  {customer details}  ──►  {"churn_risk_score": 0.89, "flag_for_retention": true, ...}
```

A retention team (or CRM) sends customer details and gets back a risk score, plus whether to contact the customer, using the value-optimised threshold (0.34) from the original analysis.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check (used by Docker and the host) |
| `GET /model-info` | Model name, version, training date, test metrics, threshold |
| `POST /predict` | Score one customer |
| `POST /predict/batch` | Score up to 1,000 customers |
| `GET /docs` | Interactive Swagger documentation |

Every request is logged as JSON with a request ID and latency. Invalid input (unknown contract type, negative tenure, missing fields) is rejected with a `422` before reaching the model.

## Results

| Model (tracked in MLflow) | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Recall @ 0.34 | Precision @ 0.34 |
|---|---|---|---|---|---|
| **XGBoost (served)** | **0.847** | **0.845** | **0.663** | **0.890** | 0.462 |
| Logistic regression | 0.846 | 0.842 | 0.632 | 0.909 | 0.443 |

- The packaged pipeline **reproduces the notebook results exactly** (test ROC-AUC 0.845), which confirms the refactor didn't change the model.
- Latency on a laptop-class CPU: **~12 ms** per single prediction; **200 customers scored in ~20 ms** in one batch call.
- A **quality gate** test fails the build if a retrained model drops below 0.82 ROC-AUC or 70% recall.

## Engineering

| Area | What's included |
|---|---|
| Packaging | `src/churn_api` installable package; cleaning and feature logic shared by training and serving |
| Experiment tracking | MLflow logs parameters and CV/test metrics for every candidate model |
| Validation | Pydantic schemas with allowed values and ranges for every field |
| Testing | 19 pytest tests: data cleaning, features, regression tests, model quality gate, API (valid, invalid, batch), drift |
| Container | Multi-stage Dockerfile: trains the model inside the build (no pickle/version mismatch), slim non-root runtime, healthcheck |
| CI/CD | GitHub Actions: ruff lint → train + tests → Docker build → container smoke test, on every push and PR |
| Monitoring | Population Stability Index (PSI) drift check against training data (`scripts/check_drift.py`) |
| Deployment | `render.yaml` blueprint for Render's free tier (Docker web service with health check) |

**A bug the tests caught:** newer pandas stores text as a string type instead of `object`, so a type check silently turned `"Yes"`/`"No"` from the API into blanks. It was fixed with an explicit numeric check, and a regression test now guards it.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt

set PYTHONPATH=src                         # macOS/Linux: export PYTHONPATH=src
python -m churn_api.train                  # trains, logs to MLflow, saves models/
uvicorn churn_api.app:app --reload         # open http://localhost:8000/docs
pytest -q
ruff check .
mlflow ui                                  # compare runs at http://localhost:5000
```

With Docker:
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @tests/sample_customer.json
```

Drift check on new data:
```bash
python scripts/check_drift.py new_customers.csv      # exits 1 if any feature has PSI > 0.25
```

## Project structure

```
├── .github/workflows/ci.yml     # lint, test, build and smoke-test the container
├── Dockerfile  .dockerignore  render.yaml
├── data/raw/                    # Telco customer churn dataset (IBM sample data)
├── scripts/check_drift.py
├── src/churn_api/
│   ├── config.py  data.py       # shared cleaning + features
│   ├── train.py                 # model selection, MLflow tracking, saves model + metadata
│   ├── schemas.py  app.py       # FastAPI service
│   └── monitoring.py            # PSI drift report
└── tests/                       # pytest suite + sample request
```

## Tools

Python · scikit-learn · XGBoost · MLflow · FastAPI · Pydantic · Uvicorn · pytest · ruff · Docker · GitHub Actions · Render
