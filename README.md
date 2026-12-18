# Churn Prediction API

**Status:** Weeks 1-2 complete. FastAPI service with validated inputs, API tests and a Dockerfile.

```bash
set PYTHONPATH=src
python -m churn_api.train
uvicorn churn_api.app:app --reload     # http://localhost:8000/docs
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```
