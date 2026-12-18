"""FastAPI service for churn risk scoring.

    uvicorn churn_api.app:app --reload        (interactive docs at http://localhost:8000/docs)
"""
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from churn_api import __version__
from churn_api.config import METADATA_PATH, MODEL_PATH, THRESHOLD
from churn_api.data import prepare
from churn_api.schemas import BatchRequest, BatchResponse, Customer, Prediction

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("churn_api")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run `python -m churn_api.train` first.")
    state["model"] = joblib.load(MODEL_PATH)
    state["meta"] = json.loads(METADATA_PATH.read_text())
    log.info(json.dumps({"event": "model_loaded", "model": state["meta"]["model_name"]}))
    yield
    state.clear()


app = FastAPI(title="Customer Churn Prediction API", version=__version__, lifespan=lifespan,
              description="Scores telecom customers for churn risk and flags who to contact for retention.")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    rid, start = str(uuid.uuid4())[:8], time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    log.info(json.dumps({"event": "request", "id": rid, "method": request.method, "path": request.url.path,
                         "status": response.status_code, "ms": round((time.perf_counter() - start) * 1000, 1)}))
    return response


def _score(customers: list[Customer]) -> list[Prediction]:
    raw = pd.DataFrame([c.model_dump(exclude={"customer_id"}) for c in customers])
    scores = state["model"].predict_proba(prepare(raw))[:, 1]
    return [Prediction(customer_id=c.customer_id, churn_risk_score=round(float(s), 4),
                       flag_for_retention=bool(s >= THRESHOLD), threshold=THRESHOLD,
                       model_version=state["meta"]["model_version"]) for c, s in zip(customers, scores, strict=True)]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    if "meta" not in state:
        raise HTTPException(503, "Model not loaded")
    return state["meta"]


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return _score([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    preds = _score(req.customers)
    return BatchResponse(predictions=preds, flagged=sum(p.flag_for_retention for p in preds))
