"""Web API that predicts whether a customer is likely to leave."""

import json
import os
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "model"))
model = joblib.load(MODEL_DIR / "model.joblib")
info = json.loads((MODEL_DIR / "metrics.json").read_text())

REQUESTS = Counter("churn_requests_total", "Requests", ["path", "status"])
LATENCY = Histogram("churn_request_seconds", "Response time", ["path"])
PREDICTIONS = Counter("churn_predictions_total", "Predictions", ["result"])
PROBABILITY = Histogram(
    "churn_probability", "Predicted probability", buckets=[i / 10 for i in range(1, 11)]
)
PATHS = {"/predict", "/health", "/model"}

app = FastAPI(title="Customer churn API", version="1.0.0")


class Customer(BaseModel):
    tenure: int = Field(ge=0, le=120, description="Months as a customer")
    MonthlyCharges: float = Field(ge=0, le=1000)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    PaperlessBilling: Literal["Yes", "No"]


@app.middleware("http")
async def measure(request: Request, call_next):
    path = request.url.path if request.url.path in PATHS else "other"
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        REQUESTS.labels(path, status).inc()
        LATENCY.labels(path).observe(time.perf_counter() - start)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model")
def model_info():
    return info


@app.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    at_risk = probability >= info["threshold"]
    PREDICTIONS.labels("at_risk" if at_risk else "stable").inc()
    PROBABILITY.observe(probability)
    return {"probability": round(probability, 3), "at_risk": at_risk}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
