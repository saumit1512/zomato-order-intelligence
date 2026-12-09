"""FastAPI service: ETA, cancellation risk and the support assistant.
Run:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Both saved pipelines start with build_features (FunctionTransformer with the training-set frequency counts inside),
so serving uses exactly the training-time feature code: no training-serving skew.
"""
import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import config
from mlops.monitoring import Monitor, log_prediction
from src.features import CATEGORICAL, NUMERIC, file_sha256

STATE = {}
MONITOR = Monitor()
ETA_PATH, CANCEL_PATH, THRESHOLD_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_threshold.json"


@asynccontextmanager
async def lifespan(app):
    """Models are loaded once at start-up from models/."""
    eta, cancel = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    thr = json.load(open(THRESHOLD_PATH))
    STATE.update(eta=eta, cancel=cancel, threshold=float(thr["threshold"]), threshold_info=thr,
                 eta_version="eta-" + file_sha256(ETA_PATH)[:8], cancel_version="cancel-" + file_sha256(CANCEL_PATH)[:8])
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence API", version="1.0", lifespan=lifespan)


class OrderRequest(BaseModel):
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?$", description="YYYY-MM-DD HH:MM")
    restaurant_id: int = Field(ge=1)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=100)
    prep_time_min: float = Field(gt=0, le=300)
    rider_load: int = Field(ge=0, le=50)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _frame(req):
    return pd.DataFrame([req.model_dump()])


def _step(pipe):
    return type(pipe.steps[-1][1]).__name__


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    MONITOR.record_error()
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors(), custom_encoder={Exception: str})})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    MONITOR.record_error()
    return JSONResponse(status_code=500, content={"detail": "internal error"})


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API (ETA, cancellation risk, support assistant). See /docs."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": _step(STATE["eta"]), "version": STATE["eta_version"], "file": ETA_PATH},
                       "cancel_risk": {"name": _step(STATE["cancel"]), "version": STATE["cancel_version"], "file": CANCEL_PATH,
                                       "threshold": STATE["threshold"]}},
            "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
            "request_fields": list(OrderRequest.model_fields)}


@app.get("/metrics")
def metrics():
    return MONITOR.snapshot()


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    eta = float(STATE["eta"].predict(_frame(req))[0])
    ms = (time.perf_counter() - t0) * 1000
    MONITOR.record_prediction(ms)
    # confidence: nominal coverage of the +/- band published in the ETA model card (no probabilistic output exists for a point estimate)
    log_prediction("/predict/eta", STATE["eta_version"], round(eta, 3), 0.80, ms)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
    flag = int(p >= STATE["threshold"])
    ms = (time.perf_counter() - t0) * 1000
    MONITOR.record_prediction(ms, flagged=flag)
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], {"probability": round(p, 4), "flag": flag}, round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"], "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: AskRequest):
    from app.rag import reply                      # imported lazily: loads the retrieval index / language model on first use
    t0 = time.perf_counter()
    r = reply(req.question)
    ms = (time.perf_counter() - t0) * 1000
    refused = r["status"] in ("refused_threshold", "blocked_injection", "blocked_harm")
    MONITOR.record_prediction(ms)
    log_prediction("/support/ask", "assistant-v1", r["status"], r["top_similarity"], ms)
    return {"answer": r["reply"], "refused": refused, "sources": r["retrieved"], "guardrails": r["guardrails"]}
