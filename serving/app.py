"""API d'inférence – contrat stable, indépendant du backend d'entraînement.

Le modèle est un artefact exporté (model.joblib + metadata.json) monté dans le conteneur ;
l'API ne dépend ni de MLflow ni de ZenML. La version servie est pilotée par MODEL_DIR.

Endpoints : GET /health, GET /version, POST /predict, GET /metrics (monitoring, bonus)
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/v1"))

_model = joblib.load(MODEL_DIR / "model.joblib")
_meta = json.loads((MODEL_DIR / "metadata.json").read_text())
FEATURES: list[str] = list(_model.feature_names_in_)

app = FastAPI(title="Breast Cancer Diagnosis API", version=_meta["version"])

# --- monitoring minimal (format Prometheus) -------------------------------
_stats = {"requests": Counter(), "errors": Counter(), "latency_sum": 0.0,
          "latency_count": 0, "pred": Counter()}


@app.middleware("http")
async def _monitor(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        resp = await call_next(request)
    except Exception:
        _stats["errors"][request.url.path] += 1
        raise
    _stats["requests"][(request.url.path, resp.status_code)] += 1
    if resp.status_code >= 400:
        _stats["errors"][request.url.path] += 1
    if request.url.path == "/predict":
        _stats["latency_sum"] += time.perf_counter() - t0
        _stats["latency_count"] += 1
    resp.headers["X-Model-Version"] = _meta["version"]
    return resp


# --- schémas ---------------------------------------------------------------
class PredictRequest(BaseModel):
    instances: list[dict[str, float]] = Field(
        ..., description="Liste de patientes, chacune = dict des 30 features")


class Prediction(BaseModel):
    label: str
    malignant_probability: float


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


# --- endpoints -------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model_version": _meta["version"]}


@app.get("/version")
def version():
    return {k: _meta[k] for k in ("version", "model_type", "params", "metrics",
                                  "mlflow_run_id", "git_commit", "data_version")}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not req.instances:
        raise HTTPException(422, "instances vide")
    missing = set(FEATURES) - set(req.instances[0])
    if missing:
        raise HTTPException(422, f"features manquantes : {sorted(missing)[:5]}…")
    X = pd.DataFrame(req.instances)[FEATURES]
    proba = _model.predict_proba(X)[:, 1]
    preds = []
    for p in proba:
        label = "malignant" if p >= 0.5 else "benign"
        _stats["pred"][label] += 1
        preds.append(Prediction(label=label, malignant_probability=round(float(p), 4)))
    return PredictResponse(model_version=_meta["version"], predictions=preds)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    v = _meta["version"]
    lines = ["# TYPE api_requests_total counter"]
    lines += [f'api_requests_total{{path="{p}",status="{s}",model="{v}"}} {n}'
              for (p, s), n in _stats["requests"].items()]
    lines += ["# TYPE api_errors_total counter"]
    lines += [f'api_errors_total{{path="{p}",model="{v}"}} {n}' for p, n in _stats["errors"].items()]
    avg = _stats["latency_sum"] / _stats["latency_count"] if _stats["latency_count"] else 0
    lines += ["# TYPE predict_latency_seconds_avg gauge",
              f'predict_latency_seconds_avg{{model="{v}"}} {avg:.6f}',
              "# TYPE predictions_total counter"]
    lines += [f'predictions_total{{label="{k}",model="{v}"}} {n}' for k, n in _stats["pred"].items()]
    return "\n".join(lines) + "\n"
