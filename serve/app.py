"""
serve/app.py - Production online API for the discontinuation model.

    uvicorn serve.app:app --host 0.0.0.0 --port 8000      (or: docker compose up)

Endpoints
    POST /predict     score one product from its weekly history this edition
    GET  /health      liveness + which model version is loaded
    GET  /model-info  model version, training date, threshold, test metrics
    GET  /stats       request count and latency p50 / p95 (from the request log)

The model is loaded ONCE at startup. Features are built by the same code as
training (src.predict -> src.features), so there is no training/serving skew.
Every request is logged to SQLite (serve/request_log.py) for monitoring.

The coursework demo app (app/main.py, with the web page) is unchanged.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src import config
from src.predict import features_from_history, load_artifacts, predict_frame
from src.settings import project_path, settings

from .request_log import RequestLog

STATE: dict = {}


# ------------------------------------------------------------------ schemas
class WeekRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    WeeksOut: int = Field(..., ge=-52, le=0, description="weeks before the range refresh (0 or negative)")
    Status: Literal["RI", "RO"] = Field(..., description="planner status: RI = range in, RO = range out")
    SalePriceIncVAT: float = Field(..., ge=0, description="price in GBP; 0 is treated as missing")
    ForecastPerWeek: float = Field(..., ge=0)
    ActualsPerWeek: float = Field(..., ge=0)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "ProductKey": 8108, "CatEdition": 95, "SpringSummer": False,
        "history": [
            {"WeeksOut": -14, "Status": "RI", "SalePriceIncVAT": 43.99, "ForecastPerWeek": 250.5, "ActualsPerWeek": 248.6},
            {"WeeksOut": -13, "Status": "RO", "SalePriceIncVAT": 39.99, "ForecastPerWeek": 180.0, "ActualsPerWeek": 240.1},
        ]}})
    ProductKey: int = Field(..., gt=0)
    CatEdition: int = Field(..., gt=0)
    SpringSummer: bool
    history: List[WeekRow] = Field(..., min_length=1, max_length=52,
                                   description="this edition's weekly rows so far; the LAST one is 'now'")


class PredictResponse(BaseModel):
    ProductKey: int
    CatEdition: int
    WeeksOut: int
    probability_discontinued: float
    predicted_discontinued: bool
    threshold: float
    model_version: str


# ------------------------------------------------------------------ app
@asynccontextmanager
async def lifespan(app: FastAPI):
    art = load_artifacts()          # model, metadata, history table, product details
    STATE["art"] = art
    STATE["log"] = RequestLog(project_path(settings["serving"]["request_log_db"]))
    yield
    STATE.clear()


app = FastAPI(title="Retalix discontinuation – online API", version=config.MODEL_VERSION, lifespan=lifespan)


def _training_date(meta: dict) -> str:
    try:
        return datetime.strptime(meta["run_id"], "%Y%m%d_%H%M%S").isoformat() + "Z"
    except (KeyError, ValueError):
        return str(meta.get("created_utc", "unknown"))


@app.get("/health")
def health():
    meta = STATE["art"]["meta"]
    return {"status": "ok", "model_version": meta["version"], "model": meta["chosen_model"]}


@app.get("/model-info")
def model_info():
    meta = STATE["art"]["meta"]
    return {"model_version": meta["version"], "model": meta["chosen_model"],
            "training_date_utc": _training_date(meta), "threshold": meta["threshold"],
            "train_editions": meta["train_editions"], "test_editions": meta["test_editions"],
            "test_metrics": meta["test_edition_93"][meta["chosen_model"]],
            "input_features": meta["input_features"], "sklearn": meta["sklearn"]}


@app.get("/stats")
def stats():
    return STATE["log"].latency_stats()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    art = STATE["art"]
    weeks = [r.WeeksOut for r in req.history]
    if len(set(weeks)) != len(weeks):
        raise HTTPException(422, "history has duplicate WeeksOut values")
    try:
        feats = features_from_history(req.ProductKey, req.CatEdition, req.SpringSummer,
                                      [r.model_dump() for r in req.history], art)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))
    out = predict_frame(feats, art).iloc[-1]
    last = feats.iloc[-1]
    meta = art["meta"]
    resp = PredictResponse(ProductKey=req.ProductKey, CatEdition=req.CatEdition, WeeksOut=int(last["WeeksOut"]),
                           probability_discontinued=round(float(out["probability"]), 4),
                           predicted_discontinued=bool(out["discontinued_pred"]),
                           threshold=round(float(meta["threshold"]), 4), model_version=meta["version"])
    STATE["log"].write(model_version=meta["version"], product_key=req.ProductKey, cat_edition=req.CatEdition,
                       weeks_out=resp.WeeksOut, probability=out["probability"],
                       prediction=out["discontinued_pred"], latency_ms=(time.perf_counter() - t0) * 1000,
                       request=req.model_dump(),
                       features={c: (str(last[c]) if c == "DIorDOM" else float(last[c]))
                                 for c in config.INPUT_FEATURES})
    return resp
