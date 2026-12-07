"""
app/main.py - REST API + mini web page for the discontinuation model.

Start locally:
    uvicorn app.main:app --reload --port 8000
Then open:
    http://127.0.0.1:8000/        simple web page (look up a product, get a prediction)
    http://127.0.0.1:8000/docs    interactive Swagger UI for every endpoint

Endpoints
    GET  /health                 liveness check + model version
    GET  /model-info             metrics, threshold, features of the deployed model
    POST /predict                score one product from its weekly history
    GET  /predict-existing       score a product/edition/week already in the dataset (demo)
    GET  /monitoring             live monitoring summary of all predictions served
Every prediction is appended to monitoring/prediction_log.csv (for monitoring).
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src import config
from src.monitor import prediction_log_summary
from src.predict import features_from_history, load_artifacts, predict_frame

app = FastAPI(title="Retalix Product Discontinuation API", version=config.MODEL_VERSION)
LOG_FILE = config.MONITORING_DIR / "prediction_log.csv"
HTML_PAGE = Path(__file__).parent / "static" / "index.html"
_demo_data: Optional[pd.DataFrame] = None


# --------------------------- request schemas -------------------------------
class WeekRow(BaseModel):
    WeeksOut: int = Field(..., ge=-52, le=0, description="weeks before the range refresh (negative)")
    Status: Literal["RI", "RO"]
    SalePriceIncVAT: float = Field(..., ge=0)
    ForecastPerWeek: float = Field(..., ge=0)
    ActualsPerWeek: float = Field(..., ge=0)


class PredictRequest(BaseModel):
    ProductKey: int
    CatEdition: int
    SpringSummer: bool
    history: List[WeekRow] = Field(..., min_length=1, description="weekly rows of this edition up to now")

    model_config = {"json_schema_extra": {"example": {
        "ProductKey": 8108, "CatEdition": 95, "SpringSummer": False,
        "history": [
            {"WeeksOut": -14, "Status": "RI", "SalePriceIncVAT": 43.99, "ForecastPerWeek": 250.5, "ActualsPerWeek": 248.6},
            {"WeeksOut": -13, "Status": "RO", "SalePriceIncVAT": 39.99, "ForecastPerWeek": 180.0, "ActualsPerWeek": 240.1},
        ]}}}


# ------------------------------- helpers -----------------------------------
def _log(product_key, edition, weeks_out, proba, pred, version, latency_ms, feats_row):
    """Append one served prediction to the monitoring log."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_FILE.exists()
    row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "model_version": version, "ProductKey": product_key, "CatEdition": edition,
           "WeeksOut": weeks_out, "probability": round(float(proba), 5), "prediction": bool(pred),
           "latency_ms": round(latency_ms, 1),
           **{k: feats_row[k] for k in ("SalePriceIncVAT", "ForecastPerWeek", "ActualsPerWeek", "is_RO")}}
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _respond(feats: pd.DataFrame, art: dict, t0: float) -> dict:
    out = predict_frame(feats, art).iloc[-1]
    last = feats.iloc[-1]
    version = art["meta"]["version"]
    _log(int(last["ProductKey"]), int(last["CatEdition"]), int(last["WeeksOut"]),
         out["probability"], out["discontinued_pred"], version, (time.time() - t0) * 1000, last)
    return {"ProductKey": int(last["ProductKey"]), "CatEdition": int(last["CatEdition"]),
            "WeeksOut": int(last["WeeksOut"]),
            "probability_discontinued": round(float(out["probability"]), 4),
            "predicted_discontinued": bool(out["discontinued_pred"]),
            "threshold": round(art["meta"]["threshold"], 4),
            "model": art["meta"]["chosen_model"], "model_version": version}


# ------------------------------- endpoints ---------------------------------
@app.get("/health")
def health():
    art = load_artifacts()
    return {"status": "ok", "model_version": art["meta"]["version"], "model": art["meta"]["chosen_model"]}


@app.get("/model-info")
def model_info():
    m = load_artifacts()["meta"]
    return {k: m[k] for k in ("version", "chosen_model", "threshold", "cv5", "cv_temporal",
                              "test_edition_93", "best_params", "input_features", "sklearn")}


@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.time()
    art = load_artifacts()
    try:
        feats = features_from_history(req.ProductKey, req.CatEdition, req.SpringSummer,
                                      [r.model_dump() for r in req.history], art)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _respond(feats, art, t0)


@app.get("/predict-existing")
def predict_existing(product_key: int, edition: int = 94, weeks_out: Optional[int] = None):
    """Demo helper: score a product that exists in the processed dataset."""
    global _demo_data
    t0 = time.time()
    art = load_artifacts()
    if _demo_data is None:
        _demo_data = pd.read_parquet(config.PROCESSED_DIR / "features.parquet",
                                     filters=[("CatEdition", ">=", 93)])
    d = _demo_data[(_demo_data.ProductKey == product_key) & (_demo_data.CatEdition == edition)]
    if weeks_out is not None:
        d = d[d.WeeksOut <= weeks_out]
    if d.empty:
        raise HTTPException(404, f"No rows for product {product_key} in edition {edition}")
    resp = _respond(d.sort_values("WeeksOut"), art, t0)
    if edition != 94:  # labels of edition 94 are not trustworthy
        resp["actual_discontinued"] = bool(d[config.TARGET].iloc[-1])
    return resp


@app.get("/monitoring")
def monitoring():
    return prediction_log_summary(LOG_FILE)


@app.get("/", response_class=HTMLResponse)
def home():
    """Web page (HTML/CSS/JS in app/static/index.html) that calls the endpoints above."""
    return HTML_PAGE.read_text(encoding="utf-8")
