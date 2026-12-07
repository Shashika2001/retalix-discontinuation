"""
predict.py - Load the versioned model and score new data.

Used by the API (app/main.py), the monitoring script and the tests, so that
training and serving share ONE feature-engineering code path.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from . import config
from .features import build_features

REQUIRED_HISTORY_COLS = ["WeeksOut", "Status", "SalePriceIncVAT", "ForecastPerWeek", "ActualsPerWeek"]


@lru_cache(maxsize=1)
def load_artifacts(metadata_file: str | None = None) -> dict:
    """Load the model chosen in the latest training run (models/latest.json)."""
    if metadata_file is None:
        metadata_file = json.loads((config.MODELS_DIR / "latest.json").read_text())["metadata"]
    meta = json.loads((config.MODELS_DIR / metadata_file).read_text())
    model = joblib.load(config.PROJECT_ROOT / meta["model_paths"][meta["chosen_model"]])
    history = pd.read_csv(config.MODELS_DIR / "product_history.csv")
    products = pd.read_csv(config.PRODUCTS_FILE, dtype=config.PRODUCT_DTYPES)
    return {"model": model, "meta": meta, "history": history, "products": products}


def validate_schema(df: pd.DataFrame, columns) -> None:
    """Input schema check: fail loudly instead of predicting on bad data."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def features_from_history(product_key: int, cat_edition: int, spring_summer: bool,
                          weekly_rows: list[dict], art: dict) -> pd.DataFrame:
    """Turn one product's weekly history (this edition) into model features.

    The returned frame has one row per week; the LAST row is 'now'.
    """
    rows = pd.DataFrame(weekly_rows)
    validate_schema(rows, REQUIRED_HISTORY_COLS)
    prod = art["products"][art["products"]["ProductKey"] == product_key]
    if prod.empty:
        raise KeyError(f"ProductKey {product_key} not found in ProductDetails")
    rows["ProductKey"] = product_key
    rows["CatEdition"] = cat_edition
    rows["SpringSummer"] = bool(spring_summer)
    rows["Status"] = rows["Status"].astype(str).str.strip().str.upper()
    rows = rows.merge(prod, on="ProductKey", how="left")
    hist = art["history"]
    hist = hist[(hist["ProductKey"] == product_key) & (hist["CatEdition"] == cat_edition)]
    if hist.empty:
        # New edition for this product: derive its past from earlier editions
        h = art["history"]
        past = h[(h["ProductKey"] == product_key) & (h["CatEdition"] < cat_edition)]
        labelled = past[~past["CatEdition"].isin(config.LIVE_EDITIONS)].sort_values("CatEdition")
        hist = pd.DataFrame([{"ProductKey": product_key, "CatEdition": cat_edition,
                              "prior_editions": len(past),
                              "prev_discontinued": int(labelled[config.TARGET].iloc[-1]) if len(labelled) else 0,
                              "prev_discontinued_known": int(len(labelled) > 0)}])
    return build_features(rows, hist)


BATCH_INPUT_COLS = ["CatEdition", "SpringSummer", "ProductKey"] + REQUIRED_HISTORY_COLS


def history_for(keys: pd.DataFrame, art: dict) -> pd.DataFrame:
    """Product history (prior_editions, prev_discontinued...) for many product-editions.

    Vectorised version of the fallback in features_from_history: a product-edition
    already in the saved history table uses its row; a new one is derived from
    the product's EARLIER editions only.
    """
    h = art["history"]
    cols = ["ProductKey", "CatEdition", "prior_editions", "prev_discontinued", "prev_discontinued_known"]
    keys = keys[["ProductKey", "CatEdition"]].drop_duplicates()
    known = keys.merge(h[cols], on=["ProductKey", "CatEdition"], how="inner")
    new = keys.merge(known[["ProductKey", "CatEdition"]], how="left", indicator=True)
    new = new[new["_merge"] == "left_only"].drop(columns="_merge")
    if new.empty:
        return known
    past = new.merge(h, on="ProductKey", suffixes=("", "_past"))
    past = past[past["CatEdition_past"] < past["CatEdition"]]
    prior = past.groupby(["ProductKey", "CatEdition"]).size().rename("prior_editions")
    lab = past[~past["CatEdition_past"].isin(config.LIVE_EDITIONS)].sort_values("CatEdition_past")
    last = lab.groupby(["ProductKey", "CatEdition"])[config.TARGET].last().rename("prev_discontinued")
    derived = new.set_index(["ProductKey", "CatEdition"]).join(prior).join(last).reset_index()
    derived["prior_editions"] = derived["prior_editions"].fillna(0).astype(int)
    derived["prev_discontinued_known"] = derived["prev_discontinued"].notna().astype(int)
    derived["prev_discontinued"] = derived["prev_discontinued"].fillna(False).astype(int)
    return pd.concat([known, derived[cols]], ignore_index=True)


def features_from_rows(rows: pd.DataFrame, art: dict) -> tuple[pd.DataFrame, list[int]]:
    """Batch counterpart of features_from_history: weekly rows of MANY products.

    `rows` has the raw catalogue columns (BATCH_INPUT_COLS). Returns the
    engineered features (one row per input row) and the ProductKeys that were
    skipped because they are not in ProductDetails.
    """
    validate_schema(rows, BATCH_INPUT_COLS)
    rows = rows[BATCH_INPUT_COLS].copy()
    rows["Status"] = rows["Status"].astype(str).str.strip().str.upper()
    rows["SpringSummer"] = rows["SpringSummer"].astype(bool)
    prods = art["products"]
    unknown = sorted(set(rows["ProductKey"]) - set(prods["ProductKey"]))
    rows = rows[~rows["ProductKey"].isin(unknown)].merge(prods, on="ProductKey", how="left")
    return build_features(rows, history_for(rows, art)), [int(k) for k in unknown]


def predict_frame(feats: pd.DataFrame, art: dict) -> pd.DataFrame:
    """Score an engineered-feature frame. Returns probability + label."""
    validate_schema(feats, config.INPUT_FEATURES)
    proba = art["model"].predict_proba(feats[config.INPUT_FEATURES])[:, 1]
    thr = art["meta"]["threshold"]
    return pd.DataFrame({"probability": proba, "discontinued_pred": proba >= thr})
