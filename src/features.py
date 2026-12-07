"""
features.py - Feature engineering (coursework section 3).

Every feature only uses information that is available at the moment of the
snapshot (week `WeeksOut`), i.e. the current week and EARLIER weeks of the
same product/edition, plus the outcome of PREVIOUS editions. No future data
is used, so there is no target leakage.

Derived features (feature crossing / domain insight):
  is_RO                  Status == 'RO' (planner has not listed it for the next range)
  weeks_observed         how many weekly snapshots we have seen so far this edition
  ro_share_so_far        share of those weeks the product was 'RO'
  status_switches        how many times the planner flipped RI <-> RO so far
  price_change_pct       price now vs first price this edition (markdowns signal clearance)
  price_dropped          1 if price is >5% below the first price this edition
  forecast_change_1w     week-on-week % change of the forecast
  forecast_to_actual     ForecastPerWeek / ActualsPerWeek  (CROSS: planner optimism vs reality)
  weekly_revenue         SalePriceIncVAT x ActualsPerWeek   (CROSS: money the line earns)
  prior_editions         number of previous catalogue editions the product appeared in
  prev_discontinued      was it flagged discontinued at its previous edition (0/1)
  prev_discontinued_known 1 if the product has a previous edition
  price_was_zero         1 if the raw price was 0 (data error, see data.py) - missing-value indicator
Category-relative features (actuals_rel_category, price_rel_category) are
learned inside the sklearn pipeline (see transformers.py) to avoid leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

PE = ["ProductKey", "CatEdition"]  # one product in one edition = one "product-edition"


def product_edition_history(df: pd.DataFrame) -> pd.DataFrame:
    """One row per product-edition with its label and the product's past.

    prior_editions    : how many earlier editions the product appeared in
    prev_discontinued : label of the product at its previous edition
    Only labelled editions contribute labels (edition 94 is never used as 'prev'
    because it is the latest one).
    """
    pe = (df.groupby(PE, observed=True)[config.TARGET].first()
            .reset_index().sort_values(PE))
    g = pe.groupby("ProductKey")
    pe["prior_editions"] = g.cumcount()
    pe["prev_discontinued"] = g[config.TARGET].shift(1)
    pe["prev_discontinued_known"] = pe["prev_discontinued"].notna().astype("int8")
    pe["prev_discontinued"] = pe["prev_discontinued"].fillna(False).astype("int8")
    return pe[PE + [config.TARGET, "prior_editions", "prev_discontinued", "prev_discontinued_known"]]


def add_snapshot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add within-edition history features. df must hold weekly rows."""
    df = df.sort_values(PE + ["WeeksOut"]).reset_index(drop=True)
    g = df.groupby(PE, observed=True, sort=False)

    # At serving time a raw price of 0 arrives un-cleaned: flag it and let the
    # pipeline's imputer fill it (training data was already cleaned in data.py)
    if "price_was_zero" not in df:
        zero = df["SalePriceIncVAT"] <= 0
        df["price_was_zero"] = zero.astype("int8")
        df.loc[zero, "SalePriceIncVAT"] = np.nan
    df["is_RO"] = (df["Status"].astype(str) == "RO").astype("int8")
    df["weeks_observed"] = g.cumcount() + 1
    df["ro_share_so_far"] = g["is_RO"].cumsum() / df["weeks_observed"]
    switched = (df["is_RO"] != g["is_RO"].shift(1)) & g["is_RO"].shift(1).notna()
    df["status_switches"] = switched.astype("int16").groupby([df["ProductKey"], df["CatEdition"]]).cumsum()

    first_price = g["SalePriceIncVAT"].transform("first")  # first non-missing price
    df["price_change_pct"] = (df["SalePriceIncVAT"] / first_price - 1).astype("float32")
    df["price_dropped"] = (df["price_change_pct"] < -0.05).astype("int8")

    prev_fc = g["ForecastPerWeek"].shift(1)
    df["forecast_change_1w"] = ((df["ForecastPerWeek"] - prev_fc) / (prev_fc.abs() + 1)).fillna(0).astype("float32")

    # Feature crosses
    df["forecast_to_actual"] = (df["ForecastPerWeek"] / (df["ActualsPerWeek"] + 1)).astype("float32")
    df["weekly_revenue"] = (df["SalePriceIncVAT"] * df["ActualsPerWeek"]).astype("float32")

    for c in ("SpringSummer", "Seasonal"):
        if c in df:
            df[c] = df[c].astype("int8")
    return df


def build_features(df: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full feature build: snapshot features + product history.

    `history` is the output of product_edition_history(); if None it is
    computed from df itself (training time). At serving time the API passes
    the saved history table so new rows get the same features.
    """
    out = add_snapshot_features(df)
    if history is None:
        history = product_edition_history(df)
    hist_cols = PE + ["prior_editions", "prev_discontinued", "prev_discontinued_known"]
    out = out.merge(history[hist_cols], on=PE, how="left")
    out["prior_editions"] = out["prior_editions"].fillna(0)
    out["prev_discontinued"] = out["prev_discontinued"].fillna(0).astype("int8")
    out["prev_discontinued_known"] = out["prev_discontinued_known"].fillna(0).astype("int8")
    return out
