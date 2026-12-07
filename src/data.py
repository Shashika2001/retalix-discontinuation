"""
data.py - Data ingestion, data-quality checks and cleaning.

Steps covered (coursework section 1):
  * load_raw()            -> reproducible ingestion with explicit dtypes
  * data_quality_report() -> % missing, duplicates, inconsistencies
  * clean()               -> consistency fixes + invalid-value handling
  * merge_products()      -> join product attributes onto weekly snapshots
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from . import config


# ---------------------------------------------------------------------------
# 1. Ingestion
# ---------------------------------------------------------------------------
def load_raw(nrows: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read both CSV files with memory-efficient dtypes.

    The catalogue file is 165 MB / 3.6M rows. Declaring dtypes up front
    (int8 for WeeksOut, float32 for money, category for Status) cuts memory
    use from ~400 MB to ~90 MB and makes every later step faster.
    """
    cat = pd.read_csv(config.CATALOGUE_FILE, dtype=config.CATALOGUE_DTYPES, nrows=nrows)
    prod = pd.read_csv(config.PRODUCTS_FILE, dtype=config.PRODUCT_DTYPES)
    return cat, prod


# ---------------------------------------------------------------------------
# 2. Data quality
# ---------------------------------------------------------------------------
def data_quality_report(cat: pd.DataFrame, prod: pd.DataFrame) -> dict:
    """Quantify missing values, duplicates and logical inconsistencies."""
    key = ["CatEdition", "ProductKey", "WeeksOut"]
    per_pe = cat.groupby(["CatEdition", "ProductKey"], observed=True)[config.TARGET].nunique()
    report = {
        "catalogue_shape": cat.shape,
        "products_shape": prod.shape,
        "pct_missing_catalogue": (cat.isna().mean() * 100).round(3).to_dict(),
        "pct_missing_products": (prod.isna().mean() * 100).round(3).to_dict(),
        "duplicate_rows_catalogue": int(cat.duplicated().sum()),
        "duplicate_keys_catalogue": int(cat.duplicated(key).sum()),
        "duplicate_productkeys_products": int(prod["ProductKey"].duplicated().sum()),
        "catalogue_products_missing_details": int((~cat["ProductKey"].isin(prod["ProductKey"])).sum()),
        # Inconsistencies found during EDA
        "zero_price_rows": int((cat["SalePriceIncVAT"] <= 0).sum()),
        "zero_forecast_rows": int((cat["ForecastPerWeek"] <= 0).sum()),
        "zero_actuals_rows": int((cat["ActualsPerWeek"] <= 0).sum()),
        "negative_values": int((cat[["SalePriceIncVAT", "ForecastPerWeek", "ActualsPerWeek"]] < 0).sum().sum()),
        "target_varies_within_product_edition": int((per_pe > 1).sum()),
        "edition_target_rate": cat.groupby("CatEdition")[config.TARGET].mean().round(3).to_dict(),
        "edition_weeksout_range": cat.groupby("CatEdition")["WeeksOut"].agg(["min", "max"]).to_dict("index"),
    }
    return report


# ---------------------------------------------------------------------------
# 3. Cleaning
# ---------------------------------------------------------------------------
def clean(cat: pd.DataFrame, prod: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Apply consistency fixes. Returns cleaned frames + a log of what changed.

    Fixes applied (each one is justified in the notebook):
      1. Text categories stripped/upper-cased (Status, DIorDOM) so 'ri ' == 'RI'.
      2. Exact duplicate rows dropped (none expected, but the step is defensive).
      3. A sale price of 0 is impossible for a listed product -> treated as
         missing and filled with the same product's last known price in that
         edition (forward then backward fill); the rest with the category median.
      4. Edition 94 is flagged as 'live': it has only WeeksOut -24..-13 and a
         100% discontinued rate, which is a labelling artefact, not reality.
    Outliers (extreme prices/forecasts) are NOT removed here: they are capped
    inside the sklearn pipeline (Winsorizer) so the cap is learned from the
    training data only and avoids leakage.
    """
    log: dict = {}
    cat = cat.copy()
    prod = prod.copy()

    # 1. consistency of text categories
    cat["Status"] = cat["Status"].astype(str).str.strip().str.upper().astype("category")
    prod["DIorDOM"] = prod["DIorDOM"].astype(str).str.strip().str.upper().astype("category")
    log["status_levels"] = sorted(cat["Status"].unique().tolist())
    log["diordom_levels"] = sorted(prod["DIorDOM"].unique().tolist())

    # 2. duplicates
    n0 = len(cat)
    cat = cat.drop_duplicates()
    prod = prod.drop_duplicates("ProductKey")
    log["duplicates_removed"] = n0 - len(cat)

    # 3. invalid prices -> NaN -> impute (most specific source first)
    #    EDA: 94% of zero-price product-editions are zero in EVERY week, so a
    #    within-edition fill is rarely enough. Order used:
    #      a) same product, neighbouring week of the same edition (ffill/bfill)
    #      b) same product's median price in its other editions
    #      c) median price of its product type (HierarchyLevel1)
    #    A flag price_was_zero is kept: zero-price rows are discontinued 62% of
    #    the time vs 34% overall, so "price missing" is itself informative.
    bad = cat["SalePriceIncVAT"] <= 0
    log["zero_prices_fixed"] = int(bad.sum())
    cat["price_was_zero"] = bad.astype("int8")
    cat.loc[bad, "SalePriceIncVAT"] = np.nan
    cat = cat.sort_values(["ProductKey", "CatEdition", "WeeksOut"]).reset_index(drop=True)
    pe = ["ProductKey", "CatEdition"]
    cat["SalePriceIncVAT"] = cat.groupby(pe, observed=True)["SalePriceIncVAT"].ffill()
    cat["SalePriceIncVAT"] = cat.groupby(pe, observed=True)["SalePriceIncVAT"].bfill()
    log["filled_same_edition"] = int(log["zero_prices_fixed"] - cat["SalePriceIncVAT"].isna().sum())
    n = cat["SalePriceIncVAT"].isna().sum()
    cat["SalePriceIncVAT"] = cat["SalePriceIncVAT"].fillna(cat.groupby("ProductKey")["SalePriceIncVAT"].transform("median"))
    log["filled_other_editions"] = int(n - cat["SalePriceIncVAT"].isna().sum())
    n = cat["SalePriceIncVAT"].isna().sum()
    h1 = cat["ProductKey"].map(prod.set_index("ProductKey")["HierarchyLevel1"])
    cat["SalePriceIncVAT"] = cat["SalePriceIncVAT"].fillna(cat.groupby(h1)["SalePriceIncVAT"].transform("median"))
    log["filled_category_median"] = int(n - cat["SalePriceIncVAT"].isna().sum())
    still = cat["SalePriceIncVAT"].isna()
    log["filled_global_median"] = int(still.sum())
    cat.loc[still, "SalePriceIncVAT"] = cat["SalePriceIncVAT"].median()

    # 4. split flag for the unreliable edition
    cat["is_live"] = cat["CatEdition"].isin(config.LIVE_EDITIONS)
    log["live_rows"] = int(cat["is_live"].sum())
    return cat, prod, log


def merge_products(cat: pd.DataFrame, prod: pd.DataFrame) -> pd.DataFrame:
    """Left-join product attributes (every catalogue product has details)."""
    df = cat.merge(prod, on="ProductKey", how="left", validate="many_to_one")
    assert df["Supplier"].notna().all(), "Some catalogue products have no ProductDetails row"
    return df


def split_by_edition(df: pd.DataFrame):
    """Time-based split: train on past refreshes, test on the latest labelled one."""
    train = df[df["CatEdition"].isin(config.TRAIN_EDITIONS)].reset_index(drop=True)
    test = df[df["CatEdition"].isin(config.TEST_EDITIONS)].reset_index(drop=True)
    live = df[df["CatEdition"].isin(config.LIVE_EDITIONS)].reset_index(drop=True)
    return train, test, live
