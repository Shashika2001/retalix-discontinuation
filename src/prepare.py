"""
prepare.py - Step 1 of the pipeline: raw CSV -> cleaned, feature-rich parquet.

Run:  python -m src.prepare
Outputs:
  data/processed/features.parquet      every weekly snapshot with engineered features
  models/product_history.csv           product-edition history used by the API
  reports/data_quality.json            data-quality + cleaning log
"""
from __future__ import annotations

import json
import time

from . import config
from .data import clean, data_quality_report, load_raw, merge_products
from .features import build_features, product_edition_history


def run() -> None:
    config.ensure_dirs()
    t0 = time.time()
    cat, prod = load_raw()
    print(f"Loaded catalogue {cat.shape}, products {prod.shape} in {time.time()-t0:.1f}s")

    quality = data_quality_report(cat, prod)
    cat, prod, clean_log = clean(cat, prod)
    df = merge_products(cat, prod)

    history = product_edition_history(df)
    feats = build_features(df, history)
    feats.to_parquet(config.PROCESSED_DIR / "features.parquet", index=False)
    history.to_csv(config.MODELS_DIR / "product_history.csv", index=False)

    with open(config.REPORTS_DIR / "data_quality.json", "w") as f:
        json.dump({"quality": quality, "cleaning": clean_log}, f, indent=2, default=str)
    print(f"Saved {feats.shape} features in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run()
