"""
batch_predict.py - Score many products at once (the weekly batch job).

    python batch_predict.py --input CatalogueDiscontinuation.csv --edition 94
    python batch_predict.py --input weekly_load.parquet --output predictions/risk_list.csv --all-weeks

Input : a CSV or Parquet file with the raw catalogue columns
        CatEdition, SpringSummer, ProductKey, WeeksOut, Status,
        SalePriceIncVAT, ForecastPerWeek, ActualsPerWeek
        (extra columns such as DiscontinuedTF are ignored).
Output: one row per product-edition (its latest week), or per input row with
        --all-weeks: ProductKey, CatEdition, WeeksOut, probability,
        predicted_discontinued, model_version, scored_at_utc.
        Written as CSV or Parquet (by extension) under batch.output_dir.

Features come from src.predict.features_from_rows -> src.features.build_features,
the same code as training and the online API. Each run is appended to
batch.run_log (rows in/out, skipped products, runtime, positive rate).
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config
from src.predict import BATCH_INPUT_COLS, features_from_rows, load_artifacts, predict_frame
from src.settings import project_path, settings

log = logging.getLogger("batch_predict")


def read_any(path: Path, edition: int | None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=BATCH_INPUT_COLS,
                             filters=[("CatEdition", "==", edition)] if edition else None)
    else:
        df = pd.read_csv(path, usecols=BATCH_INPUT_COLS,
                         dtype={k: v for k, v in config.CATALOGUE_DTYPES.items() if k in BATCH_INPUT_COLS})
        if edition:
            df = df[df["CatEdition"] == edition]
    return df.reset_index(drop=True)


def write_any(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False) if path.suffix == ".parquet" else df.to_csv(path, index=False)


def run(input_path: Path, output_path: Path | None, edition: int | None, all_weeks: bool) -> dict:
    t0 = time.perf_counter()
    art = load_artifacts()
    version = art["meta"]["version"]
    rows = read_any(input_path, edition)
    log.info("read %d rows (%d products) from %s", len(rows), rows["ProductKey"].nunique(), input_path)
    if rows.empty:
        raise SystemExit("no input rows (check --edition)")

    feats, unknown = features_from_rows(rows, art)
    if unknown:
        log.warning("skipped %d products not in ProductDetails, e.g. %s", len(unknown), unknown[:5])
    scored = predict_frame(feats, art)
    out = feats[["ProductKey", "CatEdition", "WeeksOut"]].copy()
    out["probability"] = scored["probability"].round(5).values
    out["predicted_discontinued"] = scored["discontinued_pred"].values
    if not all_weeks:   # the latest available week of each product-edition = "now"
        out = out.sort_values("WeeksOut").groupby(["ProductKey", "CatEdition"], as_index=False).tail(1)
    out = out.sort_values("probability", ascending=False).reset_index(drop=True)
    out["model_version"] = version
    out["scored_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if output_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = project_path(settings["batch"]["output_dir"]) / f"predictions_{stamp}.csv"
    write_any(out, output_path)
    runtime = time.perf_counter() - t0

    summary = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "model_version": version, "input": str(input_path), "edition": edition or "all",
               "rows_in": len(rows), "rows_skipped_unknown_product": int(len(rows) - len(feats)),
               "rows_out": len(out), "positive_rate": round(float(out["predicted_discontinued"].mean()), 4),
               "runtime_s": round(runtime, 2), "output": str(output_path)}
    run_log = project_path(settings["batch"]["run_log"])
    run_log.parent.mkdir(parents=True, exist_ok=True)
    new = not run_log.exists()
    with open(run_log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)
    log.info("wrote %d predictions to %s in %.1fs (%.1f%% flagged)", len(out), output_path, runtime,
             100 * summary["positive_rate"])
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="CSV or Parquet with the raw catalogue columns")
    ap.add_argument("--output", type=Path, help="output .csv or .parquet (default: batch.output_dir)")
    ap.add_argument("--edition", type=int, help="only score this CatEdition")
    ap.add_argument("--all-weeks", action="store_true", help="one prediction per input row, not per product")
    a = ap.parse_args()
    if not a.input.exists():
        sys.exit(f"input not found: {a.input}")
    run(a.input, a.output, a.edition, a.all_weeks)


if __name__ == "__main__":
    main()
