"""
monitor.py - Drift and latency monitoring for the online API (and batch outputs).

    python monitor.py                         recent online requests vs training
    python monitor.py --days 30               widen the window
    python monitor.py --batch predictions/predictions_20261207_144733.csv
                                              also check a batch run's score distribution

Compares the inputs and predictions logged by serve/app.py (SQLite) with the
training reference sample saved next to the deployed model, using the
Population Stability Index (PSI): < psi_watch stable, psi_watch..psi_drift
watch, > psi_drift DRIFT (config.yaml: monitoring.*). Also reports latency
p50 / p95. Prints WARNING lines and exits with code 2 when drift is found, so
a scheduler can alert on it.

Why: a model can stay "up" while its inputs move away from what it learned
(Zillow Offers kept pricing homes on a market that had turned). Checking
input and score distributions every week catches that before people act on
stale predictions. Labels arrive only after the refresh; then re-run
evaluate.py on the new edition to check real performance.

(src/monitor.py is the coursework's offline monitoring of edition 94; this
script monitors what the deployed service actually receives.)
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src import config
from src.settings import project_path, settings

MON = settings["monitoring"]
CATEGORICAL = set(config.HIGH_CARD_CATS + config.LOW_CARD_CATS + config.BINARY_FEATURES)


def psi(expected, actual, bins: int = 10, categorical: bool = False) -> float:
    """Population Stability Index of `actual` against the reference `expected`.
    Numeric: 10 quantile bins of the reference. Categorical: share of each level.
    Same definition as src/monitor.py (kept dependency-free for the serving image)."""
    expected, actual = pd.Series(expected).dropna(), pd.Series(actual).dropna()
    if categorical or not pd.api.types.is_numeric_dtype(expected):
        # numeric codes arrive as 1 from parquet and 1.0 from the JSON log: compare as numbers
        norm = lambda x: x.astype(float) if pd.api.types.is_numeric_dtype(x) else x.astype(str)
        expected, actual = norm(expected), norm(actual)
        levels = sorted(set(expected) | set(actual), key=str)
        e = expected.value_counts(normalize=True).reindex(levels, fill_value=0).values
        a = actual.value_counts(normalize=True).reindex(levels, fill_value=0).values
    else:
        edges = np.unique(np.quantile(expected.astype(float), np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return psi(expected, actual, categorical=True)
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected.astype(float), edges)[0] / len(expected)
        a = np.histogram(actual.astype(float), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


# Requests always describe "now", so their week and season mix differs from the
# training sample by design. Resample the reference to the same mix of these
# columns, then compare everything else (they are not drift, so not reported).
MATCHED_ON = ["WeeksOut", "weeks_observed", "SpringSummer"]


def matched_reference(ref: pd.DataFrame, live: pd.DataFrame, per_row: int = 20) -> pd.DataFrame:
    parts = []
    for (w, ss), n in live.groupby(["WeeksOut", "SpringSummer"]).size().items():
        pool = ref[(ref["WeeksOut"] == w) & (ref["SpringSummer"] == ss)]
        if pool.empty:      # no training rows like this: fall back to the same week only
            pool = ref[ref["WeeksOut"] == w]
        if not pool.empty:
            parts.append(pool.sample(n * per_row, replace=True, random_state=config.RANDOM_STATE))
    return pd.concat(parts) if parts else ref


def status(v: float) -> str:
    return "DRIFT" if v > MON["psi_drift"] else ("WATCH" if v > MON["psi_watch"] else "OK")


def load_requests(days: int) -> pd.DataFrame:
    db = project_path(settings["serving"]["request_log_db"])
    if not db.exists():
        return pd.DataFrame()
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with sqlite3.connect(db) as c:
        return pd.read_sql_query("SELECT * FROM requests WHERE timestamp_utc >= ? ORDER BY id", c, params=(since,))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=MON["recent_days"], help="window of logged requests")
    ap.add_argument("--batch", help="a batch_predict.py output file to check for prediction drift")
    a = ap.parse_args()

    latest = json.loads((config.MODELS_DIR / "latest.json").read_text())["metadata"]
    meta = json.loads((config.MODELS_DIR / latest).read_text())
    ref = pd.read_parquet(config.PROJECT_ROOT / meta["reference_data"])
    print(f"Deployed model {meta['version']}; reference sample {len(ref):,} training rows")

    drift_found = False
    req = load_requests(a.days)
    print(f"\n== Online requests, last {a.days} days: {len(req)} ==")
    if req.empty:
        print("no requests logged yet")
    else:
        lat = req["latency_ms"].sort_values().values
        p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]
        print(f"latency ms: p50 {p(0.5):.1f}  p95 {p(0.95):.1f}  max {lat[-1]:.1f}")
        versions = req["model_version"].value_counts().to_dict()
        print(f"model versions served: {versions}  |  flagged share {req['prediction'].mean():.1%} "
              f"(training reference {(ref['prediction'] >= meta['threshold']).mean():.1%})")
        if len(req) < MON["min_requests_for_drift"]:
            print(f"drift check skipped: needs >= {MON['min_requests_for_drift']} requests (PSI is unreliable below)")
        else:
            feats = pd.DataFrame([json.loads(x) for x in req["features_json"]])
            feats["prediction"] = req["probability"].values
            ref_w = matched_reference(ref, feats)
            rows = [{"feature": c, "psi": round(psi(ref_w[c], feats[c], categorical=c in CATEGORICAL), 4)}
                    for c in config.INPUT_FEATURES + ["prediction"] if c in feats and c not in MATCHED_ON]
            rep = pd.DataFrame(rows).sort_values("psi", ascending=False)
            rep["status"] = rep["psi"].map(status)
            print(rep.head(12).to_string(index=False))
            for r in rep[rep.status == "DRIFT"].itertuples():
                print(f"WARNING: drift in {r.feature} (PSI {r.psi} > {MON['psi_drift']})")
                drift_found = True

    if a.batch:
        b = pd.read_csv(a.batch) if a.batch.endswith(".csv") else pd.read_parquet(a.batch)
        v = psi(ref["prediction"], b["probability"])
        print(f"\n== Batch file {a.batch}: {len(b):,} predictions ==")
        print(f"mean probability {b['probability'].mean():.3f} (training {ref['prediction'].mean():.3f}); "
              f"flagged {b['predicted_discontinued'].mean():.1%}; prediction PSI {v:.3f} -> {status(v)}")
        if status(v) == "DRIFT":
            print(f"WARNING: prediction distribution has drifted (PSI {v:.3f} > {MON['psi_drift']})")
            drift_found = True

    if drift_found:
        print("\nACTION: investigate the drifted inputs; retrain when the new edition's outcomes are known "
              "(python -m src.train), gate it (python evaluate.py), or roll back (python rollback.py).")
        return 2
    print("\nNo drift detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
