"""
monitor.py - Monitoring of the deployed model (coursework section 5).

Three kinds of monitoring:
  1. Operational  : volume, latency and positive-rate of the predictions the
                    API served (read from monitoring/prediction_log.csv).
  2. Data drift   : Population Stability Index (PSI) of every input feature
                    and of the predicted probability, comparing NEW data with
                    the training reference sample saved at training time.
                    Rule of thumb: PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 drift.
  3. Performance  : once the true outcomes of a refresh are known, recompute
                    ROC-AUC / PR-AUC / F1 and compare with the training CV.

Run:  python -m src.monitor
      -> scores the unlabelled edition 94 as if it were live production data,
         writes monitoring/drift_report.csv, monitoring/drift_psi.png and
         monitoring/performance_by_week_ed93.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .evaluate import compute_metrics


CATEGORICAL = set(config.HIGH_CARD_CATS + config.BINARY_FEATURES)


def psi(expected, actual, bins: int = 10, categorical: bool = False) -> float:
    """Population Stability Index between two 1-D samples.
    Numeric: 10 quantile bins of the reference. Categorical: share of each level."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, bins + 1)))
    if categorical or len(edges) < 3:  # compare category shares
        vals = np.union1d(np.unique(expected), np.unique(actual))
        e = np.array([(expected == v).mean() for v in vals])
        a = np.array([(actual == v).mean() for v in vals])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, edges)[0] / len(expected)
        a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns) -> pd.DataFrame:
    rows = []
    for c in columns:
        v = psi(reference[c], current[c], categorical=c in CATEGORICAL)
        rows.append({"feature": c, "psi": round(v, 4),
                     "status": "DRIFT" if v > 0.25 else ("WATCH" if v > 0.1 else "OK"),
                     "ref_mean": float(reference[c].mean()), "cur_mean": float(current[c].mean())})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def prediction_log_summary(log_file: Path) -> dict:
    """Operational monitoring summary used by the API's /monitoring endpoint."""
    if not Path(log_file).exists():
        return {"n_predictions": 0, "message": "no predictions served yet"}
    log = pd.read_csv(log_file)
    out = {
        "n_predictions": int(len(log)),
        "first": log["timestamp_utc"].iloc[0], "last": log["timestamp_utc"].iloc[-1],
        "model_versions": log["model_version"].value_counts().to_dict(),
        "mean_probability": round(float(log["probability"].mean()), 4),
        "positive_rate": round(float(log["prediction"].astype(str).eq("True").mean()), 4),
        "latency_ms_p50": round(float(log["latency_ms"].median()), 1),
        "latency_ms_p95": round(float(log["latency_ms"].quantile(0.95)), 1),
    }
    # Compare the served-prediction distribution with the training reference
    try:
        from .predict import load_artifacts
        meta = load_artifacts()["meta"]
        ref = pd.read_parquet(config.PROJECT_ROOT / meta["reference_data"], columns=["prediction"])
        out["training_mean_probability"] = round(float(ref["prediction"].mean()), 4)
        if len(log) >= 200:  # PSI is unreliable on tiny samples
            v = psi(ref["prediction"], log["probability"])
            out["prediction_psi"] = round(v, 4)
            out["prediction_drift_status"] = "DRIFT" if v > 0.25 else ("WATCH" if v > 0.1 else "OK")
        else:
            out["prediction_psi"] = f"needs >= 200 logged predictions (have {len(log)})"
    except Exception as e:  # monitoring must never break the API
        out["reference_error"] = str(e)
    return out


def run() -> None:
    from .predict import load_artifacts, predict_frame
    art = load_artifacts()
    meta = art["meta"]
    feats = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    ref = pd.read_parquet(config.PROJECT_ROOT / meta["reference_data"])

    # ---- 1. simulate production: score the live edition 94 ----
    live = feats[feats["CatEdition"].isin(config.LIVE_EDITIONS)].copy()
    live["prediction"] = predict_frame(live, art)["probability"].values
    # Edition 94 only has weeks -24..-13 and is an Autumn/Winter range, so we
    # compare it with the SAME weeks and season of the training reference;
    # otherwise WeeksOut / SpringSummer would show "drift" that is expected.
    matched = ref[ref["WeeksOut"].between(live["WeeksOut"].min(), live["WeeksOut"].max())
                  & ref["SpringSummer"].isin(live["SpringSummer"].unique())]
    numeric = [c for c in config.INPUT_FEATURES if c not in ("DIorDOM",)]
    rep = drift_report(matched, live, numeric + ["prediction"])
    rep.to_csv(config.MONITORING_DIR / "drift_report.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 0.3 * len(rep) + 1))
    col = rep["status"].map({"OK": "#3a9e5f", "WATCH": "#e0a400", "DRIFT": "#d1495b"})
    ax.barh(rep["feature"][::-1], rep["psi"][::-1], color=col[::-1])
    ax.axvline(0.1, ls="--", color="#e0a400", lw=1)
    ax.axvline(0.25, ls="--", color="#d1495b", lw=1)
    ax.set(xlabel="PSI (training reference vs live edition 94)", title="Data drift monitoring")
    fig.savefig(config.MONITORING_DIR / "drift_psi.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # weekly prediction summary for the live edition (what the team would see)
    weekly = live.groupby("WeeksOut").agg(n_products=("ProductKey", "nunique"),
                                          mean_probability=("prediction", "mean"),
                                          flagged_share=("prediction", lambda p: (p >= meta["threshold"]).mean()))
    weekly.to_csv(config.MONITORING_DIR / "live_ed94_weekly_summary.csv")

    # ---- 2. performance monitoring once labels exist (edition 93) ----
    test = feats[feats["CatEdition"].isin(config.TEST_EDITIONS)].copy()
    test["p"] = predict_frame(test, art)["probability"].values
    perf = test.groupby("WeeksOut").apply(
        lambda d: pd.Series(compute_metrics(d[config.TARGET].astype(int), d["p"], meta["threshold"])),
        include_groups=False)
    perf.to_csv(config.MONITORING_DIR / "performance_by_week_ed93.csv")
    cv_pr = meta["cv5"][meta["chosen_model"]]["mean"]["pr_auc"]
    alert = perf["pr_auc"].mean() < cv_pr - 0.05
    summary = {"model_version": meta["version"],
               "features_drifting": rep.loc[rep.status == "DRIFT", "feature"].tolist(),
               "features_watch": rep.loc[rep.status == "WATCH", "feature"].tolist(),
               "prediction_psi": float(rep.loc[rep.feature == "prediction", "psi"].iloc[0]),
               "ed93_mean_pr_auc": round(float(perf["pr_auc"].mean()), 4),
               "cv_pr_auc": round(cv_pr, 4),
               "retrain_alert": bool(alert or (rep.status == "DRIFT").any())}
    (config.MONITORING_DIR / "monitoring_summary.json").write_text(json.dumps(summary, indent=2))
    print(rep.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
