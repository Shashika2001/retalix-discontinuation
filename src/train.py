"""
train.py - Step 2 of the pipeline: tune, cross-validate, evaluate, save.

Run:  python -m src.train            (full run, ~20-30 min on 4 CPU cores)
      python -m src.train --quick    (small sample, ~2 min, for demos / the viva)

What it does
  1. Loads data/processed/features.parquet (created by src.prepare).
  2. Time-based split: editions 88-92 train, 93 test, 94 'live' (unlabelled).
  3. Hyper-parameter tuning on a product-grouped sample of the training set:
       * Logistic Regression  -> GridSearchCV
       * Gradient Boosting    -> RandomizedSearchCV
  4. 5-fold StratifiedGroupKFold cross-validation of both tuned models on the
     full training set (groups = ProductKey, so the 24 weekly rows of one
     product never sit in both train and validation folds).
  5. Decision threshold chosen on out-of-fold predictions (max F1).
  6. Refit on all training data, evaluate on edition 93 vs a business baseline.
  7. Select the model with the best CV PR-AUC, save it with a version id and
     metadata, write plots and experiment logs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold,
                                     learning_curve)

from . import config
from . import evaluate as ev
from .data import split_by_edition
from .pipeline import SEARCH_SPACES, build_model


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def log_experiment(row: dict) -> None:
    """Append one line to experiments/experiment_log.csv (simple ML tracking)."""
    path = config.EXPERIMENTS_DIR / "experiment_log.csv"
    cols = ["run_id", "stage", "model", "params", "cv_pr_auc", "cv_roc_auc",
            "test_pr_auc", "test_roc_auc", "test_f1", "n_rows"]
    pd.DataFrame([row]).reindex(columns=cols).to_csv(path, mode="a", header=not path.exists(), index=False)


def sample_by_product(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Sample whole products (all their weekly rows) - keeps groups intact."""
    rng = np.random.default_rng(seed)
    prods = df["ProductKey"].unique()
    keep = rng.choice(prods, size=int(len(prods) * frac), replace=False)
    return df[df["ProductKey"].isin(keep)].reset_index(drop=True)


def xy(df: pd.DataFrame):
    return df[config.INPUT_FEATURES], df[config.TARGET].astype(int).values, df["ProductKey"].values


def file_hash(path, n=2**24) -> str:
    """Short hash of the raw data file -> records which data a model was trained on."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()[:12]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def run(quick: bool = False) -> dict:
    config.ensure_dirs()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    t0 = time.time()
    print(f"=== Run {run_id} (quick={quick}) ===")

    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    train, test, live = split_by_edition(df)
    del df
    if quick:
        train = sample_by_product(train, 0.05, config.RANDOM_STATE)
        test = sample_by_product(test, 0.2, config.RANDOM_STATE)
    print(f"train {train.shape}, test {test.shape}, live {live.shape}")

    X_tr, y_tr, g_tr = xy(train)
    X_te, y_te, _ = xy(test)

    # ---------------- 1. Hyper-parameter tuning ----------------
    tune_df = sample_by_product(train, 0.5 if quick else 0.15, config.RANDOM_STATE)
    X_s, y_s, g_s = xy(tune_df)
    tune_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=config.RANDOM_STATE)
    print(f"Tuning on {len(X_s):,} rows ({tune_df.ProductKey.nunique():,} products)")

    searches = {
        "logreg": GridSearchCV(build_model("logreg"), SEARCH_SPACES["logreg"],
                               scoring="average_precision", cv=tune_cv, n_jobs=3, refit=False),
        "hgb": RandomizedSearchCV(build_model("hgb"), SEARCH_SPACES["hgb"], n_iter=4 if quick else 12,
                                  scoring="average_precision", cv=tune_cv, n_jobs=3,
                                  random_state=config.RANDOM_STATE, refit=False),
    }
    best_params, tuning_tables = {}, {}
    for name, search in searches.items():
        ts = time.time()
        search.fit(X_s, y_s, groups=g_s)
        res = pd.DataFrame(search.cv_results_)
        cols = [c for c in res.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time"]
        res = res[cols].sort_values("rank_test_score")
        res.to_csv(config.EXPERIMENTS_DIR / f"tuning_{name}_{run_id}.csv", index=False)
        tuning_tables[name] = res
        best_params[name] = search.best_params_
        print(f"[{name}] best PR-AUC={search.best_score_:.4f} params={search.best_params_} ({time.time()-ts:.0f}s)")
        log_experiment({"run_id": run_id, "stage": "tuning", "model": name,
                        "params": json.dumps(search.best_params_, default=str),
                        "cv_pr_auc": round(search.best_score_, 5), "n_rows": len(X_s)})

    # ---------------- 2. 5-fold grouped, stratified CV ----------------
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    folds = list(cv.split(X_tr, y_tr, groups=g_tr))
    cv_results, oof = {}, {}
    for name in ("logreg", "hgb"):
        oof[name] = np.zeros(len(y_tr))
        fold_scores = []
        for k, (i_tr, i_va) in enumerate(folds):
            ts = time.time()
            m = build_model(name, **best_params[name]).fit(X_tr.iloc[i_tr], y_tr[i_tr])
            p = m.predict_proba(X_tr.iloc[i_va])[:, 1]
            oof[name][i_va] = p
            s = ev.compute_metrics(y_tr[i_va], p)
            s["fold"] = k + 1
            fold_scores.append(s)
            print(f"  [{name}] fold {k+1}: ROC-AUC={s['roc_auc']:.4f} PR-AUC={s['pr_auc']:.4f} ({time.time()-ts:.0f}s)")
        fs = pd.DataFrame(fold_scores)
        fs.to_csv(config.EXPERIMENTS_DIR / f"cv_folds_{name}_{run_id}.csv", index=False)
        cv_results[name] = {"mean": fs.drop(columns="fold").mean().to_dict(),
                            "std": fs.drop(columns="fold").std().to_dict()}
        log_experiment({"run_id": run_id, "stage": "cv5", "model": name,
                        "params": json.dumps(best_params[name], default=str),
                        "cv_pr_auc": round(cv_results[name]["mean"]["pr_auc"], 5),
                        "cv_roc_auc": round(cv_results[name]["mean"]["roc_auc"], 5),
                        "n_rows": len(X_tr)})

    thresholds = {n: ev.best_f1_threshold(y_tr, oof[n]) for n in oof}

    # ---------------- 2b. Forward-chaining (temporal) CV ----------------
    # Random/grouped folds mix editions, so the model sees the 'future'.
    # Here we always train on PAST editions and validate on the NEXT one,
    # exactly how the model will be used. (Also avoids prev_discontinued of a
    # later edition revealing the label of the validation edition.)
    eds = train["CatEdition"].values
    temporal = {}
    for name in ("logreg", "hgb"):
        rows = []
        for e in config.TRAIN_EDITIONS[2:]:
            i_tr, i_va = np.where(eds < e)[0], np.where(eds == e)[0]
            ts = time.time()
            m = build_model(name, **best_params[name]).fit(X_tr.iloc[i_tr], y_tr[i_tr])
            s = ev.compute_metrics(y_tr[i_va], m.predict_proba(X_tr.iloc[i_va])[:, 1], thresholds[name])
            s["validation_edition"] = e
            rows.append(s)
            print(f"  [{name}] temporal: train<{e} -> val {e}: ROC-AUC={s['roc_auc']:.4f} PR-AUC={s['pr_auc']:.4f} ({time.time()-ts:.0f}s)")
        tdf = pd.DataFrame(rows)
        tdf.to_csv(config.EXPERIMENTS_DIR / f"cv_temporal_{name}_{run_id}.csv", index=False)
        temporal[name] = tdf.drop(columns="validation_edition").mean().to_dict()
        log_experiment({"run_id": run_id, "stage": "cv_temporal", "model": name,
                        "params": json.dumps(best_params[name], default=str),
                        "cv_pr_auc": round(temporal[name]["pr_auc"], 5),
                        "cv_roc_auc": round(temporal[name]["roc_auc"], 5), "n_rows": len(X_tr)})

    # ---------------- 3. Final fit + hold-out test ----------------
    final_models, test_proba, test_metrics = {}, {}, {}
    for name in ("logreg", "hgb"):
        ts = time.time()
        final_models[name] = build_model(name, **best_params[name]).fit(X_tr, y_tr)
        test_proba[name] = final_models[name].predict_proba(X_te)[:, 1]
        test_metrics[name] = ev.compute_metrics(y_te, test_proba[name], thresholds[name])
        print(f"[{name}] TEST: {json.dumps({k: round(v, 4) for k, v in test_metrics[name].items()})} ({time.time()-ts:.0f}s)")
        log_experiment({"run_id": run_id, "stage": "test_ed93", "model": name,
                        "params": json.dumps(best_params[name], default=str),
                        "test_pr_auc": round(test_metrics[name]["pr_auc"], 5),
                        "test_roc_auc": round(test_metrics[name]["roc_auc"], 5),
                        "test_f1": round(test_metrics[name]["f1"], 5), "n_rows": len(X_te)})

    # Business baseline: trust the planner's current Status (RO = will be discontinued)
    base = X_te["is_RO"].values.astype(float)
    test_proba["baseline"] = base
    test_metrics["baseline"] = ev.compute_metrics(y_te, base, 0.5)
    print(f"[baseline] TEST: {json.dumps({k: round(v, 4) for k, v in test_metrics['baseline'].items()})}")

    # ---------------- 4. Model selection ----------------
    # Selection uses TRAINING-side evidence only (test set stays untouched):
    # mean of grouped-CV and temporal-CV PR-AUC.
    sel = {n: (cv_results[n]["mean"]["pr_auc"] + temporal[n]["pr_auc"]) / 2 for n in ("logreg", "hgb")}
    chosen = max(sel, key=sel.get)
    print(f"Chosen model: {chosen}")

    # ---------------- 5. Plots ----------------
    ev.plot_roc(y_te, test_proba)
    ev.plot_pr(y_te, test_proba)
    ev.plot_calibration(y_te, test_proba)
    ev.plot_confusion(y_te, (test_proba[chosen] >= thresholds[chosen]).astype(int), "confusion_matrix.png",
                      f"{ev.LABELS[chosen]} - test edition 93\n(threshold {thresholds[chosen]:.2f})")
    ev.plot_confusion(y_te, base.astype(int), "confusion_matrix_baseline.png", "Baseline (Status == RO) - test edition 93")
    scores = pd.DataFrame({"WeeksOut": X_te["WeeksOut"].values, "y": y_te, **test_proba})
    ev.plot_metric_by_weeksout(scores)
    by_week = scores.groupby("WeeksOut").apply(
        lambda d: pd.Series({k: ev.roc_auc_score(d["y"], d[k]) for k in ("hgb", "logreg", "baseline")}), include_groups=False)
    by_week.to_csv(config.REPORTS_DIR / "auc_by_weeksout.csv")

    # learning curve (chosen model, sample, grouped CV)
    lc_df = sample_by_product(train, 0.5 if quick else 0.2, config.RANDOM_STATE + 1)
    Xl, yl, gl = xy(lc_df)
    sizes, tr_s, va_s = learning_curve(build_model(chosen, **best_params[chosen]), Xl, yl, groups=gl,
                                       train_sizes=np.linspace(0.1, 1.0, 5), cv=StratifiedGroupKFold(3),
                                       scoring="average_precision", n_jobs=3)
    ev.plot_learning_curve(sizes, tr_s, va_s)

    # permutation importance on a test sample
    idx = np.random.default_rng(config.RANDOM_STATE).choice(len(X_te), size=min(60000, len(X_te)), replace=False)
    pi = permutation_importance(final_models[chosen], X_te.iloc[idx], y_te[idx], scoring="average_precision",
                                n_repeats=3, random_state=config.RANDOM_STATE, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=config.INPUT_FEATURES)
    imp.sort_values(ascending=False).to_csv(config.REPORTS_DIR / "feature_importance.csv")
    ev.plot_importance(imp)

    # logistic regression coefficients (interpretability)
    lr = final_models["logreg"]
    names = lr.named_steps["prep"].get_feature_names_out()
    pd.Series(lr.named_steps["model"].coef_[0], index=names).sort_values().to_csv(config.REPORTS_DIR / "logreg_coefficients.csv")

    # ---------------- 6. Save versioned artefacts ----------------
    version = f"v{config.MODEL_VERSION}_{run_id}" + ("_quick" if quick else "")
    paths = {}
    for name, m in final_models.items():
        p = config.MODELS_DIR / f"discontinuation_{name}_{version}.joblib"
        joblib.dump(m, p, compress=3)
        paths[name] = str(p.relative_to(config.PROJECT_ROOT))

    # reference distribution for monitoring (drift baseline)
    ref = train.sample(min(200000, len(train)), random_state=config.RANDOM_STATE)
    ref_scores = final_models[chosen].predict_proba(ref[config.INPUT_FEATURES])[:, 1]
    ref_out = ref[config.INPUT_FEATURES].copy()
    ref_out["prediction"] = ref_scores
    ref_out.to_parquet(config.MODELS_DIR / f"reference_{version}.parquet", index=False)

    metadata = {
        "version": version, "run_id": run_id, "created_utc": run_id, "quick": quick,
        "chosen_model": chosen, "model_paths": paths,
        "reference_data": f"models/reference_{version}.parquet",
        "threshold": thresholds[chosen], "thresholds": thresholds,
        "best_params": {k: {p: (None if v is None else v) for p, v in d.items()} for k, d in best_params.items()},
        "cv5": cv_results, "cv_temporal": temporal, "selection_score": sel, "test_edition_93": test_metrics,
        "train_editions": config.TRAIN_EDITIONS, "test_editions": config.TEST_EDITIONS,
        "n_train_rows": int(len(X_tr)), "n_test_rows": int(len(X_te)),
        "input_features": config.INPUT_FEATURES,
        "raw_data_md5_prefix": file_hash(config.CATALOGUE_FILE),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    meta_path = config.MODELS_DIR / f"metadata_{version}.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str))
    (config.MODELS_DIR / "latest.json").write_text(json.dumps({"metadata": meta_path.name}, indent=2))
    print(f"Saved artefacts as {version} in {time.time()-t0:.0f}s")
    return metadata


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="run on a small sample")
    run(**vars(ap.parse_args()))
