"""
evaluate.py - Pre-deployment evaluation gate for the deployed model.

    python evaluate.py               evaluate on the held-out edition and apply the gate
    python evaluate.py --gate-only   re-apply the gate to the saved report (no data needed: CI)

Writes reports/eval_report.md and reports/eval_report.json, prints
"GATE PASSED" or "GATE FAILED: ...", and exits with code 1 if the gate fails.

What it checks
  1. Baselines on the same rows: random (uniform), random (label distribution),
     zero-rule (always the majority class) and the business heuristic
     "discontinued if the planner's Status is RO".
  2. Slices: each true class, DIorDOM, Seasonal, weeks-before-refresh band,
     new vs returning products, and each department (HierarchyLevel2).
  3. Gate: the model must beat the zero-rule baseline on accuracy AND F1, and
     every critical slice (config.yaml: gate.critical_slices) must have
     F1 >= gate.min_slice_f1 and be no more than gate.max_slice_f1_drop below
     the overall F1.

Uses the training code unchanged: the model, threshold and features come from
src.predict / src.features, exactly as in serving.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src import config
from src.predict import load_artifacts, predict_frame
from src.settings import project_path, settings

EV = settings["evaluation"]
GATE = settings["gate"]


# --------------------------------------------------------------------------- metrics
def scores(y, pred) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    return {"rows": int(len(y)), "positive_rate": round(float(y.mean()), 4),
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4)}


def baselines(y: np.ndarray, is_ro: np.ndarray, seed: int = config.RANDOM_STATE) -> dict:
    rng = np.random.default_rng(seed)
    majority = int(y.mean() >= 0.5)
    return {
        "random_uniform": scores(y, rng.integers(0, 2, len(y))),
        "random_label_distribution": scores(y, rng.random(len(y)) < y.mean()),
        f"zero_rule (always {'discontinued' if majority else 'kept'})": scores(y, np.full(len(y), majority)),
        "heuristic (Status == RO)": scores(y, is_ro),
    }


# --------------------------------------------------------------------------- slices
def add_slice_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["class"] = np.where(df[config.TARGET], "discontinued", "kept")
    df["weeks_band"] = pd.cut(df["WeeksOut"], [-25, -17, -9, 0],
                              labels=["early (-24..-17)", "mid (-16..-9)", "late (-8..-1)"]).astype(str)
    df["new_vs_returning"] = np.where(df["prior_editions"] == 0, "new product", "returning product")
    df["Seasonal"] = np.where(df["Seasonal"] == 1, "seasonal", "non-seasonal")
    df["DIorDOM"] = df["DIorDOM"].astype(str)
    df["department"] = "H2=" + df["HierarchyLevel2"].astype(str)
    return df


SLICE_FAMILIES = ["class", "DIorDOM", "Seasonal", "weeks_band", "new_vs_returning", "department"]


def slice_table(df: pd.DataFrame, overall: dict) -> list[dict]:
    rows = []
    for fam in SLICE_FAMILIES:
        for value, g in df.groupby(fam, observed=True):
            s = scores(g[config.TARGET], g["pred"])
            # A slice of one true class has no meaningful F1: judge it on accuracy
            # (= recall of that class) instead.
            metric = "accuracy" if fam == "class" else "f1"
            if metric == "accuracy":  # precision/F1 are undefined within one true class
                s.update(precision=None, f1=None, **({"recall": None} if s["positive_rate"] == 0 else {}))
            too_small = s["rows"] < EV["min_slice_rows"]
            one_class = metric == "f1" and s["positive_rate"] in (0, 1)
            skip = "too small" if too_small else ("single class" if one_class else "")
            drop = round(overall[metric] - s[metric], 4)
            rows.append({"family": fam, "slice": str(value), "metric": metric, **s,
                         "drop_vs_overall": drop, "small": bool(skip), "skip_reason": skip,
                         "flagged": bool(not skip and drop > EV["flag_f1_drop"])})
    return rows


# --------------------------------------------------------------------------- gate
def apply_gate(report: dict) -> list[str]:
    """Return the list of gate failures (empty = pass). Uses current config.yaml."""
    fails = []
    model, zero = report["model_metrics"], report["zero_rule"]
    for m in ("accuracy", "f1"):
        if model[m] <= zero[m]:
            fails.append(f"model {m} {model[m]} does not beat zero-rule {zero[m]}")
    for s in report["slices"]:
        if s["family"] not in GATE["critical_slices"] or s["small"] or s["metric"] != "f1":
            continue
        name = f"{s['family']}={s['slice']}"
        if s["f1"] < GATE["min_slice_f1"]:
            fails.append(f"critical slice {name}: F1 {s['f1']} < min {GATE['min_slice_f1']}")
        if s["drop_vs_overall"] > GATE["max_slice_f1_drop"]:
            fails.append(f"critical slice {name}: F1 {s['drop_vs_overall']} below overall "
                         f"(max allowed {GATE['max_slice_f1_drop']})")
    return fails


# --------------------------------------------------------------------------- report
def to_markdown(r: dict, fails: list[str]) -> str:
    def table(rows, cols):
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join(str(x.get(c, "")) for c in cols) + " |" for x in rows]
        return "\n".join(out)

    def status(s):
        flag = "**FLAG**" if s["flagged"] else (f"({s.get('skip_reason') or 'small'})" if s["small"] else "")
        return {**{k: ("–" if v is None else v) for k, v in s.items()}, "flagged": flag}

    m = r["model_metrics"]
    lines = [
        f"# Evaluation report – model {r['model_version']}",
        "",
        f"Generated {r['generated_utc']} on held-out edition {r['test_edition']} "
        f"({m['rows']:,} weekly snapshots, {m['positive_rate']:.1%} discontinued). "
        f"Decision threshold {r['threshold']:.3f}.",
        "",
        f"**Gate: {'PASSED' if not fails else 'FAILED'}**" + ("" if not fails else "\n\n- " + "\n- ".join(fails)),
        "",
        "## Model vs baselines",
        "",
        table([{"name": "**deployed model**", **m}] + [{"name": k, **v} for k, v in r["baselines"].items()],
              ["name", "accuracy", "precision", "recall", "f1"]),
        "",
        f"Data is imbalanced ({m['positive_rate']:.1%} positive): the zero-rule baseline already scores "
        f"{r['zero_rule']['accuracy']:.1%} accuracy with F1 = 0, so accuracy alone is misleading. "
        "F1 (and PR-AUC, " f"{r['pr_auc']:.3f} for the model) are the deciding metrics.",
        "",
        "## Slices",
        "",
        f"Flagged = at least {EV['flag_f1_drop']} below the overall score on slices of at least "
        f"{EV['min_slice_rows']:,} rows. Class slices use accuracy (= recall of that class); "
        "single-class slices have no meaningful F1 and are not flagged. "
        f"Critical families for the gate: {', '.join(GATE['critical_slices'])}.",
        "",
        table([status(s) for s in r["slices"] if s["family"] != "department"],
              ["family", "slice", "rows", "positive_rate", "precision", "recall", "f1", "accuracy", "flagged"]),
        "",
        "### Departments (HierarchyLevel2), worst F1 first",
        "",
        table(sorted([status(s) for s in r["slices"] if s["family"] == "department"], key=lambda s: s["f1"]),
              ["slice", "rows", "positive_rate", "precision", "recall", "f1", "flagged"]),
        "",
        "## Time periods",
        "",
        f"Edition {r['test_edition']} is a single season, so seasons cannot be sliced on the test set. "
        "Forward-chaining CV from training (train on earlier editions, validate on the next) gives:",
        "",
        table(r["temporal_cv"], ["validation_edition", "season", "precision", "recall", "f1"]),
        "",
    ]
    return "\n".join(lines)


def build_report() -> dict:
    art = load_artifacts()
    meta = art["meta"]
    path = config.PROCESSED_DIR / "features.parquet"
    if not path.exists():
        sys.exit(f"{path} not found: run `python -m src.prepare` first (or use --gate-only).")
    df = pd.read_parquet(path, filters=[("CatEdition", "==", EV["test_edition"])])
    out = predict_frame(df, art)
    df["pred"] = out["discontinued_pred"].values
    y = df[config.TARGET].astype(int).values

    from sklearn.metrics import average_precision_score
    model_metrics = scores(y, df["pred"])
    base = baselines(y, df["is_RO"].values)
    zero_key = next(k for k in base if k.startswith("zero_rule"))

    tcv_file = config.EXPERIMENTS_DIR / f"cv_temporal_{meta['chosen_model']}_{meta['run_id']}.csv"
    tcv = []
    if tcv_file.exists():
        t = pd.read_csv(tcv_file)
        season = pd.read_parquet(path, columns=["CatEdition", "SpringSummer"]).drop_duplicates()
        sm = dict(zip(season["CatEdition"], season["SpringSummer"]))
        tcv = [{"validation_edition": int(r.validation_edition),
                "season": "spring/summer" if sm.get(r.validation_edition) else "autumn/winter",
                **{k: round(float(getattr(r, k)), 4) for k in ("precision", "recall", "f1")}}
               for r in t.itertuples()]

    return {
        "model_version": meta["version"], "chosen_model": meta["chosen_model"],
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_edition": EV["test_edition"], "threshold": meta["threshold"],
        "pr_auc": round(float(average_precision_score(y, out["probability"])), 4),
        "model_metrics": model_metrics, "baselines": base, "zero_rule": base[zero_key],
        "slices": slice_table(add_slice_columns(df), model_metrics),
        "temporal_cv": tcv,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-only", action="store_true",
                    help="re-check the saved report against config.yaml (no data needed)")
    a = ap.parse_args()
    json_path, md_path = project_path(EV["report_json"]), project_path(EV["report_md"])

    if a.gate_only:
        report = json.loads(json_path.read_text())
        deployed = json.loads((config.MODELS_DIR / "latest.json").read_text())["metadata"]
        if f"metadata_{report['model_version']}.json" != deployed:
            print(f"GATE FAILED: report is for {report['model_version']}, but latest.json deploys {deployed}. "
                  "Re-run `python evaluate.py` with the data.")
            return 1
    else:
        report = build_report()

    fails = apply_gate(report)
    report["gate"] = {"passed": not fails, "failures": fails,
                      "settings": {k: GATE[k] for k in ("min_slice_f1", "max_slice_f1_drop", "critical_slices")}}
    if not a.gate_only:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2))
        md_path.write_text(to_markdown(report, fails))
        print(f"Wrote {md_path.relative_to(config.PROJECT_ROOT)} and {json_path.relative_to(config.PROJECT_ROOT)}")

    m, z = report["model_metrics"], report["zero_rule"]
    print(f"model {report['model_version']}: accuracy {m['accuracy']} F1 {m['f1']} | "
          f"zero-rule accuracy {z['accuracy']} F1 {z['f1']}")
    flagged = [f"{s['family']}={s['slice']}" for s in report["slices"] if s["flagged"]]
    if flagged:
        print(f"Flagged slices ({len(flagged)}): {', '.join(flagged)}")
    if fails:
        print("GATE FAILED:\n  - " + "\n  - ".join(fails))
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
