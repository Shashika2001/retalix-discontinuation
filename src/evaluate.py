"""
evaluate.py - Metrics and result plots (coursework section 5).

Why these metrics?
  * ROC-AUC  : ranking quality independent of the threshold.
  * PR-AUC   : (average precision) more informative than ROC when the positive
               class (discontinued, ~34%) is the minority.
  * Precision: of the products we flag, how many really get discontinued
               (cost of a false alarm = unnecessary markdown / lost sales).
  * Recall   : of the products that get discontinued, how many we catch
               (cost of a miss = overstock that ends in clearance).
  * F1       : balance of the two, used to choose the decision threshold.
Accuracy is reported but not used to choose models: predicting 'never
discontinued' already scores ~66%.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from . import config

COLORS = {"logreg": "#2a6fdb", "hgb": "#e4572e", "baseline": "#7a7a7a"}
LABELS = {"logreg": "Logistic Regression", "hgb": "Gradient Boosting (HGB)",
          "baseline": "Baseline: Status == RO"}


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "threshold": threshold,
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 (chosen on out-of-fold TRAINING predictions)."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[np.argmax(f1[:-1])])


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc(y, probas: dict, title="ROC curve - test edition 93"):
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=COLORS[k], lw=2, label=f"{LABELS[k]} (AUC={roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=title)
    ax.legend(loc="lower right", frameon=False)
    return _save(fig, "roc_curve.png")


def plot_pr(y, probas: dict, title="Precision-recall curve - test edition 93"):
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, p in probas.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, color=COLORS[k], lw=2, label=f"{LABELS[k]} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(np.mean(y), ls="--", color="#bbbbbb", lw=1, label=f"Random ({np.mean(y):.2f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=title, ylim=(0, 1.02))
    ax.legend(loc="lower left", frameon=False)
    return _save(fig, "pr_curve.png")


def plot_confusion(y, pred, name: str, title: str):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    cm = confusion_matrix(y, pred)
    ConfusionMatrixDisplay(cm, display_labels=["Kept", "Discontinued"]).plot(ax=ax, cmap="Blues", values_format=",d", colorbar=False)
    ax.set_title(title)
    return _save(fig, name)


def plot_calibration(y, probas: dict):
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, p in probas.items():
        if k == "baseline":
            continue
        frac, mean = calibration_curve(y, p, n_bins=15, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=4, color=COLORS[k], lw=2, label=LABELS[k])
    ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1, label="Perfectly calibrated")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed discontinuation rate",
           title="Calibration (reliability) curve - test edition 93")
    ax.legend(frameon=False)
    return _save(fig, "calibration_curve.png")


def plot_metric_by_weeksout(df_scores: pd.DataFrame):
    """AUC at each forecast horizon: how early can we tell?"""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k in [c for c in ("hgb", "logreg", "baseline") if c in df_scores]:
        s = df_scores.groupby("WeeksOut").apply(lambda d: roc_auc_score(d["y"], d[k]), include_groups=False)
        ax.plot(s.index, s.values, marker="o", ms=3, lw=2, color=COLORS[k], label=LABELS[k])
    ax.set(xlabel="WeeksOut (weeks before the range refresh)", ylabel="ROC-AUC",
           title="Prediction quality by horizon - test edition 93")
    ax.legend(frameon=False)
    return _save(fig, "auc_by_weeksout.png")


def plot_learning_curve(sizes, train_scores, val_scores, metric="PR-AUC"):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for s, lab, col in ((train_scores, "Training", "#2a6fdb"), (val_scores, "Cross-validation", "#e4572e")):
        m, sd = s.mean(1), s.std(1)
        ax.plot(sizes, m, marker="o", color=col, lw=2, label=lab)
        ax.fill_between(sizes, m - sd, m + sd, color=col, alpha=0.15)
    ax.set(xlabel="Training rows", ylabel=metric, title="Learning curve - Gradient Boosting")
    ax.legend(frameon=False)
    return _save(fig, "learning_curve.png")


def plot_importance(imp: pd.Series, title="Permutation importance (drop in PR-AUC) - chosen model"):
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1))
    ax.barh(imp.index, imp.values, color="#2a6fdb")
    ax.set(xlabel="Mean decrease in PR-AUC when the feature is shuffled", title=title)
    return _save(fig, "feature_importance.png")
