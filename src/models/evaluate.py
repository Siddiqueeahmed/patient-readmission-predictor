"""
Evaluation stage — comprehensive metrics + plots on the held-out test set.

Outputs to reports/:
  metrics.json            — all scalar metrics
  roc_curve.png           — ROC curve
  pr_curve.png            — Precision-Recall curve
  calibration_curve.png   — calibration plot
  confusion_matrix.png    — CM at 0.5 and optimal threshold
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    paths = config["paths"]
    reports_dir = Path(paths["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    # --- Load artifacts ---
    model = joblib.load(paths["best_model"])
    X_test = np.load(paths["x_test"])
    y_test = np.load(paths["y_test"])

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred_05 = (y_prob >= 0.5).astype(int)

    # --- Core metrics ---
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    brier = float(brier_score_loss(y_test, y_prob))

    # --- Recall-optimised threshold (maximise F1) ---
    precision_arr, recall_arr, thresholds = precision_recall_curve(y_test, y_prob)
    # thresholds has one fewer element
    f1_arr = np.where(
        (precision_arr[:-1] + recall_arr[:-1]) > 0,
        2 * precision_arr[:-1] * recall_arr[:-1] / (precision_arr[:-1] + recall_arr[:-1]),
        0.0,
    )
    opt_idx = int(np.argmax(f1_arr))
    opt_threshold = float(thresholds[opt_idx])
    y_pred_opt = (y_prob >= opt_threshold).astype(int)

    cm_05 = confusion_matrix(y_test, y_pred_05)
    cm_opt = confusion_matrix(y_test, y_pred_opt)

    metrics: dict[str, Any] = {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "brier_score": round(brier, 6),
        "optimal_threshold": round(opt_threshold, 6),
        "recall_at_optimal": round(float(recall_arr[opt_idx]), 6),
        "precision_at_optimal": round(float(precision_arr[opt_idx]), 6),
        "f1_at_optimal": round(float(f1_arr[opt_idx]), 6),
        "f1_at_0.5": round(float(f1_score(y_test, y_pred_05, zero_division=0)), 6),
        "confusion_matrix_0.5": cm_05.tolist(),
        "confusion_matrix_optimal": cm_opt.tolist(),
        "n_test": int(len(y_test)),
        "positive_rate_test": round(float(y_test.mean()), 4),
    }

    with open(paths["metrics"], "w") as f:
        json.dump(metrics, f, indent=2)

    # ----------------------------------------------------------------
    # Plots
    # ----------------------------------------------------------------
    _plot_roc(y_test, y_prob, roc_auc, reports_dir)
    _plot_pr(precision_arr, recall_arr, pr_auc, reports_dir)
    _plot_calibration(y_test, y_prob, reports_dir)
    _plot_confusion_matrices(cm_05, cm_opt, opt_threshold, reports_dir)

    return metrics


def _plot_roc(y_test, y_prob, auc_val: float, out_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — 30-day Readmission")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=120)
    plt.close(fig)


def _plot_pr(precision_arr, recall_arr, auc_val: float, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall_arr, precision_arr, lw=2, label=f"PR-AUC = {auc_val:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curve.png", dpi=120)
    plt.close(fig)


def _plot_calibration(y_test, y_prob, out_dir: Path) -> None:
    # quantile strategy: equal-population bins, giving honest calibration
    # estimates across the probability range. uniform binning leaves the
    # high-probability bins sparse at a 12% positive rate.
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, "s-", label="Model")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_curve.png", dpi=120)
    plt.close(fig)


def _plot_confusion_matrices(cm_05, cm_opt, opt_t: float, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ConfusionMatrixDisplay(cm_05, display_labels=["Not Readmitted", "Readmitted"]).plot(
        ax=axes[0], colorbar=False
    )
    axes[0].set_title("Threshold = 0.50")
    ConfusionMatrixDisplay(cm_opt, display_labels=["Not Readmitted", "Readmitted"]).plot(
        ax=axes[1], colorbar=False
    )
    axes[1].set_title(f"Optimal Threshold = {opt_t:.3f}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)
