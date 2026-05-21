"""
SHAP explainability stage.

Generates:
  reports/shap_global_importance.png   — mean |SHAP| bar chart (global)
  reports/shap_sample_waterfall_*.png  — waterfall plots for N sample patients
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap


def run_explain(config: dict[str, Any], n_samples: int = 5) -> None:
    paths = config["paths"]
    reports_dir = Path(paths["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load the raw XGBoost (pre-calibration) for TreeExplainer
    xgb_base = joblib.load(paths["xgb_base"])
    feature_names: list[str] = joblib.load(paths["feature_names"])
    X_test = np.load(paths["x_test"])

    # Use a background sample for faster SHAP computation
    n_bg = min(200, X_test.shape[0])
    rng = np.random.default_rng(42)
    bg_idx = rng.integers(0, X_test.shape[0], size=n_bg)
    background = X_test[bg_idx]

    explainer = shap.TreeExplainer(xgb_base, data=background)

    # Compute on a subset for speed (full test set can be slow with many features)
    n_explain = min(500, X_test.shape[0])
    sample_idx = rng.integers(0, X_test.shape[0], size=n_explain)
    X_sample = X_test[sample_idx]

    shap_values = explainer.shap_values(X_sample)
    # For binary XGBoost, shap_values is shape (n, p) for the positive class
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # --- Global feature importance ---
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_n = min(20, len(feature_names))
    top_idx = np.argsort(mean_abs_shap)[-top_n:][::-1]

    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = np.arange(top_n)
    ax.barh(y_pos, mean_abs_shap[top_idx][::-1], color="#4C72B0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_clean_name(feature_names[i]) for i in top_idx[::-1]], fontsize=9)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Global Feature Importance (SHAP)")
    fig.tight_layout()
    fig.savefig(reports_dir / "shap_global_importance.png", dpi=120)
    plt.close(fig)

    # --- Local waterfall plots for sample patients ---
    n_local = min(n_samples, n_explain)
    # Pick patients spread across the risk spectrum
    predicted = xgb_base.predict_proba(X_sample)[:, 1]
    sorted_risk = np.argsort(predicted)
    local_indices = [
        sorted_risk[int(len(sorted_risk) * q)] for q in [0.05, 0.25, 0.5, 0.75, 0.95]
    ][:n_local]

    for rank, local_i in enumerate(local_indices):
        sv = shap_values[local_i]
        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(base_val[0])

        _waterfall(
            base_val,
            sv,
            feature_names,
            X_sample[local_i],
            predicted[local_i],
            reports_dir / f"shap_sample_waterfall_{rank}.png",
        )


def _waterfall(
    base_value: float,
    shap_vals: np.ndarray,
    feature_names: list[str],
    feature_values: np.ndarray,
    pred_prob: float,
    out_path: Path,
    top_n: int = 10,
) -> None:
    """Custom waterfall chart — top contributing features for a single patient."""
    top_idx = np.argsort(np.abs(shap_vals))[-top_n:][::-1]
    sv_top = shap_vals[top_idx]
    fv_top = feature_values[top_idx]
    fn_top = [_clean_name(feature_names[i]) for i in top_idx]

    colors = ["#d73027" if v > 0 else "#4575b4" for v in sv_top]

    fig, ax = plt.subplots(figsize=(9, 5))
    y_pos = np.arange(len(sv_top))[::-1]
    ax.barh(y_pos, sv_top, color=colors)
    labels = [f"{n} = {v:.2f}" for n, v in zip(fn_top, fv_top)]
    ax.set_yticks(np.arange(len(sv_top)))
    ax.set_yticklabels(labels[::-1], fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP value (impact on log-odds)")
    ax.set_title(f"Local Explanation  |  Risk prob = {pred_prob:.3f}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _clean_name(name: str) -> str:
    """Strip sklearn ColumnTransformer prefix (e.g. 'cat__gender_M' → 'gender_M')."""
    if "__" in name:
        return name.split("__", 1)[1]
    return name
