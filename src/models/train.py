"""
Model training stage.

Strategy:
  1. Stratified split: 60% train | 20% calibration | 20% test
  2. Fit ColumnTransformer preprocessor on TRAIN only (no leakage into cal/test)
  3. Handle class imbalance via scale_pos_weight (XGBoost native, not SMOTE)
  4. XGBoost: isotonic calibration via _IsotonicCalibrated on held-out cal set
     with early stopping (30 rounds, monitored on cal logloss).
     LR: CalibratedClassifierCV(cv=5) on train set.
  5. Model selection by PR-AUC (more informative than ROC-AUC at 12% positive rate)
  6. Log everything to MLflow; persist best model + preprocessor + metadata
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.features.engineer import add_features, build_preprocessor, get_X_y


class _IsotonicCalibrated(BaseEstimator, ClassifierMixin):
    """Wraps a pre-fitted classifier with an isotonic probability calibration layer.

    Drop-in replacement for CalibratedClassifierCV(cv='prefit') which was removed
    in scikit-learn 1.4. Fit this on a held-out calibration set AFTER the base
    estimator has been trained, so no training data leaks into the calibrator.

    Inherits BaseEstimator (get_params/set_params) and ClassifierMixin (score)
    so it works inside sklearn Pipelines and passes check_is_fitted().
    """

    def __init__(self, base_estimator) -> None:
        self.base_estimator = base_estimator

    def fit(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "_IsotonicCalibrated":
        self._iso = IsotonicRegression(out_of_bounds="clip")
        self.classes_ = np.array([0, 1])
        raw = self.base_estimator.predict_proba(X_cal)[:, 1]
        self._iso.fit(raw, y_cal)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.base_estimator.predict_proba(X)[:, 1]
        cal = self._iso.predict(raw)
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    paths = config["paths"]
    mcfg = config["model"]
    xgb_cfg = mcfg["xgboost"]
    lr_cfg = mcfg["logistic_regression"]
    rs = mcfg["random_state"]

    # --- Load feature-engineered data ---
    df = pl.read_parquet(paths["features"])
    X, y = get_X_y(df)

    # --- Stratified splits ---
    X_traindev, X_test, y_traindev, y_test = train_test_split(
        X, y, test_size=mcfg["test_size"], random_state=rs, stratify=y
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_traindev,
        y_traindev,
        test_size=mcfg["cal_size"],
        random_state=rs,
        stratify=y_traindev,
    )

    # --- Fit preprocessor on TRAIN only ---
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_cal_t = preprocessor.transform(X_cal)
    X_test_t = preprocessor.transform(X_test)

    feature_names: list[str] = list(preprocessor.get_feature_names_out())

    # --- Class imbalance weight ---
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    # --- MLflow experiment setup ---
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    # ================================================================
    # Logistic Regression baseline
    # ================================================================
    with mlflow.start_run(run_name="logistic_regression"):
        lr_base = LogisticRegression(
            max_iter=lr_cfg["max_iter"],
            C=lr_cfg["C"],
            solver=lr_cfg["solver"],
            class_weight="balanced",
            random_state=rs,
        )
        cal_lr = CalibratedClassifierCV(lr_base, cv=5, method="isotonic")
        cal_lr.fit(X_train_t, y_train)

        lr_probs = cal_lr.predict_proba(X_test_t)[:, 1]
        lr_roc_auc = float(roc_auc_score(y_test, lr_probs))
        lr_pr_auc = float(average_precision_score(y_test, lr_probs))

        mlflow.log_params({"C": lr_cfg["C"], "max_iter": lr_cfg["max_iter"]})
        mlflow.log_metric("test_roc_auc", lr_roc_auc)
        mlflow.log_metric("test_pr_auc", lr_pr_auc)
        lr_run_id = mlflow.active_run().info.run_id  # type: ignore[union-attr]

    # ================================================================
    # XGBoost (with early stopping on calibration set)
    # ================================================================
    with mlflow.start_run(run_name="xgboost"):
        xgb_base = XGBClassifier(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample=xgb_cfg["subsample"],
            colsample_bytree=xgb_cfg["colsample_bytree"],
            min_child_weight=xgb_cfg["min_child_weight"],
            gamma=xgb_cfg["gamma"],
            scale_pos_weight=scale_pos_weight,
            random_state=rs,
            eval_metric="logloss",
            early_stopping_rounds=30,  # XGBoost 2+ requires this in the constructor
            use_label_encoder=False,
            verbosity=0,
        )
        xgb_base.fit(
            X_train_t,
            y_train,
            eval_set=[(X_cal_t, y_cal)],
            verbose=False,
        )

        # Calibrate using held-out calibration set (isotonic regression on top)
        cal_xgb = _IsotonicCalibrated(xgb_base)
        cal_xgb.fit(X_cal_t, y_cal)

        xgb_probs = cal_xgb.predict_proba(X_test_t)[:, 1]
        xgb_roc_auc = float(roc_auc_score(y_test, xgb_probs))
        xgb_pr_auc = float(average_precision_score(y_test, xgb_probs))

        mlflow.log_params(
            {
                "n_estimators": xgb_cfg["n_estimators"],
                "max_depth": xgb_cfg["max_depth"],
                "learning_rate": xgb_cfg["learning_rate"],
                "scale_pos_weight": round(scale_pos_weight, 3),
            }
        )
        mlflow.log_metric("test_roc_auc", xgb_roc_auc)
        mlflow.log_metric("test_pr_auc", xgb_pr_auc)
        xgb_run_id = mlflow.active_run().info.run_id  # type: ignore[union-attr]

    # --- Persist artifacts ---
    Path(paths["preprocessor"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, paths["preprocessor"])
    joblib.dump(feature_names, paths["feature_names"])

    # Select by PR-AUC — more informative than ROC-AUC at 12% positive rate
    best_model = cal_xgb if xgb_pr_auc >= lr_pr_auc else cal_lr
    best_name = "xgboost" if xgb_pr_auc >= lr_pr_auc else "logistic_regression"
    joblib.dump(best_model, paths["best_model"])

    # Persist raw (uncalibrated) XGBoost for SHAP TreeExplainer
    joblib.dump(xgb_base, paths["xgb_base"])

    # Save test arrays for evaluate stage
    Path(paths["x_test"]).parent.mkdir(parents=True, exist_ok=True)
    np.save(paths["x_test"], X_test_t)
    np.save(paths["y_test"], y_test)

    # Model metadata (version, training stats)
    metadata = {
        "best_model": best_name,
        "selection_criterion": "pr_auc",
        "xgb_run_id": xgb_run_id,
        "lr_run_id": lr_run_id,
        "xgb_roc_auc": round(xgb_roc_auc, 6),
        "xgb_pr_auc": round(xgb_pr_auc, 6),
        "lr_roc_auc": round(lr_roc_auc, 6),
        "lr_pr_auc": round(lr_pr_auc, 6),
        "n_features": len(feature_names),
        "train_size": int(len(y_train)),
        "cal_size": int(len(y_cal)),
        "test_size": int(len(y_test)),
        "positive_rate_train": round(float(y_train.mean()), 4),
        "scale_pos_weight": round(scale_pos_weight, 4),
    }
    Path(paths["model_metadata"]).parent.mkdir(parents=True, exist_ok=True)
    with open(paths["model_metadata"], "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "xgb_roc_auc": xgb_roc_auc,
        "xgb_pr_auc": xgb_pr_auc,
        "lr_roc_auc": lr_roc_auc,
        "lr_pr_auc": lr_pr_auc,
        "best_model": best_name,
    }
