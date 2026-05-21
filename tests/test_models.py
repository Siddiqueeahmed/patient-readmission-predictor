"""Tests for model training: correctness, AUC floor, and artifact persistence."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.data.synthetic import generate_synthetic_data
from src.features.engineer import add_features, build_preprocessor, get_X_y


@pytest.fixture(scope="module")
def small_dataset():
    """2 000-record dataset — fast enough for unit tests."""
    df = generate_synthetic_data(n_records=2_000, random_state=42)
    return add_features(df)


@pytest.fixture(scope="module")
def train_artifacts(small_dataset, tmp_path_factory):
    """Run a mini-training cycle and return (model, preprocessor, metrics)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier
    from src.models.train import _IsotonicCalibrated

    X, y = get_X_y(small_dataset)

    X_traindev, X_test, y_traindev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_traindev, y_traindev, test_size=0.25, random_state=42, stratify=y_traindev
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_cal_t = preprocessor.transform(X_cal)
    X_test_t = preprocessor.transform(X_test)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    spw = neg / max(pos, 1)

    xgb = XGBClassifier(
        n_estimators=50, max_depth=4, learning_rate=0.1,
        scale_pos_weight=spw, random_state=42,
        eval_metric="logloss", use_label_encoder=False, verbosity=0
    )
    xgb.fit(X_train_t, y_train, verbose=False)

    cal_xgb = _IsotonicCalibrated(xgb)
    cal_xgb.fit(X_cal_t, y_cal)

    probs = cal_xgb.predict_proba(X_test_t)[:, 1]
    auc = float(roc_auc_score(y_test, probs))

    return {
        "model": cal_xgb,
        "preprocessor": preprocessor,
        "xgb_base": xgb,
        "auc": auc,
        "X_test_t": X_test_t,
        "y_test": y_test,
    }


def test_model_achieves_minimum_auc(train_artifacts):
    """XGBoost should beat 0.60 AUC even on the small 2k-record test fixture.
    The full 20k pipeline consistently achieves >0.74."""
    auc = train_artifacts["auc"]
    assert auc >= 0.60, f"ROC-AUC {auc:.4f} is below the 0.60 minimum threshold"


def test_model_probabilities_are_calibrated(train_artifacts):
    """Probabilities must lie in [0, 1] and not be trivially degenerate."""
    probs = train_artifacts["model"].predict_proba(train_artifacts["X_test_t"])[:, 1]
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0
    assert probs.std() > 0.01, "Predicted probabilities have near-zero variance — model is degenerate"


def test_scale_pos_weight_is_positive(small_dataset):
    """scale_pos_weight should be > 1 for a minority positive class."""
    X, y = get_X_y(small_dataset)
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    spw = neg / max(pos, 1)
    assert spw > 1.0, f"Expected scale_pos_weight > 1, got {spw}"


def test_preprocessor_serialises_and_loads(train_artifacts, tmp_path):
    """Ensure preprocessor can be round-tripped through joblib."""
    p = tmp_path / "preprocessor.joblib"
    joblib.dump(train_artifacts["preprocessor"], p)
    loaded = joblib.load(p)
    # Verify the loaded object has the correct attributes
    assert hasattr(loaded, "transform")
    assert hasattr(loaded, "fit_transform")
    # Feature name count should match
    assert len(loaded.get_feature_names_out()) == train_artifacts["X_test_t"].shape[1]


def test_model_serialises_and_loads(train_artifacts, tmp_path):
    p = tmp_path / "model.joblib"
    joblib.dump(train_artifacts["model"], p)
    loaded = joblib.load(p)
    probs_orig = train_artifacts["model"].predict_proba(train_artifacts["X_test_t"])[:, 1]
    probs_loaded = loaded.predict_proba(train_artifacts["X_test_t"])[:, 1]
    np.testing.assert_allclose(probs_orig, probs_loaded, rtol=1e-5)


def test_feature_names_match_preprocessor(train_artifacts):
    names = list(train_artifacts["preprocessor"].get_feature_names_out())
    X_t = train_artifacts["X_test_t"]
    assert len(names) == X_t.shape[1], (
        f"Feature name count {len(names)} != transformed column count {X_t.shape[1]}"
    )
