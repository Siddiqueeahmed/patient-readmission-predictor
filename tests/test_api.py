"""Tests for the FastAPI prediction service."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# We need trained artifacts to exist before importing the app.
# We generate them in a session-scoped fixture and patch the paths.
# ---------------------------------------------------------------------------

VALID_PATIENT = {
    "age": 72,
    "gender": "M",
    "admission_type": "EMERGENCY",
    "admission_location": "EMERGENCY ROOM",
    "insurance": "Medicare",
    "prior_admissions_count": 3,
    "length_of_stay_days": 5,
    "num_diagnoses": 8,
    "num_procedures": 2,
    "num_lab_events": 45,
    "abnormal_lab_ratio": 0.35,
    "num_medications": 12,
    "has_diabetes": 1,
    "has_heart_failure": 1,
    "has_copd": 0,
    "discharge_location": "HOME",
    "days_since_last_admission": 45.0,
}


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory):
    """Train a tiny model and save all artifacts to a temp directory."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier

    from src.data.synthetic import generate_synthetic_data
    from src.features.engineer import add_features, build_preprocessor, get_X_y

    d = tmp_path_factory.mktemp("artifacts")
    (d / "models").mkdir()
    (d / "data" / "processed").mkdir(parents=True)

    df = generate_synthetic_data(n_records=1_500, random_state=42)
    df_feat = add_features(df)
    X, y = get_X_y(df_feat)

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

    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=30, max_depth=3, scale_pos_weight=spw,
        random_state=42, eval_metric="logloss", use_label_encoder=False, verbosity=0
    )
    xgb.fit(X_train_t, y_train, verbose=False)

    from src.models.train import _IsotonicCalibrated
    cal_xgb = _IsotonicCalibrated(xgb)
    cal_xgb.fit(X_cal_t, y_cal)

    feature_names = list(preprocessor.get_feature_names_out())

    joblib.dump(preprocessor, d / "models" / "preprocessor.joblib")
    joblib.dump(cal_xgb, d / "models" / "best_model.joblib")
    joblib.dump(xgb, d / "models" / "xgb_base.joblib")
    joblib.dump(feature_names, d / "models" / "feature_names.joblib")
    np.save(d / "data" / "processed" / "X_test.npy", X_test_t)
    np.save(d / "data" / "processed" / "y_test.npy", y_test)

    metadata = {
        "best_model": "xgboost",
        "xgb_run_id": "test-run-abcdefgh",
        "lr_run_id": "test-run-12345678",
        "xgb_auc": 0.75,
        "lr_auc": 0.70,
        "n_features": len(feature_names),
        "train_size": len(y_train),
        "cal_size": len(y_cal),
        "test_size": len(y_test),
        "positive_rate_train": float(y_train.mean()),
        "scale_pos_weight": round(float(spw), 4),
    }
    with open(d / "models" / "metadata.json", "w") as f:
        json.dump(metadata, f)

    return d


@pytest.fixture(scope="session")
def client(artifacts_dir):
    """Return a TestClient with paths patched to the temp artifacts directory.

    Uses TestClient as a context manager so the FastAPI lifespan (startup/shutdown)
    actually runs and populates _state with loaded model artifacts.
    """
    import src.api.main as api_module

    d = artifacts_dir
    api_module._PATHS.update(
        {
            "preprocessor": str(d / "models" / "preprocessor.joblib"),
            "best_model": str(d / "models" / "best_model.joblib"),
            "xgb_base": str(d / "models" / "xgb_base.joblib"),
            "feature_names": str(d / "models" / "feature_names.joblib"),
            "metadata": str(d / "models" / "metadata.json"),
            "x_test": str(d / "data" / "processed" / "X_test.npy"),
        }
    )
    with TestClient(api_module.app) as c:
        yield c


def test_health_endpoint_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model_version" in body
    assert "best_model" in body
    assert "n_features" in body


def test_predict_returns_valid_schema(client):
    resp = client.post("/predict", json=VALID_PATIENT)
    assert resp.status_code == 200
    body = resp.json()
    assert "risk_probability" in body
    assert "risk_band" in body
    assert "top_shap_features" in body
    assert "model_version" in body


def test_predict_probability_in_range(client):
    resp = client.post("/predict", json=VALID_PATIENT)
    prob = resp.json()["risk_probability"]
    assert 0.0 <= prob <= 1.0


def test_predict_risk_band_valid(client):
    resp = client.post("/predict", json=VALID_PATIENT)
    band = resp.json()["risk_band"]
    assert band in {"low", "medium", "high"}


def test_predict_top_shap_features_count(client):
    resp = client.post("/predict", json=VALID_PATIENT)
    features = resp.json()["top_shap_features"]
    assert len(features) == 3


def test_predict_shap_feature_schema(client):
    resp = client.post("/predict", json=VALID_PATIENT)
    for f in resp.json()["top_shap_features"]:
        assert "feature" in f
        assert "shap_value" in f
        assert "direction" in f
        assert f["direction"] in {"increases_risk", "decreases_risk"}


def test_predict_high_risk_patient_gives_higher_prob_than_low_risk(client):
    """A high-risk patient should score higher than a low-risk one."""
    high_risk = {**VALID_PATIENT, "prior_admissions_count": 10, "has_copd": 1,
                 "has_heart_failure": 1, "abnormal_lab_ratio": 0.8, "age": 85}
    low_risk = {**VALID_PATIENT, "prior_admissions_count": 0, "has_copd": 0,
                "has_heart_failure": 0, "abnormal_lab_ratio": 0.05, "age": 30,
                "insurance": "Private", "discharge_location": "HOME"}

    resp_high = client.post("/predict", json=high_risk)
    resp_low = client.post("/predict", json=low_risk)

    prob_high = resp_high.json()["risk_probability"]
    prob_low = resp_low.json()["risk_probability"]

    assert prob_high > prob_low, (
        f"High-risk patient ({prob_high:.3f}) should score higher than low-risk ({prob_low:.3f})"
    )


def test_predict_missing_optional_field_uses_none(client):
    """days_since_last_admission is optional; omitting it should succeed."""
    patient = {k: v for k, v in VALID_PATIENT.items() if k != "days_since_last_admission"}
    resp = client.post("/predict", json=patient)
    assert resp.status_code == 200


def test_predict_rejects_invalid_age(client):
    bad = {**VALID_PATIENT, "age": 200}
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422
