"""
FastAPI inference service for 30-day readmission risk prediction.

Endpoints:
  GET  /health   — model version, status (no auth required)
  POST /predict  — risk probability + risk band + top-3 SHAP features

Authentication:
  All /predict requests must include an API key header:
    X-API-Key: <key>

  Set the key via environment variable API_KEY (required at startup).
  If API_KEY is not set the service starts in open mode with a warning
  — acceptable for local development, not for any shared deployment.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import shap
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

import polars as pl

# ── API key auth ──────────────────────────────────────────────────────────────

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
_API_KEY: str | None = os.environ.get("API_KEY")

if _API_KEY is None:
    import warnings
    warnings.warn(
        "API_KEY environment variable is not set. "
        "The /predict endpoint is open to anyone. "
        "Set API_KEY=<secret> before deploying.",
        stacklevel=1,
    )


def _require_api_key(key: str | None = Security(_API_KEY_HEADER)) -> None:
    """Dependency that enforces API key auth when API_KEY env var is set."""
    if _API_KEY is None:
        return  # open mode — dev only
    if key is None or not secrets.compare_digest(key, _API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Include X-API-Key header.",
        )

# ── Pydantic schemas ──────────────────────────────────────────────────────────

class PatientFeatures(BaseModel):
    model_config = {"json_schema_extra": {"example": {
        "age": 72, "gender": "M", "admission_type": "EMERGENCY",
        "admission_location": "EMERGENCY ROOM", "insurance": "Medicare",
        "prior_admissions_count": 3, "length_of_stay_days": 5,
        "num_diagnoses": 8, "num_procedures": 2, "num_lab_events": 45,
        "abnormal_lab_ratio": 0.35, "num_medications": 12,
        "has_diabetes": 1, "has_heart_failure": 1, "has_copd": 0,
        "discharge_location": "HOME", "days_since_last_admission": 45.0,
    }}}

    age: int = Field(..., ge=0, le=120)
    gender: str
    admission_type: str
    admission_location: str
    insurance: str
    prior_admissions_count: int = Field(..., ge=0)
    length_of_stay_days: int = Field(..., ge=0)
    num_diagnoses: int = Field(..., ge=0)
    num_procedures: int = Field(..., ge=0)
    num_lab_events: int = Field(..., ge=0)
    abnormal_lab_ratio: float = Field(..., ge=0.0, le=1.0)
    num_medications: int = Field(..., ge=0)
    has_diabetes: int = Field(..., ge=0, le=1)
    has_heart_failure: int = Field(..., ge=0, le=1)
    has_copd: int = Field(..., ge=0, le=1)
    discharge_location: str
    days_since_last_admission: Optional[float] = None


class ShapFeature(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str  # "increases_risk" | "decreases_risk"


class PredictionResponse(BaseModel):
    risk_probability: float
    risk_band: str  # "low" | "medium" | "high"
    top_shap_features: list[ShapFeature]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    best_model: str
    n_features: int


# ── Model state (loaded once at startup) ─────────────────────────────────────

class _ModelState:
    preprocessor: Any = None
    model: Any = None
    xgb_base: Any = None
    feature_names: list[str] = []
    explainer: Any = None
    metadata: dict[str, Any] = {}
    # Thread pool for CPU-bound SHAP work so it doesn't block the event loop
    _executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=4)


_state = _ModelState()

_PATHS = {
    "preprocessor": "models/preprocessor.joblib",
    "best_model": "models/best_model.joblib",
    "xgb_base": "models/xgb_base.joblib",
    "feature_names": "models/feature_names.joblib",
    "metadata": "models/metadata.json",
    "x_test": "data/processed/X_test.npy",  # used by tests; not loaded at startup
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──
    required_at_startup = {k: v for k, v in _PATHS.items() if k != "x_test"}
    for key, path in required_at_startup.items():
        if not Path(path).exists():
            raise RuntimeError(
                f"Required artifact not found: {path}\n"
                "Run `python -m src.cli all` before starting the API."
            )

    _state.preprocessor = joblib.load(_PATHS["preprocessor"])
    _state.model = joblib.load(_PATHS["best_model"])
    _state.xgb_base = joblib.load(_PATHS["xgb_base"])
    _state.feature_names = joblib.load(_PATHS["feature_names"])

    with open(_PATHS["metadata"]) as f:
        _state.metadata = json.load(f)

    # Path-dependent TreeExplainer (no background data) respects feature
    # correlations in the tree structure. Interventional mode (data=bg)
    # assumes feature independence which is violated by engineered features
    # like age_x_prior_admissions and comorbidity_count.
    _state.explainer = shap.TreeExplainer(_state.xgb_base)

    yield
    # ── Shutdown — nothing to clean up ──


app = FastAPI(
    title="Readmission Risk Predictor",
    description="30-day hospital readmission risk prediction API",
    version="0.1.0",
    lifespan=lifespan,
)


# ── Helper ────────────────────────────────────────────────────────────────────

def _risk_band(prob: float) -> str:
    if prob < 0.10:
        return "low"
    if prob < 0.25:
        return "medium"
    return "high"


def _preprocess_patient(patient: PatientFeatures) -> np.ndarray:
    """Convert PatientFeatures → feature-engineered → preprocessed numpy row."""
    from src.features.engineer import add_features, CATEGORICAL_FEATURES, NUMERIC_FEATURES

    row = {
        "subject_id": 0,
        "hadm_id": 0,
        "age": patient.age,
        "gender": patient.gender,
        "admission_type": patient.admission_type,
        "admission_location": patient.admission_location,
        "insurance": patient.insurance,
        "prior_admissions_count": patient.prior_admissions_count,
        "length_of_stay_days": patient.length_of_stay_days,
        "num_diagnoses": patient.num_diagnoses,
        "num_procedures": patient.num_procedures,
        "num_lab_events": patient.num_lab_events,
        "abnormal_lab_ratio": float(patient.abnormal_lab_ratio),
        "num_medications": patient.num_medications,
        "has_diabetes": patient.has_diabetes,
        "has_heart_failure": patient.has_heart_failure,
        "has_copd": patient.has_copd,
        "discharge_location": patient.discharge_location,
        # Use float NaN (not Python None) so Polars creates a Float64 column;
        # fill_nan(999.0) in add_features then handles it correctly.
        "days_since_last_admission": (
            float("nan")
            if patient.days_since_last_admission is None
            else float(patient.days_since_last_admission)
        ),
        "readmitted_30d": 0,  # placeholder; not used in transform
    }

    df = pl.DataFrame({k: [v] for k, v in row.items()})
    df_feat = add_features(df)
    X_pd = df_feat.select(CATEGORICAL_FEATURES + NUMERIC_FEATURES).to_pandas()
    return _state.preprocessor.transform(X_pd)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    meta = _state.metadata
    return HealthResponse(
        status="ok",
        model_version=meta.get("xgb_run_id", "unknown")[:8],
        best_model=meta.get("best_model", "unknown"),
        n_features=meta.get("n_features", 0),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    patient: PatientFeatures,
    _: None = Depends(_require_api_key),
) -> PredictionResponse:
    try:
        X = _preprocess_patient(patient)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Preprocessing error: {exc}") from exc

    # Calibrated probability (fast — sklearn inference is not GIL-heavy)
    prob = float(_state.model.predict_proba(X)[0, 1])

    # SHAP attribution — CPU-bound; run in thread pool so the event loop
    # remains free to handle other requests while this computes.
    loop = asyncio.get_event_loop()
    sv_raw = await loop.run_in_executor(_state._executor, _state.explainer.shap_values, X)
    if isinstance(sv_raw, list):
        sv_raw = sv_raw[1]
    sv = np.array(sv_raw).flatten()

    # Top-3 features by absolute SHAP value
    top3_idx = np.argsort(np.abs(sv))[-3:][::-1]
    top_features = []
    for i in top3_idx:
        raw_name = _state.feature_names[i]
        clean = raw_name.split("__", 1)[1] if "__" in raw_name else raw_name
        top_features.append(
            ShapFeature(
                feature=clean,
                value=round(float(X[0, i]), 4),
                shap_value=round(float(sv[i]), 4),
                direction="increases_risk" if sv[i] > 0 else "decreases_risk",
            )
        )

    meta = _state.metadata
    return PredictionResponse(
        risk_probability=round(prob, 4),
        risk_band=_risk_band(prob),
        top_shap_features=top_features,
        model_version=meta.get("xgb_run_id", "unknown")[:8],
    )
