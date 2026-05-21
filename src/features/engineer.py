"""
Feature engineering for the readmission prediction pipeline.

Leakage audit — every feature here is available at the time of hospital DISCHARGE,
before any readmission event occurs:

  age                         — demographic, always available
  gender                      — demographic, always available
  admission_type              — recorded at admission
  admission_location          — recorded at admission
  insurance                   — administrative, known at admission
  discharge_location          — recorded at discharge (prediction point)
  prior_admissions_count      — historical count up to this admission
  days_since_last_admission   — derived from prior discharge date (historical)
  length_of_stay_days         — elapsed days known at discharge
  num_diagnoses               — coded at discharge
  num_procedures              — coded at discharge
  num_lab_events              — accumulated during stay
  abnormal_lab_ratio          — accumulated during stay
  num_medications             — prescribed during stay
  has_diabetes/hf/copd        — coded at discharge

Engineered features:
  age_x_prior_admissions      — interaction: older + frequent flyers = highest risk
  comorbidity_count           — sum of binary comorbidity flags (0–3)
  lab_burden                  — num_lab_events × abnormal_lab_ratio (volume × severity)
  days_since_last_admission_imputed  — NaN → 999 (no prior admission marker)
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns fed to the sklearn preprocessor
CATEGORICAL_FEATURES = [
    "gender",
    "admission_type",
    "admission_location",
    "insurance",
    "discharge_location",
]

NUMERIC_FEATURES = [
    "age",
    "prior_admissions_count",
    "length_of_stay_days",
    "num_diagnoses",
    "num_procedures",
    "num_lab_events",
    "abnormal_lab_ratio",
    "num_medications",
    "has_diabetes",
    "has_heart_failure",
    "has_copd",
    # engineered
    "age_x_prior_admissions",
    "comorbidity_count",
    "lab_burden",
    "days_since_last_admission_imputed",
]

# Columns to drop before feature matrix construction
DROP_COLS = [
    "subject_id",
    "hadm_id",
    "readmitted_30d",
    "days_since_last_admission",  # replaced by imputed version
]

TARGET_COL = "readmitted_30d"


def add_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add engineered columns to the raw DataFrame (returns new DataFrame)."""
    return df.with_columns(
        [
            # Older patients with frequent prior admissions are at highest risk
            (pl.col("age") * pl.col("prior_admissions_count")).alias("age_x_prior_admissions"),
            # Cumulative comorbidity burden
            (pl.col("has_diabetes") + pl.col("has_heart_failure") + pl.col("has_copd")).alias(
                "comorbidity_count"
            ),
            # Total abnormal lab load during stay
            (pl.col("num_lab_events") * pl.col("abnormal_lab_ratio")).alias("lab_burden"),
            # 999 signals "first-ever admission" to the model
            # cast to Float64 first so fill_nan works on any input dtype (including Null type)
            pl.col("days_since_last_admission")
            .cast(pl.Float64, strict=False)
            .fill_nan(999.0)
            .fill_null(999.0)
            .alias("days_since_last_admission_imputed"),
        ]
    )


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted sklearn ColumnTransformer.

    Fit this on TRAIN data only; transform train/val/test separately.
    """
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_X_y(df: pl.DataFrame):
    """Split a feature-engineered DataFrame into (X_pandas, y_numpy)."""
    y = df[TARGET_COL].to_numpy()
    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    X = df.select(feature_cols).to_pandas()
    return X, y
