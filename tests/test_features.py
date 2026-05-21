"""Tests for feature engineering: correctness and no-leakage assertions."""

from __future__ import annotations

import numpy as np
import pytest
import polars as pl

from src.data.synthetic import generate_synthetic_data
from src.features.engineer import (
    TARGET_COL,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    DROP_COLS,
    add_features,
    build_preprocessor,
    get_X_y,
)


@pytest.fixture(scope="module")
def raw_df():
    return generate_synthetic_data(n_records=500, random_state=42)


@pytest.fixture(scope="module")
def feat_df(raw_df):
    return add_features(raw_df)


def test_add_features_adds_engineered_columns(feat_df):
    expected_new = {
        "age_x_prior_admissions",
        "comorbidity_count",
        "lab_burden",
        "days_since_last_admission_imputed",
    }
    assert expected_new.issubset(set(feat_df.columns))


def test_age_x_prior_admissions_is_product(raw_df, feat_df):
    expected = raw_df["age"] * raw_df["prior_admissions_count"]
    assert feat_df["age_x_prior_admissions"].equals(expected)


def test_comorbidity_count_is_sum(raw_df, feat_df):
    expected = raw_df["has_diabetes"] + raw_df["has_heart_failure"] + raw_df["has_copd"]
    assert feat_df["comorbidity_count"].equals(expected)


def test_comorbidity_count_range(feat_df):
    assert feat_df["comorbidity_count"].min() >= 0
    assert feat_df["comorbidity_count"].max() <= 3


def test_days_since_last_imputed_has_no_nulls_or_nans(feat_df):
    col = feat_df["days_since_last_admission_imputed"]
    assert col.null_count() == 0
    assert col.is_nan().sum() == 0


def test_imputed_days_uses_999_for_no_prior(feat_df):
    no_prior_mask = feat_df["prior_admissions_count"] == 0
    imputed_where_no_prior = feat_df.filter(no_prior_mask)["days_since_last_admission_imputed"]
    assert (imputed_where_no_prior == 999.0).all()


def test_lab_burden_is_product(raw_df, feat_df):
    expected = raw_df["num_lab_events"] * raw_df["abnormal_lab_ratio"]
    actual = feat_df["lab_burden"]
    diff = (actual - expected).abs().max()
    assert diff < 1e-6


# ── No-leakage assertions ─────────────────────────────────────────────────────

def test_target_not_in_feature_columns():
    """The readmitted_30d label must never appear as a model input."""
    all_features = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES)
    assert TARGET_COL not in all_features, "TARGET LEAKAGE: readmitted_30d is in feature columns"


def test_future_info_not_in_features():
    """No column that would only exist POST-readmission is in the feature set."""
    forbidden = {"readmission_date", "days_to_readmission", "readmitted_30d"}
    all_features = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES)
    leaked = forbidden & all_features
    assert not leaked, f"Post-discharge information in features: {leaked}"


def test_preprocessor_fitted_on_train_only(feat_df):
    """
    Simulates the correct pipeline: fit on 60% train, transform test separately.
    Test set statistics must NOT influence the fitted scaler.
    """
    X, y = get_X_y(feat_df)

    from sklearn.model_selection import train_test_split

    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)  # fit ONLY on train

    # Transform test — should not raise and should have same column count
    X_test_t = preprocessor.transform(X_test)
    X_train_t = preprocessor.transform(X_train)

    assert X_train_t.shape[1] == X_test_t.shape[1]

    # The scaler mean for numeric columns must equal TRAIN mean, not full-data mean
    num_transformer = preprocessor.named_transformers_["num"]
    train_age_mean = float(X_train["age"].mean())
    scaler_age_mean = float(num_transformer.mean_[0])  # age is first numeric col
    assert abs(train_age_mean - scaler_age_mean) < 0.5, (
        "Scaler mean deviates from train-only mean — possible fit-on-full-data leakage"
    )


def test_get_X_y_returns_correct_shapes(feat_df):
    X, y = get_X_y(feat_df)
    n = len(feat_df)
    assert X.shape[0] == n
    assert y.shape[0] == n
    assert len(X.columns) == len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES)


def test_feature_matrix_has_no_inf_after_preprocessing(feat_df):
    X, y = get_X_y(feat_df)
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(X)
    assert np.isfinite(X_t).all(), "Feature matrix contains NaN or Inf after preprocessing"
