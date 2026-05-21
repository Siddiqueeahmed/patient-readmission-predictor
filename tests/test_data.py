"""Tests for synthetic data generation and the abstract loader."""

from __future__ import annotations

import pytest
import polars as pl

from src.data.synthetic import generate_synthetic_data

REQUIRED_COLUMNS = [
    "subject_id", "hadm_id", "age", "gender", "admission_type", "admission_location",
    "insurance", "prior_admissions_count", "length_of_stay_days", "num_diagnoses",
    "num_procedures", "num_lab_events", "abnormal_lab_ratio", "num_medications",
    "has_diabetes", "has_heart_failure", "has_copd", "discharge_location",
    "days_since_last_admission", "readmitted_30d",
]


def test_synthetic_returns_correct_shape():
    df = generate_synthetic_data(n_records=1_000, random_state=0)
    assert len(df) == 1_000


def test_synthetic_has_all_required_columns():
    df = generate_synthetic_data(n_records=500, random_state=1)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    assert not missing, f"Missing columns: {missing}"


def test_target_rate_approximately_12_percent():
    """Target positive rate should be 8–18% (centred on 12%)."""
    df = generate_synthetic_data(n_records=10_000, random_state=42)
    rate = df["readmitted_30d"].mean()
    assert 0.08 <= rate <= 0.18, f"Positive rate {rate:.3f} outside expected range [0.08, 0.18]"


def test_no_nulls_in_non_nullable_columns():
    """Only days_since_last_admission may contain nulls (patients with no prior admission)."""
    df = generate_synthetic_data(n_records=1_000, random_state=2)
    nullable = {"days_since_last_admission"}
    for col in df.columns:
        if col not in nullable:
            null_count = df[col].null_count()
            assert null_count == 0, f"Column '{col}' has {null_count} unexpected nulls"


def test_days_since_last_null_iff_no_prior():
    """days_since_last_admission must be NaN/null exactly when prior_admissions_count == 0.
    Polars stores numpy NaN as float NaN (not Polars null), so check both."""
    df = generate_synthetic_data(n_records=2_000, random_state=3)
    col = df["days_since_last_admission"]
    has_missing = col.is_nan() | col.is_null()
    no_prior = df["prior_admissions_count"] == 0
    assert (has_missing == no_prior).all(), (
        "days_since_last_admission NaN/null doesn't align with prior_admissions_count == 0"
    )


def test_binary_columns_are_0_or_1():
    df = generate_synthetic_data(n_records=500, random_state=4)
    for col in ["has_diabetes", "has_heart_failure", "has_copd", "readmitted_30d"]:
        unique_vals = set(df[col].unique().to_list())
        assert unique_vals <= {0, 1}, f"Column '{col}' has values outside {{0, 1}}: {unique_vals}"



def test_abnormal_lab_ratio_between_0_and_1():
    df = generate_synthetic_data(n_records=500, random_state=5)
    assert df["abnormal_lab_ratio"].min() >= 0.0
    assert df["abnormal_lab_ratio"].max() <= 1.0


def test_reproducibility_with_same_seed():
    df1 = generate_synthetic_data(n_records=100, random_state=99)
    df2 = generate_synthetic_data(n_records=100, random_state=99)
    assert df1.equals(df2)


def test_different_seeds_give_different_data():
    df1 = generate_synthetic_data(n_records=100, random_state=10)
    df2 = generate_synthetic_data(n_records=100, random_state=20)
    assert not df1["readmitted_30d"].equals(df2["readmitted_30d"])


def test_loader_delegates_to_synthetic(monkeypatch):
    """Loader should use the synthetic generator when config says 'synthetic'."""
    import src.config as cfg
    monkeypatch.setattr(cfg, "_cached", {
        "data": {"source": "synthetic", "synthetic": {"n_records": 200, "random_state": 7}},
    })
    from src.data.loader import load_raw
    df = load_raw()
    assert len(df) == 200
    assert "readmitted_30d" in df.columns
