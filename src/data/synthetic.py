"""
Generate a realistic synthetic dataset of ~20,000 patient admission records.

Target: readmitted_30d (binary, ~12% positive rate).
Risk is driven by: prior admissions, COPD, heart failure, abnormal labs,
short LOS after high-acuity admission, Medicaid/Self-Pay insurance, emergency admissions.
Gaussian noise is injected so the signal is real but not trivially separable.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def generate_synthetic_data(n_records: int = 20_000, random_state: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(random_state)

    # --- IDs ---
    subject_ids = np.arange(1, n_records + 1, dtype=np.int64)
    hadm_ids = np.arange(100_001, 100_001 + n_records, dtype=np.int64)

    # --- Demographics ---
    age = rng.integers(18, 91, size=n_records).astype(np.int32)
    gender = rng.choice(["M", "F"], size=n_records, p=[0.48, 0.52])
    age_factor = (age.astype(float) - 18.0) / 72.0  # 0→1 as age goes 18→90

    # --- Administrative ---
    admission_type = rng.choice(
        ["EMERGENCY", "ELECTIVE", "URGENT", "OBSERVATION"],
        size=n_records,
        p=[0.55, 0.25, 0.15, 0.05],
    )
    admission_location = rng.choice(
        ["EMERGENCY ROOM", "PHYSICIAN REFERRAL", "TRANSFER FROM HOSPITAL", "WALK-IN/SELF REFERRAL"],
        size=n_records,
        p=[0.50, 0.30, 0.15, 0.05],
    )
    insurance = rng.choice(
        ["Medicare", "Medicaid", "Private", "Self-Pay", "Other"],
        size=n_records,
        p=[0.40, 0.20, 0.30, 0.05, 0.05],
    )

    # --- Utilization history ---
    prior_admissions_count = np.clip(
        rng.negative_binomial(2, 0.5, size=n_records), 0, 20
    ).astype(np.int32)

    has_no_prior = prior_admissions_count == 0
    raw_days = rng.exponential(180.0, size=n_records).clip(1.0, 730.0)
    # Patients with no prior admissions have a null days_since_last_admission
    days_since_last_admission = np.where(has_no_prior, np.nan, raw_days)

    # --- Comorbidities (probability increases with age) ---
    has_diabetes = rng.binomial(
        1, np.clip(0.12 + 0.22 * age_factor, 0.0, 0.85)
    ).astype(np.int32)
    has_heart_failure = rng.binomial(
        1, np.clip(0.07 + 0.22 * age_factor, 0.0, 0.80)
    ).astype(np.int32)
    has_copd = rng.binomial(
        1, np.clip(0.06 + 0.18 * age_factor, 0.0, 0.75)
    ).astype(np.int32)

    # --- Clinical metrics (available at discharge — no post-discharge leakage) ---
    length_of_stay_days = np.clip(
        rng.gamma(3, 2, size=n_records), 1, 60
    ).astype(np.int32)

    num_diagnoses = np.clip(
        rng.integers(1, 18, size=n_records) + has_diabetes + has_heart_failure + has_copd,
        1,
        30,
    ).astype(np.int32)

    num_procedures = np.clip(
        rng.negative_binomial(2, 0.4, size=n_records), 0, 30
    ).astype(np.int32)

    num_lab_events = rng.integers(5, 101, size=n_records).astype(np.int32)

    # right-skewed: most patients have low abnormal-lab ratio
    abnormal_lab_ratio = rng.beta(2.0, 5.0, size=n_records).astype(np.float64)

    num_medications = rng.integers(1, 31, size=n_records).astype(np.int32)

    discharge_location = rng.choice(
        ["HOME", "SNF", "HOME HEALTH CARE", "REHABILITATION", "LONG TERM CARE", "HOSPICE"],
        size=n_records,
        p=[0.45, 0.20, 0.20, 0.08, 0.05, 0.02],
    )

    # --- Construct readmission risk (logistic model + noise) ---
    # Impute missing days with 365 for the log-odds calculation only
    days_imputed = np.where(has_no_prior, 365.0, days_since_last_admission)

    log_odds = (
        -4.20  # intercept calibrated so ~12% base positive rate after noise
        + 0.018 * np.clip(age.astype(float) - 55.0, 0.0, None)
        + 0.32 * np.clip(prior_admissions_count.astype(float), 0.0, 10.0)
        + 0.60 * has_copd.astype(float)
        + 0.55 * has_heart_failure.astype(float)
        + 0.22 * has_diabetes.astype(float)
        + 1.60 * abnormal_lab_ratio
        + 0.07 * num_diagnoses.astype(float)
        # Short stays after high-acuity admissions suggest premature discharge
        - 0.04 * np.clip(length_of_stay_days.astype(float), 0.0, 7.0)
        + 0.018 * np.clip(length_of_stay_days.astype(float) - 7.0, 0.0, None)
        + 0.35 * (insurance == "Medicaid").astype(float)
        + 0.28 * (insurance == "Self-Pay").astype(float)
        # Going home directly is protective; SNF patients are sicker
        - 0.35 * (discharge_location == "HOME").astype(float)
        + 0.28 * (discharge_location == "SNF").astype(float)
        + 0.32 * (admission_type == "EMERGENCY").astype(float)
        # Recent prior admission → elevated risk (decays with time)
        - 0.003 * days_imputed
    )

    # Inject noise so no feature is perfectly predictive
    log_odds += rng.normal(0.0, 0.85, size=n_records)

    probs = 1.0 / (1.0 + np.exp(-log_odds))
    readmitted_30d = rng.binomial(1, probs).astype(np.int32)

    return pl.DataFrame(
        {
            "subject_id": subject_ids,
            "hadm_id": hadm_ids,
            "age": age,
            "gender": gender,
            "admission_type": admission_type,
            "admission_location": admission_location,
            "insurance": insurance,
            "prior_admissions_count": prior_admissions_count,
            "length_of_stay_days": length_of_stay_days,
            "num_diagnoses": num_diagnoses,
            "num_procedures": num_procedures,
            "num_lab_events": num_lab_events,
            "abnormal_lab_ratio": abnormal_lab_ratio,
            "num_medications": num_medications,
            "has_diabetes": has_diabetes,
            "has_heart_failure": has_heart_failure,
            "has_copd": has_copd,
            "discharge_location": discharge_location,
            "days_since_last_admission": days_since_last_admission,
            "readmitted_30d": readmitted_30d,
        }
    )
