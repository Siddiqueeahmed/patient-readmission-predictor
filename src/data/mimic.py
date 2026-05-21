"""
MIMIC-IV ETL — produces the same schema as synthetic.py by joining:
  admissions.csv       — hadm_id, subject_id, admittime, dischtime,
                         admission_type, admission_location, discharge_location, insurance
  patients.csv         — subject_id, gender, anchor_age, anchor_year, dod
  diagnoses_icd.csv    — hadm_id, icd_code, icd_version  (one row per diagnosis)
  labevents.csv        — hadm_id, itemid, valuenum, flag  (one row per lab result)
  prescriptions.csv    — hadm_id, drug                    (one row per medication order)

To use: set config.yaml data.source = "mimic" and data.mimic.path = <folder with CSVs>.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl


# ICD-9 / ICD-10 codes used for comorbidity flags
_DIABETES_CODES_9 = ("250",)
_DIABETES_CODES_10 = ("E10", "E11", "E12", "E13", "E14")
_HEART_FAILURE_CODES_9 = ("428",)
_HEART_FAILURE_CODES_10 = ("I50",)
_COPD_CODES_9 = ("491", "492", "496")
_COPD_CODES_10 = ("J41", "J42", "J43", "J44")


def load_mimic(mimic_path: str | Path) -> pl.DataFrame:
    """Load and transform MIMIC-IV CSVs into the project's canonical schema."""
    base = Path(mimic_path)

    # Validate required files exist
    required = ["admissions.csv", "patients.csv", "diagnoses_icd.csv", "labevents.csv"]
    missing = [f for f in required if not (base / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing MIMIC-IV files in {base}: {missing}\n"
            "Download from https://physionet.org/content/mimiciv/ (requires credentialing)."
        )

    con = duckdb.connect()

    # Register CSVs as DuckDB views for efficient SQL processing
    con.execute(f"CREATE VIEW admissions AS SELECT * FROM read_csv_auto('{base}/admissions.csv')")
    con.execute(f"CREATE VIEW patients   AS SELECT * FROM read_csv_auto('{base}/patients.csv')")
    con.execute(f"CREATE VIEW diagnoses  AS SELECT * FROM read_csv_auto('{base}/diagnoses_icd.csv')")
    con.execute(f"CREATE VIEW labevents  AS SELECT * FROM read_csv_auto('{base}/labevents.csv')")
    con.execute(
        f"CREATE VIEW prescriptions AS SELECT * FROM read_csv_auto('{base}/prescriptions.csv')"
        if (base / "prescriptions.csv").exists()
        else "CREATE VIEW prescriptions AS SELECT NULL AS hadm_id, NULL AS drug WHERE FALSE"
    )

    # --- Diagnosis aggregations ---
    # Each ICD code prefix signals a comorbidity; num_diagnoses = total distinct ICD codes
    # ICD-9/10 code sets are defined at module level and interpolated here so the SQL
    # and the constants always stay in sync.
    dm9  = ",".join(f"'{c}'" for c in _DIABETES_CODES_9)
    dm10 = ",".join(f"'{c}'" for c in _DIABETES_CODES_10)
    hf9  = ",".join(f"'{c}'" for c in _HEART_FAILURE_CODES_9)
    hf10 = ",".join(f"'{c}'" for c in _HEART_FAILURE_CODES_10)
    cp9  = ",".join(f"'{c}'" for c in _COPD_CODES_9)
    cp10 = ",".join(f"'{c}'" for c in _COPD_CODES_10)

    con.execute(
        f"""
        CREATE VIEW dx_agg AS
        SELECT
            hadm_id,
            COUNT(DISTINCT icd_code)                                   AS num_diagnoses,
            SUM(CASE WHEN icd_version = 9  AND LEFT(icd_code, 3) IN ({dm9})  THEN 1
                     WHEN icd_version = 10 AND LEFT(icd_code, 3) IN ({dm10}) THEN 1
                     ELSE 0 END) > 0                                   AS has_diabetes,
            SUM(CASE WHEN icd_version = 9  AND LEFT(icd_code, 3) IN ({hf9})  THEN 1
                     WHEN icd_version = 10 AND LEFT(icd_code, 3) IN ({hf10}) THEN 1
                     ELSE 0 END) > 0                                   AS has_heart_failure,
            SUM(CASE WHEN icd_version = 9  AND LEFT(icd_code, 3) IN ({cp9})  THEN 1
                     WHEN icd_version = 10 AND LEFT(icd_code, 3) IN ({cp10}) THEN 1
                     ELSE 0 END) > 0                                   AS has_copd
        FROM diagnoses
        GROUP BY hadm_id
        """
    )

    # --- Lab aggregations ---
    # abnormal_lab_ratio = fraction of results flagged as abnormal
    con.execute(
        """
        CREATE VIEW lab_agg AS
        SELECT
            hadm_id,
            COUNT(*)                                               AS num_lab_events,
            AVG(CASE WHEN LOWER(flag) LIKE '%abnormal%' OR LOWER(flag) LIKE '%delta%'
                     THEN 1.0 ELSE 0.0 END)                       AS abnormal_lab_ratio
        FROM labevents
        WHERE hadm_id IS NOT NULL
        GROUP BY hadm_id
        """
    )

    # --- Medication aggregations ---
    con.execute(
        """
        CREATE VIEW rx_agg AS
        SELECT hadm_id, COUNT(DISTINCT drug) AS num_medications
        FROM prescriptions
        WHERE hadm_id IS NOT NULL
        GROUP BY hadm_id
        """
    )

    # --- Prior admissions per patient ---
    # For each admission, count admissions BEFORE this one (no future leakage).
    # The extra guard `a2.dischtime <= a1.admittime` prevents overlapping stays
    # (MIMIC transfer legs) from producing negative day gaps.
    con.execute(
        """
        CREATE VIEW prior_adm AS
        SELECT
            a1.hadm_id,
            COUNT(a2.hadm_id)                                      AS prior_admissions_count,
            MIN(DATE_DIFF('day', a2.dischtime, a1.admittime))      AS days_since_last_admission
        FROM admissions a1
        LEFT JOIN admissions a2
            ON a1.subject_id = a2.subject_id
            AND a2.admittime < a1.admittime
            AND a2.dischtime <= a1.admittime
        GROUP BY a1.hadm_id
        """
    )

    # --- 30-day readmission label ---
    # Readmission = any SUBSEQUENT admission within 30 days of this discharge
    # We exclude transfers (same-day admissions) to avoid counting transfer legs
    con.execute(
        """
        CREATE VIEW readmission AS
        SELECT
            a1.hadm_id,
            CASE WHEN MIN(DATE_DIFF('day', a1.dischtime, a2.admittime)) <= 30
                 THEN 1 ELSE 0 END                                  AS readmitted_30d
        FROM admissions a1
        LEFT JOIN admissions a2
            ON a1.subject_id = a2.subject_id
            AND a2.admittime > a1.dischtime
            AND DATE_DIFF('day', a1.dischtime, a2.admittime) > 0
        GROUP BY a1.hadm_id
        """
    )

    # --- Final join ---
    result = con.execute(
        """
        SELECT
            a.subject_id,
            a.hadm_id,
            -- Age at admission time (anchor_age + years since anchor_year)
            CAST(p.anchor_age + DATE_DIFF('year', MAKE_DATE(p.anchor_year,1,1), a.admittime) AS INTEGER)
                                                                    AS age,
            p.gender,
            a.admission_type,
            a.admission_location,
            a.insurance,
            COALESCE(pr.prior_admissions_count, 0)                  AS prior_admissions_count,
            DATE_DIFF('day', a.admittime, a.dischtime)              AS length_of_stay_days,
            COALESCE(dx.num_diagnoses,    0)                        AS num_diagnoses,
            0                                                        AS num_procedures,   -- join procedures_icd if needed
            COALESCE(lb.num_lab_events,   0)                        AS num_lab_events,
            COALESCE(lb.abnormal_lab_ratio, 0.0)                    AS abnormal_lab_ratio,
            COALESCE(rx.num_medications,  0)                        AS num_medications,
            COALESCE(dx.has_diabetes,     FALSE)::INTEGER           AS has_diabetes,
            COALESCE(dx.has_heart_failure, FALSE)::INTEGER          AS has_heart_failure,
            COALESCE(dx.has_copd,         FALSE)::INTEGER           AS has_copd,
            a.discharge_location,
            pr.days_since_last_admission,
            COALESCE(rm.readmitted_30d,   0)                        AS readmitted_30d
        FROM admissions a
        JOIN patients p       ON a.subject_id  = p.subject_id
        LEFT JOIN dx_agg   dx ON a.hadm_id     = dx.hadm_id
        LEFT JOIN lab_agg  lb ON a.hadm_id     = lb.hadm_id
        LEFT JOIN rx_agg   rx ON a.hadm_id     = rx.hadm_id
        LEFT JOIN prior_adm pr ON a.hadm_id    = pr.hadm_id
        LEFT JOIN readmission rm ON a.hadm_id  = rm.hadm_id
        WHERE a.dischtime IS NOT NULL          -- exclude in-progress stays
          AND a.hadm_id IS NOT NULL
        """
    ).pl()

    con.close()
    return result
