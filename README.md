# Readmission Risk Predictor

> **Predict 30-day hospital readmission risk** using XGBoost + calibrated probabilities,
> SHAP explanations, a FastAPI prediction service, and a Streamlit dashboard.

---

## Problem Statement

Hospital readmissions within 30 days are a major quality-of-care indicator and a significant
financial burden (~$26B/year in the U.S.). This system uses structured admission data — available
at the point of discharge — to estimate each patient's readmission probability and explain *why*
the model flagged them as high-risk, enabling targeted care-management interventions.

---

## Architecture

```mermaid
graph TD
    A[Raw Data<br/>synthetic / MIMIC-IV] -->|ingest stage| B[raw.parquet]
    B -->|features stage| C[features.parquet]
    C -->|train stage| D[XGBoost + LR<br/>CalibratedClassifierCV]
    D -->|MLflow| E[(mlruns/)]
    D -->|joblib| F[models/]
    F -->|evaluate stage| G[reports/metrics.json<br/>ROC · PR · Calibration plots]
    F -->|explain stage| H[reports/shap_*.png]
    F -->|FastAPI| I[POST /predict<br/>GET /health]
    F -->|Streamlit| J[Dashboard<br/>Tab1: Patient · Tab2: Performance]
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install uv
uv pip install -e ".[dev]"
```

> **Windows users**: the Makefile targets require Git Bash, WSL, or
> `make` from [Chocolatey](https://chocolatey.org/) / [Scoop](https://scoop.sh/).
> Alternatively, run the `python -m src.cli` commands directly.

### 2. Run the full pipeline (synthetic data, ~2 min)

```bash
python -m src.cli all
```

Or stage by stage:

```bash
python -m src.cli ingest    # generates synthetic data → data/processed/raw.parquet
python -m src.cli features  # feature engineering     → data/processed/features.parquet
python -m src.cli train     # trains + logs to MLflow → models/
python -m src.cli evaluate  # metrics + plots         → reports/
python -m src.cli explain   # SHAP plots              → reports/
```

### 3. Start the API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
# or:  make serve-api
```

Test it:

```bash
# /health is open (no auth)
curl http://localhost:8000/health

# /predict requires X-API-Key when API_KEY env var is set
# (omit the header in local dev if API_KEY is not set)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "age": 72, "gender": "M", "admission_type": "EMERGENCY",
    "admission_location": "EMERGENCY ROOM", "insurance": "Medicare",
    "prior_admissions_count": 3, "length_of_stay_days": 5,
    "num_diagnoses": 8, "num_procedures": 2, "num_lab_events": 45,
    "abnormal_lab_ratio": 0.35, "num_medications": 12,
    "has_diabetes": 1, "has_heart_failure": 1, "has_copd": 0,
    "discharge_location": "HOME", "days_since_last_admission": 45.0
  }'
```

### 4. Start the Dashboard

```bash
streamlit run src/dashboard/app.py
# or:  make serve-dashboard
```

---

## How to Swap in Real MIMIC-IV Data

1. **Obtain access** — MIMIC-IV requires credentialing via
   [PhysioNet](https://physionet.org/content/mimiciv/).

2. **Download the CSV files** and place them in `data/raw/mimic-iv/`:
   - `admissions.csv`
   - `patients.csv`
   - `diagnoses_icd.csv`
   - `labevents.csv`
   - `prescriptions.csv` *(optional)*

3. **Edit `config.yaml`**:
   ```yaml
   data:
     source: mimic          # ← change this line
     mimic:
       path: data/raw/mimic-iv/
   ```

4. **Re-run the full pipeline**:
   ```bash
   python -m src.cli all
   ```

The MIMIC ETL is in [src/data/mimic.py](src/data/mimic.py) — it joins the five tables
using DuckDB for fast in-process SQL and produces the same 20-column schema as the
synthetic data, so no other code changes are needed.

---

## Repository Structure

```
.
├── src/
│   ├── config.py               config loader (reads config.yaml)
│   ├── cli.py                  Typer CLI — pipeline stages
│   ├── data/
│   │   ├── synthetic.py        20k synthetic admission records
│   │   ├── mimic.py            MIMIC-IV DuckDB ETL
│   │   └── loader.py           abstract load_raw() → polars DataFrame
│   ├── features/
│   │   └── engineer.py         feature engineering, preprocessor, leakage audit
│   ├── models/
│   │   ├── train.py            LR + XGBoost + calibration + MLflow
│   │   ├── evaluate.py         metrics.json + ROC/PR/calibration plots
│   │   └── explain.py          SHAP global + local waterfall plots
│   ├── api/
│   │   └── main.py             FastAPI — /predict, /health
│   └── dashboard/
│       └── app.py              Streamlit two-tab dashboard
├── tests/
│   ├── test_data.py            synthetic data shape, target rate, nulls
│   ├── test_features.py        engineering correctness + no-leakage
│   ├── test_models.py          AUC ≥ 0.65, serialization
│   └── test_api.py             /predict schema, risk ordering, validation
├── data/
│   ├── raw/                    (gitignored) raw MIMIC-IV CSVs go here
│   └── processed/              (gitignored) parquet + numpy artifacts
├── models/                     (gitignored) joblib + metadata.json
├── reports/                    (gitignored) metrics.json + PNG plots
├── .github/workflows/ci.yml    GitHub Actions: lint, type-check, test
├── config.yaml                 all knobs in one place
├── pyproject.toml              PEP 517 project + uv dependencies
├── Makefile                    convenience targets
├── Dockerfile                  single image for API or dashboard
└── docker-compose.yml          api + dashboard services
```

---

## Running Tests

```bash
pytest tests/ -v
# or:  make test
```

---

## Docker

```bash
# Build and start both services
docker-compose up --build

# API → http://localhost:8000/docs
# Dashboard → http://localhost:8501
```

> **Note**: run `python -m src.cli all` first so the `models/` and `reports/`
> directories exist before starting containers.

---

## Screenshots

| Patient Prediction | Model Performance |
|---|---|
| *(screenshot placeholder)* | *(screenshot placeholder)* |

---

## What I Learned

- **Calibrated probabilities matter** — raw XGBoost scores are overconfident; isotonic
  regression on a held-out calibration split dramatically improves the Brier score.
- **scale_pos_weight beats SMOTE** at this class imbalance ratio (~12% positive) for
  tree-based models; SMOTE introduces synthetic noise that hurts precision.
- **Leakage is subtle** — discharge_location *looks* like future information but it is
  recorded at the time of discharge, before any readmission event. Explicit auditing in
  comments prevents accidental future leaks.
- **DuckDB makes MIMIC-IV ETL practical** — 40M+ lab event rows join and aggregate
  without loading everything into memory, using familiar SQL syntax inside Python.
- **SHAP TreeExplainer in path-dependent mode** (no background data) respects feature
  correlations in the tree structure; interventional mode assumes feature independence
  which is violated by engineered features like `age_x_prior_admissions`.
- **PR-AUC is the right selection criterion** at 12% positive rate — a model can gain
  ROC-AUC by scoring negatives well while missing high-risk patients entirely.
- **12% positive rate is enough** — with 20k records the model achieves ~0.78 ROC-AUC
  on synthetic data; real MIMIC-IV is expected to land in the 0.72–0.80 range from
  published benchmarks.
