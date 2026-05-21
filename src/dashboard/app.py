"""
Streamlit dashboard for readmission risk prediction.

Tab 1 — Patient Prediction:
  • Sidebar form with all patient features
  • Predicted risk probability + color-coded risk band
  • SHAP waterfall plot for the specific patient

Tab 2 — Model Performance:
  • ROC curve, PR curve, calibration curve, confusion matrix
  • Key metrics from reports/metrics.json
  • Global SHAP feature importance
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import shap
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Readmission Risk Predictor",
    page_icon="🏥",
    layout="wide",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


# ── Cached model loading ──────────────────────────────────────────────────────

@st.cache_resource
def load_artifacts():
    required = [
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "best_model.joblib",
        MODELS_DIR / "xgb_base.joblib",
        MODELS_DIR / "feature_names.joblib",
        MODELS_DIR / "metadata.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        return None, None, None, None, None

    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    xgb_base = joblib.load(MODELS_DIR / "xgb_base.joblib")
    feature_names = joblib.load(MODELS_DIR / "feature_names.joblib")
    with open(MODELS_DIR / "metadata.json") as f:
        metadata = json.load(f)
    return preprocessor, model, xgb_base, feature_names, metadata


@st.cache_resource
def load_explainer(_xgb_base):
    if _xgb_base is None:
        return None
    # Path-dependent mode: no background data, respects feature correlations.
    # Each Streamlit session gets this shared (read-only) explainer; SHAP
    # values are computed per-call so there is no shared mutable state.
    return shap.TreeExplainer(_xgb_base)


def load_metrics() -> Optional[dict]:
    p = REPORTS_DIR / "metrics.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def _risk_band(prob: float) -> tuple[str, str]:
    if prob < 0.10:
        return "LOW", "green"
    if prob < 0.25:
        return "MEDIUM", "orange"
    return "HIGH", "red"


def _preprocess(patient_dict: dict, preprocessor, feature_names) -> np.ndarray:
    from src.features.engineer import add_features, CATEGORICAL_FEATURES, NUMERIC_FEATURES

    row = {**patient_dict, "readmitted_30d": 0}
    df = pl.DataFrame({k: [v] for k, v in row.items()})
    df_feat = add_features(df)
    X_pd = df_feat.select(CATEGORICAL_FEATURES + NUMERIC_FEATURES).to_pandas()
    return preprocessor.transform(X_pd)


def _waterfall_fig(base_val, sv, feature_names, X_row, pred_prob, top_n=10):
    top_idx = np.argsort(np.abs(sv))[-top_n:][::-1]
    sv_top = sv[top_idx]
    fv_top = X_row[top_idx]
    fn_top = [
        (n.split("__", 1)[1] if "__" in n else n)
        for n in [feature_names[i] for i in top_idx]
    ]
    colors = ["#d73027" if v > 0 else "#4575b4" for v in sv_top]

    fig, ax = plt.subplots(figsize=(8, 5))
    y_pos = np.arange(len(sv_top))[::-1]
    ax.barh(y_pos, sv_top[::-1], color=colors[::-1])
    labels = [f"{n} = {float(v):.2f}" for n, v in zip(fn_top[::-1], fv_top[::-1])]
    ax.set_yticks(np.arange(len(sv_top)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP value (log-odds impact)")
    ax.set_title(f"Patient Risk Breakdown  |  Predicted prob = {pred_prob:.3f}")
    fig.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

preprocessor, model, xgb_base, feature_names, metadata = load_artifacts()
explainer = load_explainer(xgb_base)

st.title("🏥 30-Day Hospital Readmission Risk Predictor")

if model is None:
    st.error(
        "Models not found. Run the full pipeline first:\n\n"
        "```bash\npython -m src.cli all\n```"
    )
    st.stop()

tab1, tab2 = st.tabs(["Patient Prediction", "Model Performance"])

# ── Sidebar is global (outside any tab context so it's always visible) ────────
with st.sidebar:
    st.header("Patient Features")

    age = st.slider("Age", 18, 90, 65)
    gender = st.selectbox("Gender", ["M", "F"])
    admission_type = st.selectbox(
        "Admission Type", ["EMERGENCY", "ELECTIVE", "URGENT", "OBSERVATION"]
    )
    admission_location = st.selectbox(
        "Admission Location",
        ["EMERGENCY ROOM", "PHYSICIAN REFERRAL", "TRANSFER FROM HOSPITAL", "WALK-IN/SELF REFERRAL"],
    )
    insurance = st.selectbox(
        "Insurance", ["Medicare", "Medicaid", "Private", "Self-Pay", "Other"]
    )
    discharge_location = st.selectbox(
        "Discharge Location",
        ["HOME", "SNF", "HOME HEALTH CARE", "REHABILITATION", "LONG TERM CARE", "HOSPICE"],
    )
    st.markdown("---")
    prior_admissions_count = st.slider("Prior Admissions (lifetime)", 0, 20, 2)

    # Use a checkbox so there's no ambiguity: 0 days is a valid value for
    # patients discharged and re-admitted the same day.
    first_admission = st.checkbox("First-ever admission (no prior)", value=(prior_admissions_count == 0))
    if first_admission:
        days_since_last_admission = None
    else:
        days_since_last_admission = float(
            st.number_input("Days since last admission", min_value=0.0, value=30.0, step=1.0)
        )

    length_of_stay_days = st.slider("Length of Stay (days)", 1, 60, 5)
    st.markdown("---")
    num_diagnoses = st.slider("Number of Diagnoses", 1, 30, 6)
    num_procedures = st.slider("Number of Procedures", 0, 30, 2)
    num_lab_events = st.slider("Number of Lab Events", 5, 100, 30)
    abnormal_lab_ratio = st.slider("Abnormal Lab Ratio", 0.0, 1.0, 0.20, step=0.01)
    num_medications = st.slider("Number of Medications", 1, 30, 8)
    st.markdown("---")
    has_diabetes = int(st.checkbox("Has Diabetes"))
    has_heart_failure = int(st.checkbox("Has Heart Failure"))
    has_copd = int(st.checkbox("Has COPD"))

    run_btn = st.button("Predict Risk", type="primary", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Patient Prediction
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    patient_dict = {
        "subject_id": 0,
        "hadm_id": 0,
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
    }

    if run_btn:
        with st.spinner("Computing risk..."):
            X = _preprocess(patient_dict, preprocessor, feature_names)
            prob = float(model.predict_proba(X)[0, 1])
            band, color = _risk_band(prob)

        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            st.metric("Risk Probability", f"{prob:.1%}")
        with col2:
            st.markdown(
                f"<h2 style='color:{color};text-align:center'>{band} RISK</h2>",
                unsafe_allow_html=True,
            )
        with col3:
            st.metric(
                "Threshold guidance",
                "Refer for care management" if band != "low" else "Standard follow-up",
            )

        if explainer is not None:
            sv = explainer.shap_values(X)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.array(sv).flatten()
            base_val = explainer.expected_value
            if isinstance(base_val, (list, np.ndarray)):
                base_val = float(base_val[0])

            fig = _waterfall_fig(base_val, sv, feature_names, X[0], prob)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Run the explain stage to enable waterfall plots.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Model Performance
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    metrics = load_metrics()

    if metrics is None:
        st.warning("No metrics found. Run `python -m src.cli evaluate` first.")
    else:
        st.subheader("Model Metrics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        col2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
        col3.metric("Brier Score", f"{metrics['brier_score']:.4f}")
        col4.metric(
            f"Recall @ {metrics['optimal_threshold']:.3f}",
            f"{metrics['recall_at_optimal']:.3f}",
        )

        st.markdown("---")

        # Show saved report images
        img_col1, img_col2 = st.columns(2)
        for col, img_name in zip(
            [img_col1, img_col2, img_col1, img_col2],
            ["roc_curve.png", "pr_curve.png", "calibration_curve.png", "confusion_matrix.png"],
        ):
            img_path = REPORTS_DIR / img_name
            if img_path.exists():
                col.image(str(img_path), caption=img_name.replace("_", " ").replace(".png", ""))

    # Global SHAP
    shap_img = REPORTS_DIR / "shap_global_importance.png"
    if shap_img.exists():
        st.markdown("---")
        st.subheader("Global Feature Importance (SHAP)")
        st.image(str(shap_img))

    # Raw metrics JSON
    if metrics:
        with st.expander("Raw metrics.json"):
            st.json(metrics)
