from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.preprocessor import RAW_FEATURES

st.set_page_config(page_title="Diabetes Screening Coursework Demo", page_icon="🧪", layout="centered")
st.title("Diabetes Risk Screening — Coursework Demo")
st.warning("Educational prototype only. This is not a diagnosis or medical advice. Do not use it to make healthcare decisions.")
artifact_dir = Path("artifacts")
prep_path = artifact_dir / "preprocessor.joblib"
models = list(artifact_dir.glob("*.joblib")) if artifact_dir.exists() else []
model_paths = [p for p in models if p.name != "preprocessor.joblib"]
if not prep_path.exists() or not model_paths:
    st.info("Train the project first: `python -m src.train_pipeline --data data/diabetes.csv`")
    st.stop()

model_path = st.selectbox("Select trained model", model_paths, format_func=lambda p: p.stem.replace("_", " ").title())
prep = joblib.load(prep_path)
model = joblib.load(model_path)
defaults = {
    "Pregnancies": 2.0, "Glucose": 120.0, "BloodPressure": 70.0,
    "SkinThickness": 20.0, "Insulin": 80.0, "BMI": 28.0,
    "DiabetesPedigreeFunction": 0.5, "Age": 30.0
}
# Explicit values kept separate to avoid silently treating this interface as clinical guidance.
defaults["Age"] = 30.0
with st.form("patient_inputs"):
    values = {}
    cols = st.columns(2)
    for i, name in enumerate(RAW_FEATURES):
        with cols[i % 2]:
            values[name] = st.number_input(name, min_value=0.0, value=float(defaults[name]), step=1.0)
    submitted = st.form_submit_button("Run educational demo")
if submitted:
    row = pd.DataFrame([values], columns=RAW_FEATURES)
    transformed = prep.transform(row)
    probability = float(model.predict_proba(transformed)[0, 1])
    st.metric("Model-estimated positive probability", f"{probability:.1%}")
    st.caption("This probability is a model output, not a clinical risk estimate. Confirmatory testing and a qualified clinician are required for real health decisions.")
