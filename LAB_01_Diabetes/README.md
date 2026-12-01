# LAB 01 — Diabetes Prediction with a Residual MLP

This is a **reconstructed coursework implementation** based on the methodology described in the supplied LAB 01 report. The PDF lists the intended modules but does not include their actual source code or notebook. Therefore, this project is not the original implementation and does not claim to reproduce the report's exact metrics.

## Project layout
- `src/data_loader.py` — load the Pima Indians Diabetes CSV and identify impossible zero values.
- `src/preprocessor.py` — train-only iterative imputation, feature engineering and scaling.
- `src/baseline_models.py` — Logistic Regression, KNN, SVM, Random Forest and Gradient Boosting.
- `src/mlp_model.py` — optional TensorFlow residual MLP with Swish and dropout.
- `src/clinical_engine.py` — threshold selection, calibration metrics and MC-dropout uncertainty.
- `src/train_pipeline.py` — train/evaluate models and save artifacts.
- `app.py` — optional Streamlit screening demo.

## Dataset
Download a Pima Indians Diabetes CSV and place it at `data/diabetes.csv`. The CSV should contain the usual columns:
`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`.

A commonly used public dataset has 768 rows. Do not upload private patient data.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Train
```bash
python -m src.train_pipeline --data data/diabetes.csv --output artifacts
```

TensorFlow is optional. If installed, the pipeline also trains the residual MLP. Without TensorFlow, the five scikit-learn baselines still run.

## Run the demo
```bash
streamlit run app.py
```
The demo is an educational screening prototype, **not a medical diagnostic tool**. It must not be used to make healthcare decisions.
