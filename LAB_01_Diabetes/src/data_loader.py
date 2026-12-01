from pathlib import Path
import pandas as pd

EXPECTED = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def load_diabetes_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download the Pima diabetes CSV and place it there."
        )
    df = pd.read_csv(path)
    # Normalize common target-column variants.
    target_candidates = ["Outcome", "outcome", "Diabetes", "diabetes", "target"]
    target = next((c for c in target_candidates if c in df.columns), None)
    if target is None:
        raise ValueError(f"Could not find target column. Expected one of {target_candidates}.")
    missing = [c for c in EXPECTED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    df = df[EXPECTED + [target]].copy()
    df = df.rename(columns={target: "Outcome"})
    for col in EXPECTED + ["Outcome"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Outcome"])
    df["Outcome"] = df["Outcome"].astype(int)
    if not set(df["Outcome"].unique()).issubset({0, 1}):
        raise ValueError("Outcome must contain only 0 and 1.")
    return df

def identify_invalid_zeros(df):
    """Return counts of physiologically implausible zero readings described in the report."""
    return {c: int((df[c] == 0).sum()) for c in ZERO_AS_MISSING if c in df.columns}
