import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

RAW_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def _clean_raw(frame):
    x = frame[RAW_FEATURES].copy()
    for col in ZERO_AS_MISSING:
        x.loc[x[col] == 0, col] = np.nan
    return x

def _engineer(imputed):
    x = pd.DataFrame(imputed, columns=RAW_FEATURES)
    glucose, insulin = x["Glucose"], x["Insulin"]
    bmi, age, bp = x["BMI"], x["Age"], x["BloodPressure"]
    # Coursework interaction features; these are not validated clinical indices.
    out = x.copy()
    out["glucose_insulin_product"] = glucose * insulin
    out["glucose_bmi_ratio"] = glucose / (bmi + 1e-6)
    out["bmi_age_interaction"] = bmi * age
    out["glucose_age_interaction"] = glucose * age
    out["bp_glucose_interaction"] = bp * glucose
    out["bmi_squared"] = bmi ** 2
    out["glucose_squared"] = glucose ** 2
    out["age_squared"] = age ** 2
    out["metabolic_risk_count"] = (
        (glucose >= 126).astype(int) + (bmi >= 30).astype(int) + (bp >= 80).astype(int)
    )
    return out

class DiabetesPreprocessor:
    def __init__(self, random_state=42):
        self.imputer = IterativeImputer(max_iter=20, random_state=random_state, initial_strategy="median")
        self.robust = RobustScaler()
        self.standard = StandardScaler()
        self.feature_names_ = None

    def fit(self, raw_x):
        raw = _clean_raw(raw_x)
        imputed_raw = self.imputer.fit_transform(raw)
        engineered = _engineer(imputed_raw)
        self.feature_names_ = list(engineered.columns)
        robusted = self.robust.fit_transform(engineered)
        self.standard.fit(robusted)
        return self

    def transform(self, raw_x):
        raw = _clean_raw(raw_x)
        imputed_raw = self.imputer.transform(raw)
        engineered = _engineer(imputed_raw)
        return self.standard.transform(self.robust.transform(engineered))

    def fit_transform(self, raw_x):
        return self.fit(raw_x).transform(raw_x)
