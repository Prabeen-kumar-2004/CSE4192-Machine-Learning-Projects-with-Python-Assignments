from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from feature_engineering import TaxiFeatureEngineer, NUMERIC_FEATURES, CATEGORICAL_FEATURES, to_lightgbm_frame

class TaxiFarePredictor:
    """Load the fitted preprocessing objects and LightGBM model for app/API inference."""
    def __init__(self, model_dir="models"):
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "deployment_config.json"
        prep_path = self.model_dir / "preprocessing.joblib"
        model_path = self.model_dir / "lightgbm_model.txt"
        for path in (config_path, prep_path, model_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing model artifact: {path}. Run `python main.py` first.")
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        artifacts = joblib.load(prep_path)
        self.feature_engineer = artifacts["feature_engineer"]
        self.model = lgb.Booster(model_file=str(model_path))

    def predict(self, trip):
        """trip: dict with pickup/dropoff coordinates, pickup_datetime and passenger_count."""
        frame = pd.DataFrame([trip])
        features = to_lightgbm_frame(self.feature_engineer.transform(frame))
        prediction = float(np.expm1(self.model.predict(features)[0]))
        return {
            "estimated_fare": max(0.0, prediction),
            "distance_km": float(features["distance_km"].iloc[0]),
            "warning": self._input_warning(trip)
        }

    @staticmethod
    def _input_warning(trip):
        warnings = []
        for key, lo, hi in [
            ("pickup_latitude", 40.40, 41.10), ("dropoff_latitude", 40.40, 41.10),
            ("pickup_longitude", -74.35, -73.60), ("dropoff_longitude", -74.35, -73.60)
        ]:
            value = float(trip[key])
            if not lo <= value <= hi:
                warnings.append(f"{key} is outside the NYC training bounds.")
        if (trip["pickup_latitude"] == trip["dropoff_latitude"]
                and trip["pickup_longitude"] == trip["dropoff_longitude"]):
            warnings.append("Pickup and drop-off coordinates are identical.")
        year = pd.Timestamp(trip["pickup_datetime"]).year
        if not 2009 <= year <= 2015:
            warnings.append("Pickup year is outside the 2009–2015 training period.")
        return warnings
