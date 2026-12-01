import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

NUMERIC_FEATURES = [
    "passenger_count", "pickup_longitude", "pickup_latitude",
    "dropoff_longitude", "dropoff_latitude", "distance_km", "manhattan_km",
    "abs_lat_diff", "abs_lon_diff", "euclid_deg", "bearing",
    "distance_per_passenger", "jfk_pickup", "jfk_dropoff",
    "lga_pickup", "lga_dropoff", "ewr_pickup", "ewr_dropoff",
    "midtown_pickup", "midtown_dropoff", "downtown_pickup",
    "downtown_dropoff", "central_park_pickup", "central_park_dropoff",
    "is_weekend", "is_rush_hour"
]
CATEGORICAL_FEATURES = [
    "pickup_hour", "pickup_dow", "pickup_month", "year_idx",
    "pickup_cluster", "dropoff_cluster"
]
TARGET = "fare_amount"

# Coordinates are (latitude, longitude).
LANDMARKS = {
    "jfk": (40.6413, -73.7781),
    "lga": (40.7769, -73.8740),
    "ewr": (40.6895, -74.1745),
    "midtown": (40.7549, -73.9840),
    "downtown": (40.7130, -74.0060),
    "central_park": (40.7829, -73.9654),
}

def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0088
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def _base_features(df):
    x = df.copy()
    dt = pd.to_datetime(x["pickup_datetime"], errors="coerce")
    x["pickup_hour"] = dt.dt.hour.fillna(0).astype(int)
    x["pickup_dow"] = dt.dt.dayofweek.fillna(0).astype(int)
    x["pickup_month"] = dt.dt.month.fillna(1).astype(int)
    # The report uses an index for the 2009–2015 period. Clip to valid training categories.
    x["year_idx"] = (dt.dt.year.fillna(2009).astype(int) - 2009).clip(0, 6)
    x["is_weekend"] = (x["pickup_dow"] >= 5).astype("int8")
    x["is_rush_hour"] = (
        x["pickup_hour"].between(7, 10) | x["pickup_hour"].between(16, 19)
    ).astype("int8")

    plat, plon = x["pickup_latitude"].to_numpy(), x["pickup_longitude"].to_numpy()
    dlat, dlon = x["dropoff_latitude"].to_numpy(), x["dropoff_longitude"].to_numpy()
    x["distance_km"] = haversine_km(plat, plon, dlat, dlon)
    x["manhattan_km"] = (
        haversine_km(plat, plon, dlat, plon)
        + haversine_km(dlat, plon, dlat, dlon)
    )
    x["abs_lat_diff"] = np.abs(plat - dlat)
    x["abs_lon_diff"] = np.abs(plon - dlon)
    x["euclid_deg"] = np.sqrt(x["abs_lat_diff"] ** 2 + x["abs_lon_diff"] ** 2)
    lat1, lat2 = np.radians(plat), np.radians(dlat)
    dlon_rad = np.radians(dlon - plon)
    y = np.sin(dlon_rad) * np.cos(lat2)
    z = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon_rad)
    x["bearing"] = (np.degrees(np.arctan2(y, z)) + 360) % 360
    x["distance_per_passenger"] = x["distance_km"] / x["passenger_count"].clip(lower=1)

    for name, (lat, lon) in LANDMARKS.items():
        x[f"{name}_pickup"] = haversine_km(plat, plon, lat, lon)
        x[f"{name}_dropoff"] = haversine_km(dlat, dlon, lat, lon)
    return x

class TaxiFeatureEngineer:
    def __init__(self, n_clusters=20, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.pickup_clusterer = MiniBatchKMeans(
            n_clusters=n_clusters, random_state=random_state, batch_size=4096, n_init=3
        )
        self.dropoff_clusterer = MiniBatchKMeans(
            n_clusters=n_clusters, random_state=random_state, batch_size=4096, n_init=3
        )
        self.fitted_ = False

    def fit(self, train_df):
        base = _base_features(train_df)
        pickup = base[["pickup_latitude", "pickup_longitude"]].to_numpy()
        dropoff = base[["dropoff_latitude", "dropoff_longitude"]].to_numpy()
        if len(base) < self.n_clusters:
            raise ValueError(f"At least {self.n_clusters} cleaned training rows are required.")
        self.pickup_clusterer.fit(pickup)
        self.dropoff_clusterer.fit(dropoff)
        self.fitted_ = True
        return self

    def transform(self, df):
        if not self.fitted_:
            raise RuntimeError("Call fit() on training data before transform().")
        x = _base_features(df)
        x["pickup_cluster"] = self.pickup_clusterer.predict(
            x[["pickup_latitude", "pickup_longitude"]].to_numpy()
        )
        x["dropoff_cluster"] = self.dropoff_clusterer.predict(
            x[["dropoff_latitude", "dropoff_longitude"]].to_numpy()
        )
        # Keep category IDs in a compact, stable integer range.
        for col in CATEGORICAL_FEATURES:
            x[col] = x[col].fillna(0).astype("int32")
        x[NUMERIC_FEATURES] = x[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
        return x[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    def fit_transform(self, train_df):
        return self.fit(train_df).transform(train_df)


CATEGORY_LEVELS = {
    "pickup_hour": list(range(24)),
    "pickup_dow": list(range(7)),
    "pickup_month": list(range(1, 13)),
    "year_idx": list(range(7)),
    "pickup_cluster": list(range(20)),
    "dropoff_cluster": list(range(20)),
}

def to_lightgbm_frame(features):
    """Use fixed pandas category domains so train and inference encodings stay aligned."""
    out = features.copy()
    for col, levels in CATEGORY_LEVELS.items():
        out[col] = pd.Categorical(out[col].astype(int), categories=levels)
    return out
