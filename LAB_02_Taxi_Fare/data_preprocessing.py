from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = [
    "fare_amount", "pickup_datetime", "pickup_longitude", "pickup_latitude",
    "dropoff_longitude", "dropoff_latitude", "passenger_count"
]

def load_taxi_data(csv_path, max_rows=1_000_000):
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put the NYC taxi training CSV at data/train.csv."
        )
    df = pd.read_csv(path, nrows=None if max_rows == 0 else max_rows)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df

def clean_taxi_data(df):
    """Apply the domain bounds described in the LAB 02 report."""
    data = df[REQUIRED_COLUMNS].copy()
    data["pickup_datetime"] = pd.to_datetime(data["pickup_datetime"], errors="coerce")
    numeric = [c for c in REQUIRED_COLUMNS if c != "pickup_datetime"]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=REQUIRED_COLUMNS)
    data = data[
        data["fare_amount"].between(2.50, 250.00)
        & data["passenger_count"].between(1, 6)
        & data["pickup_longitude"].between(-74.35, -73.60)
        & data["dropoff_longitude"].between(-74.35, -73.60)
        & data["pickup_latitude"].between(40.40, 41.10)
        & data["dropoff_latitude"].between(40.40, 41.10)
    ].copy()
    data["passenger_count"] = data["passenger_count"].round().astype("int16")
    if data.empty:
        raise ValueError("No rows remain after cleaning. Check the CSV and coordinate columns.")
    return data.reset_index(drop=True)
