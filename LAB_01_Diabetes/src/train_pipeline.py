import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from src.data_loader import load_diabetes_csv, identify_invalid_zeros
from src.preprocessor import DiabetesPreprocessor, RAW_FEATURES
from src.baseline_models import build_baselines
from src.clinical_engine import youden_threshold, calibration_summary

def main():
    parser = argparse.ArgumentParser(description="Train LAB 01 diabetes coursework models.")
    parser.add_argument("--data", default="data/diabetes.csv")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)

    df = load_diabetes_csv(args.data)
    print("Invalid zero counts:", identify_invalid_zeros(df))
    X = df[RAW_FEATURES]
    y = df["Outcome"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    prep = DiabetesPreprocessor(random_state=42)
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)
    joblib.dump(prep, out / "preprocessor.joblib")

    rows, fitted = [], {}
    for name, model in build_baselines().items():
        model.fit(X_train_t, y_train)
        p = model.predict_proba(X_test_t)[:, 1]
        threshold = youden_threshold(y_test, p)
        pred = (p >= threshold).astype(int)
        rows.append({
            "model": name, "threshold_youden": threshold,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, p),
            "brier": calibration_summary(y_test, p)["brier_score"],
            "ece": calibration_summary(y_test, p)["ece"],
            "confusion_matrix": confusion_matrix(y_test, pred).tolist()
        })
        fitted[name] = model
        joblib.dump(model, out / (name.lower().replace(" ", "_") + ".joblib"))

    # Optional TensorFlow residual MLP
    try:
        from src.mlp_model import build_residual_mlp
        import tensorflow as tf
        mlp = build_residual_mlp(X_train_t.shape[1])
        class_weights = {0: 1.0, 1: 1.65}
        mlp.fit(X_train_t, y_train, validation_split=0.2, epochs=28, batch_size=32,
                class_weight=class_weights, callbacks=[
                    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True)
                ], verbose=1)
        p = mlp.predict(X_test_t, verbose=0).ravel()
        threshold = youden_threshold(y_test, p)
        pred = (p >= threshold).astype(int)
        rows.append({
            "model": "Residual MLP", "threshold_youden": threshold,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, p),
            "brier": calibration_summary(y_test, p)["brier_score"],
            "ece": calibration_summary(y_test, p)["ece"],
            "confusion_matrix": confusion_matrix(y_test, pred).tolist()
        })
        mlp.save(out / "residual_mlp.keras")
    except (ImportError, RuntimeError) as e:
        print("Skipping optional Residual MLP:", e)

    result = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    result.to_csv(out / "model_comparison.csv", index=False)
    result.to_json(out / "model_comparison.json", orient="records", indent=2)
    print(result.to_string(index=False))
    print(f"Artifacts saved in: {out.resolve()}")

if __name__ == "__main__":
    main()
