import numpy as np
from sklearn.metrics import brier_score_loss, roc_curve
from sklearn.calibration import calibration_curve

def youden_threshold(y_true, probabilities):
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    valid = np.isfinite(thresholds)
    if not valid.any():
        return 0.5
    idx = np.argmax((tpr - fpr)[valid])
    return float(thresholds[valid][idx])

def expected_calibration_error(y_true, probabilities, bins=10):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probabilities >= lo) & (probabilities < hi if hi < 1 else probabilities <= hi)
        if mask.any():
            confidence = probabilities[mask].mean()
            accuracy = y_true[mask].mean()
            ece += mask.mean() * abs(accuracy - confidence)
    return float(ece)

def calibration_summary(y_true, probabilities):
    return {
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "ece": expected_calibration_error(y_true, probabilities),
    }

def mc_dropout_interval(model, row, passes=50):
    """Approximate prediction interval using dropout-active forward passes."""
    import tensorflow as tf
    x = np.asarray(row, dtype=np.float32).reshape(1, -1)
    draws = np.array([float(model(x, training=True).numpy().ravel()[0]) for _ in range(passes)])
    return {
        "mean": float(draws.mean()),
        "lower_95": float(np.quantile(draws, 0.025)),
        "upper_95": float(np.quantile(draws, 0.975)),
        "std": float(draws.std()),
    }
