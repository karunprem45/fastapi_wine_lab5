"""Model loading and prediction helpers."""
import json

import joblib
import numpy as np

from src.data import CLASS_NAMES, FEATURE_NAMES
from src.train import METRICS_PATH, MODEL_PATH


def load_model(path=MODEL_PATH):
    """Load the saved pipeline. Raises FileNotFoundError if train.py has not been run."""
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m src.train` first.")
    return joblib.load(path)


def load_metrics(path=METRICS_PATH):
    return json.loads(path.read_text()) if path.exists() else {}


def out_of_range_features(row, feature_ranges):
    """Names of features outside the min/max seen in training.

    The model still predicts, but these predictions are less trustworthy,
    so the API passes the list back to the caller.
    """
    flagged = []
    for name, value in zip(FEATURE_NAMES, row):
        lo, hi = feature_ranges.get(name, (-np.inf, np.inf))
        if value < lo or value > hi:
            flagged.append(name)
    return flagged


def predict_with_proba(model, X, feature_ranges=None):
    """Return one dict per row: class id, class name, confidence, per-class probabilities,
    and any features outside the training range."""
    X = np.asarray(X, dtype=float)
    probas = model.predict_proba(X)
    results = []
    for row, proba in zip(X, probas):
        idx = int(np.argmax(proba))
        results.append(
            {
                "class_id": idx,
                "cultivar": CLASS_NAMES[idx],
                "confidence": round(float(proba[idx]), 4),
                "probabilities": {
                    name: round(float(p), 4) for name, p in zip(CLASS_NAMES, proba)
                },
                "out_of_range_features": out_of_range_features(row, feature_ranges or {}),
            }
        )
    return results
