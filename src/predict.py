"""Model loading and prediction helpers."""
import json

import joblib
import numpy as np

from src.data import CLASS_NAMES
from src.train import METRICS_PATH, MODEL_PATH


def load_model(path=MODEL_PATH):
    """Load the saved pipeline. Raises FileNotFoundError if train.py has not been run."""
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m src.train` first.")
    return joblib.load(path)


def load_metrics(path=METRICS_PATH):
    return json.loads(path.read_text()) if path.exists() else {}


def predict_with_proba(model, X):
    """Return one dict per row: class id, class name, confidence and per-class probabilities."""
    X = np.asarray(X, dtype=float)
    probas = model.predict_proba(X)
    results = []
    for row in probas:
        idx = int(np.argmax(row))
        results.append(
            {
                "class_id": idx,
                "cultivar": CLASS_NAMES[idx],
                "confidence": round(float(row[idx]), 4),
                "probabilities": {
                    name: round(float(p), 4) for name, p in zip(CLASS_NAMES, row)
                },
            }
        )
    return results
