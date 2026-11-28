"""Train a scaled Random Forest on the Wine dataset and save the model plus its metrics."""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import CLASS_NAMES, FEATURE_NAMES, RANDOM_STATE, load_data, split_data

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "wine_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


def build_pipeline():
    """StandardScaler + RandomForest in one object, so the API never forgets to scale."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200, max_depth=6, random_state=RANDOM_STATE
                ),
            ),
        ]
    )


def fit_model():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    pipeline = build_pipeline()
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    importances = pipeline.named_steps["clf"].feature_importances_
    top_features = sorted(
        zip(FEATURE_NAMES, importances), key=lambda kv: kv[1], reverse=True
    )[:5]

    metrics = {
        "model": "StandardScaler + RandomForestClassifier(n_estimators=200, max_depth=6)",
        "dataset": "UCI Wine (sklearn.datasets.load_wine)",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "top_features": {name: round(float(v), 4) for name, v in top_features},
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")

    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
    print(json.dumps(metrics, indent=2))
    return pipeline, metrics


if __name__ == "__main__":
    fit_model()
