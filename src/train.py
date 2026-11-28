"""Compare three models on the Wine data, keep the best one, and save it with its metrics.

Steps:
0. Load data/wine.csv and validate it (see src/data.py).
1. Stratified 75/25 train/test split.
2. 10x repeated 5-fold CV on the training set for each candidate (50 fits each),
   so the comparison isn't decided by one lucky split.
3. Pick the candidate with the best mean CV macro F1 and refit it on the full training set.
4. Evaluate once on the test set, plus a noise test: add Gaussian noise to the test
   features and see how fast accuracy drops.
5. Save model/wine_model.pkl and model/metrics.json.
"""
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data import CLASS_NAMES, FEATURE_NAMES, RANDOM_STATE, describe, load_data, split_data

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "wine_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"

# NumPy 2 + Apple Accelerate prints false "overflow/divide by zero in matmul" warnings
# for logistic regression on macOS. The results are correct, so hide only that message.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0]  # noise std as a fraction of each feature's std


def candidates():
    """Baseline from the original lab plus two alternatives. Every model gets the same scaler."""
    return {
        "decision_tree (original lab)": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE),
    }


def build_pipeline(clf):
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def compare_models(X_train, y_train):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
    results = {}
    for name, clf in candidates().items():
        scores = cross_validate(
            build_pipeline(clf), X_train, y_train, cv=cv,
            scoring=["accuracy", "f1_macro"],
        )
        results[name] = {
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_macro_f1_mean": round(float(scores["test_f1_macro"].mean()), 4),
            "cv_macro_f1_std": round(float(scores["test_f1_macro"].std()), 4),
        }
    return results


def noise_test(model, X_test, y_test, feature_std):
    rng = np.random.default_rng(RANDOM_STATE)
    out = {}
    for level in NOISE_LEVELS:
        accs = []
        for _ in range(20):  # average over 20 noise draws
            noisy = X_test + rng.normal(0, 1, X_test.shape) * feature_std * level
            accs.append(accuracy_score(y_test, model.predict(np.clip(noisy, 0, None))))
        out[str(level)] = round(float(np.mean(accs)), 4)
    return out


def fit_model(data_path=None):
    X, y = load_data(data_path) if data_path else load_data()  # raises DataValidationError if the CSV has any problem
    print(describe(X, y) + "\n")
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Model selection uses the training set only. X_test is not touched until a model
    # has been picked, so the test results below are an unbiased estimate.
    comparison = compare_models(X_train, y_train)
    best_name = max(comparison, key=lambda n: comparison[n]["cv_macro_f1_mean"])

    model = build_pipeline(candidates()[best_name]).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    feature_std = X_train.std(axis=0)

    # Noise test for every candidate. Reporting only: it runs after selection and
    # does not change which model is saved.
    noise = {
        name: noise_test(build_pipeline(clf).fit(X_train, y_train), X_test, y_test, feature_std)
        for name, clf in candidates().items()
    }

    metrics = {
        "selected_model": best_name,
        "selection_rule": "highest mean macro F1 over 10x repeated 5-fold CV on the training set",
        "dataset": "UCI Wine, data/wine.csv",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "model_comparison": comparison,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "test_confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "noise_test_accuracy": noise,
        "feature_ranges": {
            name: [round(float(lo), 3), round(float(hi), 3)]
            for name, lo, hi in zip(FEATURE_NAMES, X_train.min(axis=0), X_train.max(axis=0))
        },
        "class_names": CLASS_NAMES,
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"{'model':32s} {'CV accuracy':15s} {'CV macro F1':15s}")
    for name, r in comparison.items():
        mark = "  <- selected" if name == best_name else ""
        print(f"{name:32s} {r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f}"
              f"  {r['cv_macro_f1_mean']:.3f} ± {r['cv_macro_f1_std']:.3f}{mark}")
    print(f"\ntest accuracy {metrics['test_accuracy']}, macro F1 {metrics['test_macro_f1']}")
    print("confusion matrix", metrics["test_confusion_matrix"])
    print("\nnoise test, accuracy on the test set with Gaussian noise added (std = k x feature std):")
    print(f"{'model':32s}" + "".join(f"{'k=' + str(k):>9s}" for k in NOISE_LEVELS))
    for name, accs in noise.items():
        print(f"{name:32s}" + "".join(f"{a:9.3f}" for a in accs.values()))
    return model, metrics


if __name__ == "__main__":
    import argparse
    import sys

    from src.data import DataValidationError

    parser = argparse.ArgumentParser(description="Compare models on the Wine data and save the best one.")
    parser.add_argument("--data", help="CSV to train on (default: data/wine.csv)")
    args = parser.parse_args()
    try:
        fit_model(args.data)
    except DataValidationError as e:
        print(f"training stopped, {e}", file=sys.stderr)
        sys.exit(1)
