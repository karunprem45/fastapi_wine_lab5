"""Compare models on the Wine data with nested CV, keep the best one, and save it with its metrics.

Steps:
0. Load data/wine.csv and validate it (see src/data.py).
1. Stratified 75/25 train/test split. The test set is not used again until step 5.
2. Each candidate model comes with a small grid of hyperparameters.
3. Nested CV on the training set: the outer loop is 5x repeated 5-fold CV (25 folds).
   Inside each outer fold, GridSearchCV with 3-fold CV picks the hyperparameters (by log
   loss) using only that fold's training part, and the outer validation part scores the result.
   This scores "the model type plus its tuning", without the tuning seeing the
   data it is scored on.
4. The model type with the best mean outer macro F1 wins (log loss breaks ties). Its hyperparameters are then
   chosen with 5-fold GridSearchCV on the full training set, and it is refit.
5. Evaluate once on the test set, plus a noise test (reporting only).
6. Save model/wine_model.pkl and model/metrics.json.
"""
import json
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import (
    GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_validate,
)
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

# Hyperparameters are tuned on log loss, not accuracy or F1. The API returns probabilities,
# and log loss is the score that punishes both wrong answers and badly calibrated
# confidence. (Tuning logistic regression on F1 picked C=0.01, which was 98.5% accurate
# in CV but only 64% confident on average.) Model types are then compared on macro F1.
TUNING_SCORE = "neg_log_loss"


def candidates():
    """Model types to compare, each with its hyperparameter grid.

    The first one is the exact model from the original lab (depth-3 tree, nothing tuned),
    kept as a baseline. Every model gets the same scaler inside the pipeline.
    """
    rs = RANDOM_STATE
    return {
        "decision_tree (original lab)": (
            DecisionTreeClassifier(random_state=rs),
            {"clf__max_depth": [3]},
        ),
        "decision_tree (tuned)": (
            DecisionTreeClassifier(random_state=rs),
            {"clf__max_depth": [2, 3, 5, None], "clf__min_samples_leaf": [1, 5]},
        ),
        "logistic_regression (tuned)": (
            LogisticRegression(max_iter=5000, random_state=rs),
            {"clf__C": [0.01, 0.1, 1, 10, 100, 1000]},
        ),
        "random_forest (tuned)": (
            RandomForestClassifier(n_estimators=100, random_state=rs),
            {"clf__max_depth": [4, None], "clf__max_features": ["sqrt", 0.5]},
        ),
    }


def build_pipeline(clf):
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def tuned(clf, grid, inner_splits):
    """Pipeline wrapped in a grid search. Fitting it tunes and then refits on what it was given."""
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=RANDOM_STATE)
    return GridSearchCV(build_pipeline(clf), grid, cv=inner, scoring=TUNING_SCORE)


def short(params):
    return {k.replace("clf__", ""): v for k, v in params.items()}


def compare_models(X_train, y_train):
    """Nested CV: outer 5x5 folds score each model type, inner 3-fold grid search tunes it."""
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
    results = {}
    for name, (clf, grid) in candidates().items():
        scores = cross_validate(
            tuned(clf, grid, inner_splits=3), X_train, y_train, cv=outer,
            scoring=["accuracy", "f1_macro", "neg_log_loss"], return_estimator=True,
        )
        picked = Counter(json.dumps(short(e.best_params_), sort_keys=True) for e in scores["estimator"])
        results[name] = {
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_macro_f1_mean": round(float(scores["test_f1_macro"].mean()), 4),
            "cv_macro_f1_std": round(float(scores["test_f1_macro"].std()), 4),
            "cv_log_loss_mean": round(float(-scores["test_neg_log_loss"].mean()), 4),
            "cv_log_loss_std": round(float(scores["test_neg_log_loss"].std()), 4),
            "grid": {k.replace("clf__", ""): v for k, v in grid.items()},
            # how often each setting won inside the 25 outer folds (shows how stable tuning is)
            "params_picked_in_outer_folds": {k: v for k, v in picked.most_common()},
        }
    return results


def fit_final(name, X_train, y_train):
    """Tune the chosen model type on the whole training set with 5-fold CV, then refit."""
    clf, grid = candidates()[name]
    search = tuned(clf, grid, inner_splits=5).fit(X_train, y_train)
    return search.best_estimator_, short(search.best_params_)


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

    # Model selection and tuning use the training set only. X_test is not touched until a
    # model has been picked and tuned, so the test results below are an unbiased estimate.
    comparison = compare_models(X_train, y_train)
    best_name = max(comparison, key=lambda n: (comparison[n]["cv_macro_f1_mean"],
                                               -comparison[n]["cv_log_loss_mean"]))
    model, best_params = fit_final(best_name, X_train, y_train)

    y_pred = model.predict(X_test)
    feature_std = X_train.std(axis=0)

    # Noise test for every candidate (each tuned on the training set the same way).
    # Reporting only: it runs after selection and does not change which model is saved.
    noise = {
        name: noise_test(fit_final(name, X_train, y_train)[0], X_test, y_test, feature_std)
        for name in candidates()
    }

    metrics = {
        "selected_model": best_name,
        "selected_params": best_params,
        "selection_rule": (
            "highest mean macro F1 in nested CV on the training set (outer 5x repeated "
            "5-fold, inner 3-fold grid search tuned on log loss); final hyperparameters "
            "from 5-fold grid search on log loss over the full training set"
        ),
        "dataset": "UCI Wine, data/wine.csv",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "model_comparison": comparison,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "test_log_loss": round(float(log_loss(y_test, model.predict_proba(X_test))), 4),
        "test_mean_confidence": round(float(model.predict_proba(X_test).max(axis=1).mean()), 4),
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

    print("nested CV on the training set (outer 5x5 folds, inner 3-fold grid search on log loss):")
    print(f"{'model':32s} {'CV accuracy':15s} {'CV macro F1':15s} {'CV log loss':15s}")
    for name, r in comparison.items():
        mark = "  <- selected" if name == best_name else ""
        print(f"{name:32s} {r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f}"
              f"  {r['cv_macro_f1_mean']:.3f} ± {r['cv_macro_f1_std']:.3f}"
              f"  {r['cv_log_loss_mean']:.3f} ± {r['cv_log_loss_std']:.3f}{mark}")
    print(f"\nfinal hyperparameters for {best_name}: {best_params}")
    print(f"\ntest accuracy {metrics['test_accuracy']}, macro F1 {metrics['test_macro_f1']}, "
          f"log loss {metrics['test_log_loss']}, mean confidence {metrics['test_mean_confidence']}")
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
