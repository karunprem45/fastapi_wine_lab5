"""Tests for model selection. The test set must never influence which model or settings are picked."""
import json

import numpy as np
import pytest

from src import train
from src.data import split_data


@pytest.fixture
def tmp_model_dir(tmp_path, monkeypatch):
    """Write models and metrics to a temp folder so the tests never overwrite model/."""
    monkeypatch.setattr(train, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(train, "MODEL_PATH", tmp_path / "wine_model.pkl")
    monkeypatch.setattr(train, "METRICS_PATH", tmp_path / "metrics.json")
    return tmp_path


def test_test_set_does_not_change_selection(tmp_model_dir, monkeypatch):
    """Run the full training pipeline twice: once normally, and once with every test row
    replaced by random numbers. If selection and tuning only look at the training set,
    the chosen model, its hyperparameters and all CV scores must be identical."""
    _, normal = train.fit_model()

    def split_with_garbage_test(X, y, test_size=0.25):
        X_train, X_test, y_train, y_test = split_data(X, y, test_size)
        garbage = np.random.default_rng(0).uniform(0, 5, X_test.shape)
        return X_train, garbage, y_train, y_test

    monkeypatch.setattr(train, "split_data", split_with_garbage_test)
    _, garbage = train.fit_model()

    assert garbage["selected_model"] == normal["selected_model"]
    assert garbage["selected_params"] == normal["selected_params"]
    assert garbage["model_comparison"] == normal["model_comparison"]
    # the test score is the only thing that should move
    assert garbage["test_accuracy"] < normal["test_accuracy"]


def test_metrics_file_written(tmp_model_dir):
    train.fit_model()
    m = json.loads((tmp_model_dir / "metrics.json").read_text())
    assert m["selected_model"] in m["model_comparison"]
    assert (tmp_model_dir / "wine_model.pkl").exists()


def test_logistic_regression_C_not_at_grid_edge():
    """If the best C were the smallest or largest value tried, the real optimum could be
    outside the grid and the grid should be widened."""
    X, y = train.load_data()
    X_train, _, y_train, _ = split_data(X, y)
    _, grid = train.candidates()["logistic_regression (tuned)"]
    _, params = train.fit_final("logistic_regression (tuned)", X_train, y_train)
    values = grid["clf__C"]
    assert params["C"] not in (min(values), max(values)), f"C={params['C']} is at the edge of {values}"
