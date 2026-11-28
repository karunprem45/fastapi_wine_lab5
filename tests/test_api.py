import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_wine

from src.data import FEATURE_NAMES
from src.main import app, state

SAMPLE = {
    "alcohol": 13.2, "malic_acid": 1.78, "ash": 2.14, "alcalinity_of_ash": 11.2,
    "magnesium": 100, "total_phenols": 2.65, "flavanoids": 2.76,
    "nonflavanoid_phenols": 0.26, "proanthocyanins": 1.28, "color_intensity": 4.38,
    "hue": 1.05, "od280_od315_of_diluted_wines": 3.4, "proline": 1050,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # `with` runs the lifespan, which loads the model
        yield c


# ---------- basic endpoints ----------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy", "model_loaded": True}


def test_model_info_reports_comparison(client):
    body = client.get("/model/info").json()
    assert body["features"] == FEATURE_NAMES
    assert len(body["classes"]) == 3
    assert body["test_accuracy"] >= 0.9

    comparison = body["model_comparison"]
    assert len(comparison) == 4
    assert "decision_tree (original lab)" in comparison
    best = max(comparison, key=lambda n: comparison[n]["cv_macro_f1_mean"])
    assert body["selected_model"] == best

    # the chosen hyperparameters must come from that model's grid
    grid = comparison[best]["grid"]
    assert body["selected_params"].keys() == grid.keys()
    for name, value in body["selected_params"].items():
        assert value in grid[name]


# ---------- predictions ----------

def test_predict_single(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["class_id"] == 0  # this sample is a real cultivar-0 wine
    assert body["cultivar"] == "cultivar_0"
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["out_of_range_features"] == []


def test_predict_batch_matches_true_labels(client):
    wine = load_wine()
    idx = [0, 60, 130]  # one wine from each cultivar
    wines = [dict(zip(FEATURE_NAMES, map(float, wine.data[i]))) for i in idx]
    r = client.post("/predict/batch", json={"wines": wines})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3
    assert [p["class_id"] for p in body["predictions"]] == [int(wine.target[i]) for i in idx]


def test_unusual_value_is_flagged_not_rejected(client):
    # 2500 is under the hard limit (4000) but above anything seen in training (~1680)
    r = client.post("/predict", json={**SAMPLE, "proline": 2500})
    assert r.status_code == 200
    assert r.json()["out_of_range_features"] == ["proline"]


# ---------- validation ----------

def test_missing_field_returns_422(client):
    bad = {k: v for k, v in SAMPLE.items() if k != "proline"}
    assert client.post("/predict", json=bad).status_code == 422


def test_negative_value_returns_422(client):
    assert client.post("/predict", json={**SAMPLE, "alcohol": -1}).status_code == 422


@pytest.mark.parametrize("field,value", [("proline", 999999), ("alcohol", 95), ("hue", 10)])
def test_value_above_limit_returns_422(client, field, value):
    assert client.post("/predict", json={**SAMPLE, field: value}).status_code == 422


def test_unknown_field_returns_422(client):
    assert client.post("/predict", json={**SAMPLE, "alcohl": 13}).status_code == 422


def test_empty_batch_returns_422(client):
    assert client.post("/predict/batch", json={"wines": []}).status_code == 422


def test_batch_over_100_returns_422(client):
    assert client.post("/predict/batch", json={"wines": [SAMPLE] * 101}).status_code == 422


# ---------- logging, errors, metrics ----------

def test_request_id_and_timing_headers(client):
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert float(r.headers["X-Process-Time-ms"]) >= 0

    r = client.get("/health")
    assert len(r.headers["X-Request-ID"]) == 12  # generated when the client sends none


class BrokenModel:
    def predict_proba(self, X):
        raise RuntimeError("secret internal path /opt/models/wine.pkl")


@pytest.fixture
def broken_model():
    """Swap in a model that always crashes, and put the real one back afterwards."""
    real = state["model"]
    state["model"] = BrokenModel()
    yield
    state["model"] = real


def test_internal_error_does_not_leak_details(client, broken_model):
    r = client.post("/predict", json=SAMPLE, headers={"X-Request-ID": "err1"})
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal server error", "request_id": "err1"}
    assert r.headers["X-Request-ID"] == "err1"
    assert "secret" not in r.text


def test_metrics_count_predictions(client):
    before = client.get("/metrics").json()
    client.post("/predict", json=SAMPLE)                         # normal cultivar 0 wine
    client.post("/predict", json={**SAMPLE, "proline": 2500})    # flagged as out of range
    client.post("/predict", json={**SAMPLE, "alcohol": -1})      # rejected, 422
    after = client.get("/metrics").json()

    assert after["requests_total"] == before["requests_total"] + 3
    assert after["predictions_by_class"]["cultivar_0"] == before["predictions_by_class"].get("cultivar_0", 0) + 2
    assert after["out_of_range_predictions"] == before["out_of_range_predictions"] + 1
    assert after["status_codes"]["422"] == before["status_codes"].get("422", 0) + 1
    assert after["errors_total"] == before["errors_total"]
    assert after["avg_latency_ms"] > 0


def test_metrics_count_errors(client, broken_model):
    before = client.get("/metrics").json()
    client.post("/predict", json=SAMPLE)
    after = client.get("/metrics").json()
    assert after["errors_total"] == before["errors_total"] + 1
    assert after["status_codes"]["500"] == before["status_codes"].get("500", 0) + 1
