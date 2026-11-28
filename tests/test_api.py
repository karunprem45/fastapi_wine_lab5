import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_wine

from src.data import FEATURE_NAMES
from src.main import app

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


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy", "model_loaded": True}


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["features"] == FEATURE_NAMES
    assert len(body["classes"]) == 3
    assert body["metrics"]["test_accuracy"] >= 0.9


def test_predict_single(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["class_id"] == 0  # this sample is a real cultivar-0 wine
    assert body["cultivar"] == "cultivar_0"
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_predict_batch_matches_true_labels(client):
    wine = load_wine()
    idx = [0, 60, 130]  # one wine from each cultivar
    wines = [dict(zip(FEATURE_NAMES, map(float, wine.data[i]))) for i in idx]
    r = client.post("/predict/batch", json={"wines": wines})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3
    assert [p["class_id"] for p in body["predictions"]] == [int(wine.target[i]) for i in idx]


def test_missing_field_returns_422(client):
    bad = {k: v for k, v in SAMPLE.items() if k != "proline"}
    assert client.post("/predict", json=bad).status_code == 422


def test_negative_value_returns_422(client):
    assert client.post("/predict", json={**SAMPLE, "alcohol": -1}).status_code == 422


def test_empty_batch_returns_422(client):
    assert client.post("/predict/batch", json={"wines": []}).status_code == 422
