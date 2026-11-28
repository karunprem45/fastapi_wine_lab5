# MLOps Lab 5: Serving a Wine Classifier with FastAPI

This lab serves a trained scikit-learn model as a REST API with [FastAPI](https://fastapi.tiangolo.com/) and [uvicorn](https://www.uvicorn.org/). It is based on the [FastAPI lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs) from the IE7374 MLOps course, with a different dataset, model and API.

## What I changed from the original lab

| | Original lab | This lab |
|---|---|---|
| Dataset | Iris (4 features, 150 flowers) | **UCI Wine** (13 chemical measurements, 178 wines, 3 cultivars) |
| Model | Decision Tree (`max_depth=3`) | **StandardScaler + Random Forest** (200 trees) in one sklearn `Pipeline` |
| Evaluation | none | Stratified split, 5-fold CV, test accuracy and macro F1 saved to `model/metrics.json` |
| Prediction output | class id only | class id, **cultivar name, confidence and per-class probabilities** |
| Endpoints | `/`, `/predict` | `/`, `/health`, **`/model/info`**, `/predict`, **`/predict/batch`** |
| Input validation | types only | Non-negative ranges, batch size 1–100, example request in the docs |
| Model loading | loaded from disk on every request | **loaded once at startup** with a FastAPI `lifespan` handler |
| File paths | relative to the current folder (`../model`) | resolved from the file location, so it runs from anywhere |
| Tests / CI | none | **7 pytest API tests**, GitHub Actions trains and tests on every push |
| Deployment | local only | **Dockerfile** |

## Results

| Metric | Value |
|---|---|
| 5-fold CV accuracy (train set) | 0.970 ± 0.015 |
| Held-out test accuracy (45 wines) | 1.000 |
| Held-out test macro F1 | 1.000 |
| Most important features | color_intensity, flavanoids, proline, alcohol, hue |

The Wine dataset is small and well separated, so a perfect test score is common. The cross-validation score is the more honest estimate.

## Project structure

```
fastapi_wine_lab5/
├── .github/workflows/ci.yml   # train + test on every push
├── model/
│   ├── wine_model.pkl         # trained pipeline
│   └── metrics.json           # CV and test metrics
├── src/
│   ├── data.py                # load Wine data, stratified split
│   ├── train.py               # train, evaluate, save model + metrics
│   ├── predict.py             # load model, predict with probabilities
│   └── main.py                # FastAPI app
├── tests/test_api.py          # endpoint tests with TestClient
├── Dockerfile
└── requirements.txt
```

## Running the lab

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.train                 # retrain and rewrite model/ + metrics.json
uvicorn src.main:app --reload       # serve at http://127.0.0.1:8000
pytest -v                           # run the API tests
```

Open http://127.0.0.1:8000/docs to try every endpoint from the browser.

### With Docker

```bash
docker build -t wine-api .
docker run -p 8000:8000 wine-api
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service name and docs link |
| GET | `/health` | Liveness check, reports whether the model is loaded |
| GET | `/model/info` | Feature names, class names and saved metrics |
| POST | `/predict` | Predict one wine |
| POST | `/predict/batch` | Predict up to 100 wines |

### Example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"alcohol":12.37,"malic_acid":0.94,"ash":1.36,"alcalinity_of_ash":10.6,
       "magnesium":88,"total_phenols":1.98,"flavanoids":0.57,
       "nonflavanoid_phenols":0.28,"proanthocyanins":0.42,"color_intensity":1.95,
       "hue":1.05,"od280_od315_of_diluted_wines":1.82,"proline":520}'
```

```json
{
  "class_id": 1,
  "cultivar": "cultivar_1",
  "confidence": 0.91,
  "probabilities": {"cultivar_0": 0.005, "cultivar_1": 0.91, "cultivar_2": 0.085}
}
```

Invalid input, such as a missing field, a negative measurement or an empty batch, returns **422 Unprocessable Entity** with details on which field failed.

## Tests

`tests/test_api.py` checks:
- `/health` reports the model as loaded
- `/model/info` returns all 13 features and a test accuracy of at least 0.9
- `/predict` returns the right cultivar for a known wine and probabilities that sum to 1
- `/predict/batch` gets one wine from each cultivar right
- missing fields, negative values and empty batches are rejected with 422
