# Lab 5: Wine classifier API with FastAPI

For this lab I took the FastAPI lab from the course repo ([API_Labs/FastAPI_Labs](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs)) and changed the dataset, the model and most of the API.

The original lab trains a decision tree on Iris and serves it with one `/predict` endpoint. Mine trains a random forest on the UCI Wine dataset (178 wines, 13 chemical measurements, 3 grape cultivars) and serves it with five endpoints.

## Changes from the original lab

| | Original | Mine |
|---|---|---|
| Data | Iris, 4 features | Wine, 13 features, stratified 75/25 split |
| Model | Decision tree, depth 3 | StandardScaler + random forest (200 trees, depth 6) in one sklearn Pipeline |
| Evaluation | none | 5-fold CV on the training set, accuracy and macro F1 on the test set, saved to `model/metrics.json` |
| `/predict` output | class number | class number, cultivar name, confidence, probability for each class |
| Other endpoints | `/` | `/health`, `/model/info`, `/predict/batch` (up to 100 wines) |
| Validation | type checks | measurements must be ≥ 0, batch must have 1 to 100 wines |
| Model loading | read from disk on every request | read once when the server starts (FastAPI `lifespan`) |
| Paths | `../model/...`, only works from inside `src/` | built from the file location, works from the project root |
| Tests | none | 7 pytest tests with FastAPI's `TestClient` |
| CI / deploy | none | GitHub Actions retrains and runs the tests on every push, plus a Dockerfile |

I put the scaler inside the pipeline so the API can't send unscaled data to the model by mistake. Loading the model once at startup also means a request doesn't pay for a disk read.

## Results

| Metric | Value |
|---|---|
| 5-fold CV accuracy (training set) | 0.970 ± 0.015 |
| Test accuracy (45 wines) | 1.000 |
| Test macro F1 | 1.000 |
| Top features | color_intensity, flavanoids, proline, alcohol, hue |

Wine is a small and easy dataset, so 100% on 45 test samples isn't surprising. I'd trust the 97% CV number more.

## Screenshots

**Swagger docs** at `/docs` with all five endpoints:

![Swagger docs](assets/01_docs_overview.png)

**Single prediction.** This wine is row 59 of the dataset, a cultivar 1 wine. The model gets it right with 0.91 confidence.

![Single prediction](assets/02_predict_single.png)

**Batch prediction** with one wine from each cultivar. All three come back correct. The cultivar 2 wine is the least certain (0.71), and most of the remaining probability goes to cultivar 1.

![Batch prediction](assets/03_predict_batch.png)

**Model info** returns the features, class names and the metrics saved during training:

![Model info](assets/04_model_info.png)

**Validation.** A negative alcohol value and a missing `proline` field both get rejected with a 422 error before anything reaches the model:

![Validation error](assets/05_validation_error.png)

**Tests** passing locally:

![pytest](assets/06_pytest.png)

**GitHub Actions** run on push:

![GitHub Actions](assets/07_github_actions.png)

## Project layout

```
fastapi_wine_lab5/
├── .github/workflows/ci.yml   train + test on push
├── assets/                    screenshots
├── model/
│   ├── wine_model.pkl
│   └── metrics.json
├── src/
│   ├── data.py                load data, stratified split
│   ├── train.py               train, evaluate, save
│   ├── predict.py             load model, predict with probabilities
│   └── main.py                FastAPI app
├── tests/test_api.py
├── Dockerfile
└── requirements.txt
```

## How to run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.train              # retrains and overwrites model/
uvicorn src.main:app --reload    # http://127.0.0.1:8000/docs
pytest -v
```

Run every command from the project root, not from inside `src/`.

With Docker:

```bash
docker build -t wine-api .
docker run -p 8000:8000 wine-api
```

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/` | name of the service and a link to the docs |
| GET | `/health` | says whether the model is loaded |
| GET | `/model/info` | feature names, class names, saved metrics |
| POST | `/predict` | one wine |
| POST | `/predict/batch` | list of 1 to 100 wines |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"alcohol":12.37,"malic_acid":0.94,"ash":1.36,"alcalinity_of_ash":10.6,
       "magnesium":88,"total_phenols":1.98,"flavanoids":0.57,
       "nonflavanoid_phenols":0.28,"proanthocyanins":0.42,"color_intensity":1.95,
       "hue":1.05,"od280_od315_of_diluted_wines":1.82,"proline":520}'
```

Response:

```json
{"class_id": 1, "cultivar": "cultivar_1", "confidence": 0.91,
 "probabilities": {"cultivar_0": 0.005, "cultivar_1": 0.91, "cultivar_2": 0.085}}
```

## What the tests check

- `/health` reports the model as loaded
- `/model/info` lists all 13 features, and the saved test accuracy is at least 0.9
- `/predict` gets a known cultivar 0 wine right, and its probabilities add up to 1
- `/predict/batch` gets one wine from each cultivar right
- a missing field, a negative value and an empty batch each return 422
