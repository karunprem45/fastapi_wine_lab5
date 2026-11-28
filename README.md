# Lab 5: Wine classifier API with FastAPI

For this lab I took the FastAPI lab from the course repo ([API_Labs/FastAPI_Labs](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs)) and changed the dataset, the model selection, most of the API, and how it is tested and deployed.

The original lab trains a decision tree on Iris and serves it with one `/predict` endpoint. Mine uses the UCI Wine dataset (178 wines, 13 chemical measurements, 3 grape cultivars), loaded from a CSV and checked before training. It compares three models and serves the best one through six endpoints. It also has input limits, request logging, a metrics endpoint, 25 tests, and a Docker image that CI builds and smoke-tests on every push.

## Changes from the original lab

| | Original | Mine |
|---|---|---|
| Data | Iris from `sklearn.datasets` | Wine from `data/wine.csv`, 13 features, stratified 75/25 split |
| Data checks | none | columns, empty cells, non-numbers, labels, value limits, duplicates and class sizes are checked before training, and training stops if anything fails |
| Model | Decision tree, depth 3 | Compares decision tree, logistic regression and random forest with 10x repeated 5-fold CV, then keeps the best |
| Evaluation | none | CV accuracy and macro F1, test accuracy, confusion matrix, and a noise test, all saved to `model/metrics.json` |
| `/predict` output | class number | class, cultivar name, confidence, probability per class, and a list of inputs outside the training range |
| Other endpoints | `/` | `/health`, `/model/info`, `/metrics`, `/predict/batch` (1 to 100 wines) |
| Validation | type checks | every feature has a lower limit (0) and a realistic upper limit, and unknown field names are rejected |
| Errors | `str(e)` returned to the client | real error logged on the server, client gets a generic message plus a request id |
| Logging | none | one log line per request with method, path, status, latency and request id |
| Model loading | read from disk on every request | read once at startup (FastAPI `lifespan`) |
| Tests | none | 25 pytest tests (17 API, 8 data), each one passes on its own |
| CI | none | GitHub Actions: train, run tests, build the Docker image, start it, smoke-test it |
| Docker | none | non-root user, built-in health check |

## Data

`data/wine.csv` holds 178 real chemical analyses of wines from three grape cultivars grown in the same region of Italy (Forina et al., [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/109/wine)). There is one row per wine: the 13 measurements and the cultivar label (0, 1 or 2). Class sizes are 59, 71 and 48.

Before training, `src/data.py` checks the file:

- the columns are exactly the 13 features plus `cultivar`, in that order
- no empty cells and no text where a number should be
- every label is 0, 1 or 2
- every measurement is between 0 and the same upper limits the API uses
- no duplicate rows
- each class has at least 20 rows

If anything fails, training stops with exit code 1 and lists every problem with its line number. The Docker build runs training, so a bad CSV also fails the image build and CI. `data/wine_broken_example.csv` is a copy with four mistakes added, so you can see this happen:

![Data checks](assets/01_data_checks.png)

## Model comparison

I expected the random forest to win, so I kept the original lab's decision tree as a baseline and added logistic regression as a simpler option. Each model gets the same scaler and is scored with 10x repeated 5-fold CV on the training set (50 fits per model). That way the result doesn't depend on one lucky split.

**The model is picked by CV score only.** The test set (45 wines) is split off first and isn't used until the model has been chosen. Then it is used once to report the final numbers. The scaler sits inside the pipeline, so every CV fold fits its own scaler on its own training part and nothing leaks from the validation folds.

| Model | CV accuracy | CV macro F1 |
|---|---|---|
| Decision tree, depth 3 (original lab) | 0.908 ± 0.050 | 0.910 ± 0.049 |
| **Logistic regression (selected)** | **0.980 ± 0.025** | **0.980 ± 0.025** |
| Random forest, 200 trees | 0.977 ± 0.025 | 0.977 ± 0.025 |

Logistic regression and the random forest are basically tied: the 0.003 gap is much smaller than the ±0.025 spread. The script still picks the higher mean, so the API serves logistic regression. A simpler model that's just as accurate is easier to explain and faster to run, so I'm fine with that. The decision tree from the original lab is clearly worse, about 7 points lower and twice as variable.

On the held-out test set (45 wines), the selected model gets every wine right: accuracy 1.0, confusion matrix `[[15,0,0],[0,18,0],[0,0,12]]`. Wine is an easy dataset, so a perfect score on 45 samples doesn't mean much. That's why I added a noise test.

**Noise test.** I add Gaussian noise to the test features, with standard deviation equal to k times each feature's own standard deviation, and average the accuracy over 20 noise draws:

| Model | k = 0 | k = 0.25 | k = 0.5 | k = 1.0 |
|---|---|---|---|---|
| Decision tree (original lab) | 0.956 | 0.913 | 0.816 | 0.678 |
| Logistic regression | 1.000 | 0.982 | 0.941 | 0.852 |
| Random forest | 1.000 | 0.973 | 0.937 | 0.823 |

Without noise the test set is too easy to separate the models, but with noise the differences show. Logistic regression holds up best, and the decision tree loses about 28 points at k = 1. The noise test is only a report. It runs after the model has been picked, and it doesn't change what gets saved. It does agree with the CV result, though, which is reassuring.

![Model comparison](assets/02_model_comparison.png)

## Screenshots

**Swagger docs** at `/docs`:

![Swagger docs](assets/03_docs_overview.png)

**Single prediction.** Row 59 of the dataset is a cultivar 1 wine. The model predicts it with 0.999 confidence, and `out_of_range_features` is empty because every value is normal.

![Single prediction](assets/04_predict_single.png)

**Batch prediction** with one wine from each cultivar (rows 0, 59 and 130). All three are correct. The cultivar 2 wine is the least certain (0.64), and most of the remaining probability goes to cultivar 1.

![Batch prediction](assets/05_predict_batch.png)

**Unusual input gets flagged, not rejected.** A proline value of 2500 is physically possible, so it passes validation. But it's above anything in the training data (max about 1680), so the API still predicts and lists `proline` under `out_of_range_features`. That way the caller knows the prediction is less reliable.

![Out of range flag](assets/06_out_of_range_flag.png)

**Validation.** This request has a misspelled field (`alcohl`) and a proline of 999999. It is rejected with 422, and the response lists every problem: the missing `alcohol`, proline over the 4000 limit, and the unknown field.

![Validation error](assets/07_validation_error.png)

**`/metrics`** counts requests, status codes, average latency, predictions per class and out-of-range inputs since startup. Every response also carries `x-request-id` and `x-process-time-ms` headers.

![Metrics](assets/08_metrics.png)

**Server log.** One line per request, and the request id matches the response header. If an endpoint crashes, the full traceback goes to this log under the same id, and the client only sees `{"detail": "Internal server error", "request_id": "..."}`.

![Request logs](assets/09_request_logs.png)

**Tests.** All 25 pass, and each one also passes when run alone, so no test depends on another having run first:

![pytest](assets/10_pytest.png)

**Docker.** A fresh build with no cache, then a run, a smoke test, and `docker ps` showing the container's health check as healthy:

![Docker](assets/11_docker.png)

**GitHub Actions.** The second job builds the same image and runs the same smoke test against it:

![GitHub Actions](assets/12_github_actions.png)

## Project layout

```
fastapi_wine_lab5/
├── .github/workflows/ci.yml   train + test, then docker build + smoke test
├── assets/                    screenshots
├── data/
│   ├── wine.csv               the dataset
│   └── wine_broken_example.csv   same data with 4 mistakes, to show the checks
├── model/
│   ├── wine_model.pkl         selected pipeline (scaler + model)
│   └── metrics.json           comparison, test results, noise test, training feature ranges
├── scripts/smoke_test.sh      calls a running server and fails on any bad response
├── src/
│   ├── data.py                load CSV, data checks, split, input limits
│   ├── train.py               compare models, pick best, evaluate, save
│   ├── predict.py             load model, predict, flag out-of-range inputs
│   └── main.py                FastAPI app, logging middleware, metrics
├── tests/
│   ├── test_api.py            endpoint tests
│   └── test_data.py           data check tests
├── Dockerfile
└── requirements.txt
```

## How to run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.train              # checks data, compares models, saves the best to model/
python -m src.train --data data/wine_broken_example.csv   # see the data checks fail
uvicorn src.main:app --reload    # http://127.0.0.1:8000/docs
pytest -v
```

Run every command from the project root, not from inside `src/`.

With Docker:

```bash
docker build -t wine-api .
docker run -d -p 8000:8000 --name wine-api wine-api
./scripts/smoke_test.sh http://localhost:8000
```

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/` | name of the service and a link to the docs |
| GET | `/health` | says whether the model is loaded (used by the Docker health check) |
| GET | `/model/info` | selected model, comparison table, test results, noise test |
| GET | `/metrics` | request and prediction counts since startup |
| POST | `/predict` | one wine |
| POST | `/predict/batch` | list of 1 to 100 wines |

Input limits (upper bound for each feature; all must be ≥ 0):

| alcohol | malic_acid | ash | alcalinity_of_ash | magnesium | total_phenols | flavanoids |
|---|---|---|---|---|---|---|
| 20 | 10 | 6 | 60 | 300 | 8 | 10 |

| nonflavanoid_phenols | proanthocyanins | color_intensity | hue | od280_od315 | proline |
|---|---|---|---|---|---|
| 2 | 7 | 25 | 3 | 6 | 4000 |

These are about 1.5 to 2.5 times the largest value in the dataset. A value above the limit is almost certainly a typo or a unit mix-up, so it's rejected. A value inside the limit but outside the training range is allowed but flagged.

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"alcohol":12.37,"malic_acid":0.94,"ash":1.36,"alcalinity_of_ash":10.6,
       "magnesium":88,"total_phenols":1.98,"flavanoids":0.57,
       "nonflavanoid_phenols":0.28,"proanthocyanins":0.42,"color_intensity":1.95,
       "hue":1.05,"od280_od315_of_diluted_wines":1.82,"proline":520}'
```

```json
{"class_id": 1, "cultivar": "cultivar_1", "confidence": 0.999,
 "probabilities": {"cultivar_0": 0.0003, "cultivar_1": 0.999, "cultivar_2": 0.0007},
 "out_of_range_features": []}
```

## What the tests check

API (`tests/test_api.py`):

- `/health` reports the model as loaded
- `/model/info` has all three models in the comparison, and the selected one really has the best CV F1
- `/predict` gets a known cultivar 0 wine right, its probabilities add up to 1, and nothing is flagged
- `/predict/batch` gets one wine from each cultivar right
- a proline of 2500 returns 200 with `proline` flagged
- a missing field, a negative value, values over the limit (3 cases), an unknown field, an empty batch and a batch of 101 each return 422
- request id and timing headers are set, and a request id sent by the client is echoed back
- a forced crash inside the model returns a generic 500 with the request id, and the internal error text does not appear in the response
- `/metrics` counts go up correctly after normal predictions, flagged predictions, 422s and crashes

Data (`tests/test_data.py`):

- the real CSV passes and has 178 rows and 13 features
- a misspelled column, an empty cell, a text value, a label of 3, out-of-range values, a duplicate row and a class with only 5 rows are each caught
- when there are several problems, all of them are reported, not just the first

## What I learned

- **Pick the model with CV, then touch the test set once.** In Lab 3 I picked the champion by test RMSE, and the feedback was to use CV RMSE so the test set stays truly held out. Here selection only looks at CV scores on the training set. The test set is opened after the choice is made, so the reported test numbers are an honest estimate.
- **The model I expected to win didn't.** I assumed the random forest would beat logistic regression. Over 50 CV fits they're tied within noise, and logistic regression holds up slightly better when noise is added. I let the selection rule decide instead of my expectation.
- **A perfect test score can hide differences.** All three models look fine on clean test data, but adding noise showed that the original decision tree breaks down much faster.
- **Check the data before training, not after.** Putting the checks in front of training means a broken CSV fails the Docker build and CI, instead of quietly producing a worse model.
- **Reject vs. flag.** Some inputs are impossible (negative magnesium), so the API rejects them. Others are just unusual (very high proline), so the API answers but warns. Getting that split right was more useful than adding more validation rules.
- **Tests should stand alone.** My first metrics test only passed because another test had run before it. Using a fixture for the broken model fixed that, and now every test passes on its own.

## Limitations

- `/metrics` is kept in memory, so it resets on restart and isn't shared between workers. A real deployment would export to Prometheus or similar.
- The input limits are my own estimates from the dataset, not from a wine chemistry reference.
- The model was trained on 133 wines from one region of Italy, so the out-of-range flag matters for wines from anywhere else.
