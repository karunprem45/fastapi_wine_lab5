# Lab 5: Wine classifier API with FastAPI

For this lab I took the FastAPI lab from the course repo ([API_Labs/FastAPI_Labs](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs)) and changed the dataset, the model selection, most of the API, and how it is tested and deployed.

The original lab trains a decision tree on Iris and serves it with one `/predict` endpoint. Mine uses the UCI Wine dataset (178 wines, 13 chemical measurements, 3 grape cultivars), loaded from a CSV and checked before training. It compares four models with nested cross-validation and tuned hyperparameters, and serves the best one through six endpoints. It also has input limits, request logging, a metrics endpoint, 28 tests, and a Docker image that CI builds and smoke-tests on every push.

## Changes from the original lab

| | Original | Mine |
|---|---|---|
| Data | Iris from `sklearn.datasets` | Wine from `data/wine.csv`, 13 features, stratified 75/25 split |
| Data checks | none | columns, empty cells, non-numbers, labels, value limits, duplicates and class sizes are checked before training, and training stops if anything fails |
| Model | Decision tree, depth 3 | Original tree as a baseline plus a tuned decision tree, logistic regression and random forest. Nested CV with grid search picks the model type and its settings, using the training set only |
| Evaluation | none | CV accuracy, macro F1 and log loss; test accuracy, F1, log loss, confidence and confusion matrix; noise test. All saved to `model/metrics.json` |
| `/predict` output | class number | class, cultivar name, confidence, probability per class, and a list of inputs outside the training range |
| Other endpoints | `/` | `/health`, `/model/info`, `/metrics`, `/predict/batch` (1 to 100 wines) |
| Validation | type checks | every feature has a lower limit (0) and a realistic upper limit, and unknown field names are rejected |
| Errors | `str(e)` returned to the client | real error logged on the server, client gets a generic message plus a request id |
| Logging | none | one log line per request with method, path, status, latency and request id |
| Model loading | read from disk on every request | read once at startup (FastAPI `lifespan`) |
| Tests | none | 28 pytest tests (17 API, 8 data, 3 training), each one passes on its own |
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

I compare four candidates. The first is the exact model from the original lab (a depth-3 decision tree, untuned), kept as a baseline. The other three are a decision tree, logistic regression and a random forest, each with a small hyperparameter grid:

| Model | Grid searched |
|---|---|
| Decision tree (original lab) | max_depth = 3, fixed |
| Decision tree (tuned) | max_depth ∈ {2, 3, 5, None}, min_samples_leaf ∈ {1, 5} |
| Logistic regression (tuned) | C ∈ {0.01, 0.1, 1, 10, 100, 1000} |
| Random forest (tuned), 100 trees | max_depth ∈ {4, None}, max_features ∈ {sqrt, 0.5} |

**How the model is picked: nested CV on the training set only.** The test set (45 wines) is split off first and isn't touched until a model has been picked and tuned.

- **Outer loop:** 5-fold CV repeated 5 times (25 folds) scores each model type.
- **Inner loop:** inside each outer fold, a 3-fold grid search picks the hyperparameters using only that fold's training part. The tuning never sees the data it's scored on, so the outer scores aren't inflated by tuning.
- The model type with the best mean outer macro F1 wins. Its final hyperparameters come from a 5-fold grid search on the full training set, and the test set is then used once to report the final numbers.
- The scaler sits inside the pipeline, so every fold fits its own scaler on its own training part and nothing leaks.

**The grid search is tuned on log loss, not on F1.** The API returns probabilities, and log loss is the score that punishes both wrong answers and badly calibrated confidence. My first version tuned on F1. Logistic regression then chose C = 0.01, which in CV on the training set was 98.5% accurate but only 64% confident on average. The probabilities the API returned were too soft to be useful. Switching the tuning score to log loss fixed that, and only training-set CV was used to spot the problem and make the change.

| Model | CV accuracy | CV macro F1 | CV log loss |
|---|---|---|---|
| Decision tree (original lab) | 0.911 ± 0.036 | 0.914 ± 0.036 | 2.997 ± 1.210 |
| Decision tree (tuned) | 0.894 ± 0.046 | 0.897 ± 0.046 | 1.710 ± 1.135 |
| **Logistic regression (tuned, selected)** | **0.971 ± 0.022** | **0.972 ± 0.021** | **0.063 ± 0.044** |
| Random forest (tuned) | 0.970 ± 0.026 | 0.971 ± 0.026 | 0.154 ± 0.035 |

On accuracy and F1, logistic regression and the random forest are tied, since the 0.001 gap is far inside the ±0.02 spread. On log loss, logistic regression is clearly better (0.063 vs 0.154): its probabilities are much more trustworthy. The final setting is **C = 10**, which sits in the middle of the grid, not at an edge. It was also the most common pick across the 25 outer folds (17 of 25), so the tuning is stable.

Both decision trees have a huge log loss because a single tree gives hard 0/1 probabilities and pays heavily when it's wrong. The "tuned" tree is slightly worse than the original: tuning on log loss pushes it towards very shallow trees, which are less confidently wrong but also less accurate.

**Test set (used once):** accuracy 0.978, macro F1 0.977, log loss 0.052, mean confidence 0.965, confusion matrix `[[15,0,0],[0,18,0],[0,1,11]]`. One cultivar 2 wine is called cultivar 1. That's in line with the CV estimate of about 97%.

**Noise test.** I add Gaussian noise to the test features, with standard deviation equal to k times each feature's own standard deviation, and average the accuracy over 20 noise draws:

| Model | k = 0 | k = 0.25 | k = 0.5 | k = 1.0 |
|---|---|---|---|---|
| Decision tree (original lab) | 0.956 | 0.913 | 0.816 | 0.678 |
| Decision tree (tuned) | 0.867 | 0.826 | 0.738 | 0.636 |
| Logistic regression (tuned) | 0.978 | 0.968 | 0.940 | 0.841 |
| Random forest (tuned) | 1.000 | 0.970 | 0.912 | 0.777 |

The random forest happens to get all 45 clean test wines right, but it falls off faster than logistic regression as noise grows. The noise test is only a report: it runs after the model is picked and doesn't change what gets saved.

![Model comparison](assets/02_model_comparison.png)

## Screenshots

**Swagger docs** at `/docs`:

![Swagger docs](assets/03_docs_overview.png)

**Single prediction.** Row 59 of the dataset is a cultivar 1 wine, and the model is fully confident about it (1.0 after rounding to 4 decimals), and `out_of_range_features` is empty because every value is normal.

![Single prediction](assets/04_predict_single.png)

**Batch prediction** with one wine from each cultivar (rows 0, 59 and 130). All three are correct. The cultivar 2 wine is the least certain (0.63), and most of the remaining probability goes to cultivar 1. That fits the test set, where the one mistake was also a cultivar 2 wine called cultivar 1.

![Batch prediction](assets/05_predict_batch.png)

**Unusual input gets flagged, not rejected.** A proline value of 2500 is physically possible, so it passes validation. But it's above anything in the training data (max about 1680), so the API still predicts and lists `proline` under `out_of_range_features`. That way the caller knows the prediction is less reliable.

![Out of range flag](assets/06_out_of_range_flag.png)

**Validation.** This request has a misspelled field (`alcohl`) and a proline of 999999. It is rejected with 422, and the response lists every problem: the missing `alcohol`, proline over the 4000 limit, and the unknown field.

![Validation error](assets/07_validation_error.png)

**`/metrics`** counts requests, status codes, average latency, predictions per class and out-of-range inputs since startup. Every response also carries `x-request-id` and `x-process-time-ms` headers.

![Metrics](assets/08_metrics.png)

**Server log.** One line per request, and the request id matches the response header. If an endpoint crashes, the full traceback goes to this log under the same id, and the client only sees `{"detail": "Internal server error", "request_id": "..."}`.

![Request logs](assets/09_request_logs.png)

**Tests.** All 28 pass, and each one also passes when run alone, so no test depends on another having run first:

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
│   ├── train.py               nested CV + grid search, pick best, evaluate, save
│   ├── predict.py             load model, predict, flag out-of-range inputs
│   └── main.py                FastAPI app, logging middleware, metrics
├── tests/
│   ├── test_api.py            endpoint tests
│   ├── test_data.py           data check tests
│   └── test_train.py          model selection tests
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
| GET | `/model/info` | selected model and its hyperparameters, comparison table, test results, noise test |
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
{"class_id": 1, "cultivar": "cultivar_1", "confidence": 1.0,
 "probabilities": {"cultivar_0": 0.0, "cultivar_1": 1.0, "cultivar_2": 0.0},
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

Training (`tests/test_train.py`):

- **the test set can't affect the choice.** The full training pipeline runs twice, once normally and once with every test row replaced by random numbers. The chosen model, its hyperparameters and every CV score come out identical, and only the test score changes. This is the check that selection really is CV-only.
- the metrics file and model are written (to a temp folder, so tests never overwrite `model/`)
- logistic regression's chosen C is not at either end of its grid, which would be a sign the grid is too narrow

## What I learned

- **Pick the model with CV, then touch the test set once.** In Lab 3 I picked the champion by test RMSE, and the feedback was to use CV RMSE so the test set stays truly held out. Here both the model type and its hyperparameters are chosen by nested CV on the training set. A test in `tests/test_train.py` proves that replacing the test rows with random numbers doesn't change the choice.
- **Tuning needs its own CV loop.** If I tuned hyperparameters and scored the model on the same folds, the scores would look better than they really are. Nested CV keeps the tuning inside each outer fold, so the outer score is fair.
- **The metric you tune on matters.** Tuning on F1 gave a model that was right 98.5% of the time but only 64% confident. Because the API returns probabilities, I switched to log loss, and confidence went up to about 96% with the same accuracy.
- **Watch the edges of the grid.** When the best value is the smallest or largest one tried, the real best might be outside the grid. I widened the C grid until the pick landed in the middle, and added a test for it.
- **The model I expected to win didn't.** I assumed the random forest would win. It ties logistic regression on accuracy, but its probabilities are worse and it drops off faster under noise.
- **Check the data before training, not after.** Putting the checks in front of training means a broken CSV fails the Docker build and CI, instead of quietly producing a worse model.
- **Reject vs. flag.** Some inputs are impossible (negative magnesium), so the API rejects them. Others are just unusual (very high proline), so the API answers but warns. Getting that split right was more useful than adding more validation rules.
- **Tests should stand alone.** My first metrics test only passed because another test had run before it. Using a fixture for the broken model fixed that, and now every test passes on its own.

## Limitations

- `/metrics` is kept in memory, so it resets on restart and isn't shared between workers. A real deployment would export to Prometheus or similar.
- The input limits are my own estimates from the dataset, not from a wine chemistry reference.
- The model was trained on 133 wines from one region of Italy, so the out-of-range flag matters for wines from anywhere else.
