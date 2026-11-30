# Lab 5: Wine classifier API with FastAPI

This lab builds on the course's [FastAPI lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs). The original serves an Iris decision tree through one endpoint. My version serves a wine cultivar classifier (UCI Wine: 178 wines, 13 chemical measurements, 3 cultivars). The model is chosen and tuned with nested cross-validation, and the repo is tested, containerized and checked in CI.

Full details and every screenshot: **[docs/DETAILS.md](docs/DETAILS.md)**

## What I changed

| | Original lab | This lab |
|---|---|---|
| Data | Iris from `sklearn.datasets` | `data/wine.csv`, checked before training (columns, missing values, labels, ranges, duplicates) |
| Model | Decision tree, depth 3 | Original tree as a baseline, plus tuned decision tree, logistic regression and random forest |
| Selection | none | Nested CV on the training set only; the test set is used once, after the choice |
| API | `/`, `/predict` | `/health`, `/model/info`, `/metrics`, `/predict` (with probabilities), `/predict/batch` |
| Robustness | none | Input limits, unusual values flagged, safe 500 errors, request logging with ids |
| Tests | none | 28 pytest tests (API, data checks, model selection) |
| Deployment | local only | Dockerfile with health check; GitHub Actions trains, tests, builds and smoke-tests the image |

## How the model is picked

The 45-wine test set is split off first. On the remaining 133 wines, an outer 5x5-fold CV scores each model type. Inside each outer fold, a 3-fold grid search tunes the hyperparameters on log loss, so the API's probabilities are well calibrated. The best mean macro F1 wins, and the test set is only used after that, once.

| Model | CV accuracy | CV macro F1 | CV log loss |
|---|---|---|---|
| Decision tree (original lab) | 0.911 ± 0.036 | 0.914 ± 0.036 | 2.997 |
| Decision tree (tuned) | 0.894 ± 0.046 | 0.897 ± 0.046 | 1.710 |
| **Logistic regression, C = 10 (selected)** | **0.971 ± 0.022** | **0.972 ± 0.021** | **0.063** |
| Random forest (tuned) | 0.970 ± 0.026 | 0.971 ± 0.026 | 0.154 |

Logistic regression and the random forest tie on accuracy, but logistic regression's probabilities are much better (log loss 0.063 vs 0.154). It also holds up better when noise is added to the inputs.

**Test set (used once):** accuracy 0.978, macro F1 0.977, log loss 0.052. One cultivar 2 wine was called cultivar 1, in line with the CV estimate.

`tests/test_train.py` proves the test set can't affect the choice: it reruns training with every test row replaced by random numbers, and the chosen model, its settings and all CV scores stay identical.

![Model comparison](assets/02_model_comparison.png)

## Screenshots

| Prediction with probabilities | Bad input rejected (422) |
|---|---|
| ![Single prediction](assets/04_predict_single.png) | ![Validation error](assets/07_validation_error.png) |

| Tests: 28 passed | CI: train, test, Docker |
|---|---|
| ![pytest](assets/10_pytest.png) | ![GitHub Actions](assets/12_github_actions.png) |

More screenshots, including the batch prediction, out-of-range flag, `/metrics`, request logs, data checks and Docker, are in [docs/DETAILS.md](docs/DETAILS.md).

## How to run

From the project root:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train              # check data, compare models, save the best
uvicorn src.main:app --reload    # http://127.0.0.1:8000/docs
pytest -v
```

With Docker:

```bash
docker build -t wine-api . && docker run -d -p 8000:8000 wine-api
./scripts/smoke_test.sh http://localhost:8000
```

## What I learned

- **Pick the model with CV, then touch the test set once.** In Lab 3 I picked by test RMSE, and the feedback was to use CV so the test set stays held out. Here nested CV picks both the model and its settings, and a test proves the test set has no effect on the choice.
- **Tuning needs its own CV loop.** If I tuned and scored on the same folds, the scores would look better than they really are.
- **The metric you tune on matters.** Tuning on F1 gave a model that was 98.5% accurate but only 64% confident. Tuning on log loss kept the accuracy and raised confidence to about 96%.
- **Check data before training.** A broken CSV now fails training, the Docker build and CI, instead of quietly producing a worse model.
- **Tests should stand alone.** One of my tests only passed because another ran first. A fixture fixed it, and now every test passes on its own.
