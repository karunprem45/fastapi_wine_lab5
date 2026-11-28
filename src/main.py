"""FastAPI service that serves the Wine cultivar classifier."""
import logging
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.data import CLASS_NAMES, FEATURE_LIMITS as L, FEATURE_NAMES
from src.predict import load_metrics, load_model, predict_with_proba

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("wine_api")

state = {}


def new_stats():
    return {
        "started_at": time.time(),
        "requests_total": 0,
        "errors_total": 0,
        "status_codes": Counter(),
        "latency_ms_total": 0.0,
        "predictions_by_class": Counter(),
        "out_of_range_predictions": 0,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup instead of on every request."""
    state["model"] = load_model()
    state["metrics"] = load_metrics()
    state["stats"] = new_stats()
    log.info("model loaded: %s", state["metrics"].get("selected_model", "unknown"))
    yield
    state.clear()


app = FastAPI(
    title="Wine Cultivar Classifier API",
    description="Predicts which of three cultivars a wine came from, using 13 chemical measurements.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Give every request an id, time it, log it, and count it for /metrics.

    If an endpoint crashes, the real error is logged on the server but the client only
    gets a generic message and the request id, so internal details never leak.
    """
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error id=%s", request_id)
        response = JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": request_id},
        )
    ms = (time.perf_counter() - start) * 1000

    stats = state.get("stats")
    if stats is not None and request.url.path != "/metrics":
        stats["requests_total"] += 1
        stats["status_codes"][str(response.status_code)] += 1
        stats["latency_ms_total"] += ms
        if response.status_code >= 500:
            stats["errors_total"] += 1

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    log.info("%s %s %s %.2fms id=%s", request.method, request.url.path,
             response.status_code, ms, request_id)
    return response


class WineFeatures(BaseModel):
    """Chemical analysis of one wine. Each value must be between 0 and a realistic upper limit."""

    alcohol: float = Field(..., ge=0, le=L["alcohol"], description="% by volume")
    malic_acid: float = Field(..., ge=0, le=L["malic_acid"], description="g/L")
    ash: float = Field(..., ge=0, le=L["ash"], description="g/L")
    alcalinity_of_ash: float = Field(..., ge=0, le=L["alcalinity_of_ash"])
    magnesium: float = Field(..., ge=0, le=L["magnesium"], description="mg/L")
    total_phenols: float = Field(..., ge=0, le=L["total_phenols"])
    flavanoids: float = Field(..., ge=0, le=L["flavanoids"])
    nonflavanoid_phenols: float = Field(..., ge=0, le=L["nonflavanoid_phenols"])
    proanthocyanins: float = Field(..., ge=0, le=L["proanthocyanins"])
    color_intensity: float = Field(..., ge=0, le=L["color_intensity"])
    hue: float = Field(..., ge=0, le=L["hue"])
    od280_od315_of_diluted_wines: float = Field(..., ge=0, le=L["od280_od315_of_diluted_wines"])
    proline: float = Field(..., ge=0, le=L["proline"], description="mg/L")

    model_config = {
        "extra": "forbid",  # a misspelled field name is an error, not silently ignored
        "json_schema_extra": {
            "example": {
                "alcohol": 13.2,
                "malic_acid": 1.78,
                "ash": 2.14,
                "alcalinity_of_ash": 11.2,
                "magnesium": 100,
                "total_phenols": 2.65,
                "flavanoids": 2.76,
                "nonflavanoid_phenols": 0.26,
                "proanthocyanins": 1.28,
                "color_intensity": 4.38,
                "hue": 1.05,
                "od280_od315_of_diluted_wines": 3.4,
                "proline": 1050,
            }
        },
    }

    def to_row(self) -> List[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]


class WinePrediction(BaseModel):
    class_id: int
    cultivar: str
    confidence: float
    probabilities: Dict[str, float]
    out_of_range_features: List[str] = Field(
        description="Features outside the range seen in training. Empty means the input looks normal."
    )


class BatchRequest(BaseModel):
    wines: List[WineFeatures] = Field(..., min_length=1, max_length=100)


class BatchResponse(BaseModel):
    count: int
    predictions: List[WinePrediction]


def run_model(rows):
    preds = predict_with_proba(state["model"], rows, state["metrics"].get("feature_ranges"))
    stats = state["stats"]
    for p in preds:
        stats["predictions_by_class"][p["cultivar"]] += 1
        if p["out_of_range_features"]:
            stats["out_of_range_predictions"] += 1
    return preds


@app.get("/", status_code=status.HTTP_200_OK)
async def root():
    return {"service": "wine-cultivar-classifier", "docs": "/docs"}


@app.get("/health", status_code=status.HTTP_200_OK)
async def health():
    return {"status": "healthy", "model_loaded": "model" in state}


@app.get("/model/info")
async def model_info():
    """Selected model, how it was chosen, input features, classes and saved evaluation results."""
    m = state.get("metrics", {})
    return {
        "selected_model": m.get("selected_model"),
        "selected_params": m.get("selected_params"),
        "selection_rule": m.get("selection_rule"),
        "features": FEATURE_NAMES,
        "classes": CLASS_NAMES,
        "model_comparison": m.get("model_comparison"),
        "test_accuracy": m.get("test_accuracy"),
        "test_macro_f1": m.get("test_macro_f1"),
        "test_confusion_matrix": m.get("test_confusion_matrix"),
        "noise_test_accuracy": m.get("noise_test_accuracy"),
        "trained_at": m.get("trained_at"),
    }


@app.get("/metrics")
async def metrics():
    """Simple in-memory service metrics since startup (resets on restart)."""
    s = state["stats"]
    n = s["requests_total"]
    return {
        "uptime_seconds": round(time.time() - s["started_at"], 1),
        "requests_total": n,
        "errors_total": s["errors_total"],
        "status_codes": dict(s["status_codes"]),
        "avg_latency_ms": round(s["latency_ms_total"] / n, 2) if n else 0.0,
        "predictions_by_class": dict(s["predictions_by_class"]),
        "out_of_range_predictions": s["out_of_range_predictions"],
    }


@app.post("/predict", response_model=WinePrediction)
async def predict(wine: WineFeatures):
    """Predict the cultivar of a single wine, with class probabilities."""
    return run_model([wine.to_row()])[0]


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(batch: BatchRequest):
    """Predict cultivars for up to 100 wines in one request."""
    preds = run_model([w.to_row() for w in batch.wines])
    return {"count": len(preds), "predictions": preds}
