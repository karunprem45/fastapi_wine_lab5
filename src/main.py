"""FastAPI service that serves the Wine cultivar classifier."""
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from src.data import CLASS_NAMES, FEATURE_NAMES
from src.predict import load_metrics, load_model, predict_with_proba

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup instead of on every request."""
    state["model"] = load_model()
    state["metrics"] = load_metrics()
    yield
    state.clear()


app = FastAPI(
    title="Wine Cultivar Classifier API",
    description="Predicts which of three cultivars a wine came from, using 13 chemical measurements.",
    version="1.0.0",
    lifespan=lifespan,
)


class WineFeatures(BaseModel):
    """Chemical analysis of one wine. All measurements must be non-negative."""

    alcohol: float = Field(..., ge=0, le=20, description="Alcohol, % by volume")
    malic_acid: float = Field(..., ge=0)
    ash: float = Field(..., ge=0)
    alcalinity_of_ash: float = Field(..., ge=0)
    magnesium: float = Field(..., ge=0)
    total_phenols: float = Field(..., ge=0)
    flavanoids: float = Field(..., ge=0)
    nonflavanoid_phenols: float = Field(..., ge=0)
    proanthocyanins: float = Field(..., ge=0)
    color_intensity: float = Field(..., ge=0)
    hue: float = Field(..., ge=0)
    od280_od315_of_diluted_wines: float = Field(..., ge=0)
    proline: float = Field(..., ge=0)

    model_config = {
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
        }
    }

    def to_row(self) -> List[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]


class WinePrediction(BaseModel):
    class_id: int
    cultivar: str
    confidence: float
    probabilities: Dict[str, float]


class BatchRequest(BaseModel):
    wines: List[WineFeatures] = Field(..., min_length=1, max_length=100)


class BatchResponse(BaseModel):
    count: int
    predictions: List[WinePrediction]


@app.get("/", status_code=status.HTTP_200_OK)
async def root():
    return {"service": "wine-cultivar-classifier", "docs": "/docs"}


@app.get("/health", status_code=status.HTTP_200_OK)
async def health():
    return {"status": "healthy", "model_loaded": "model" in state}


@app.get("/model/info")
async def model_info():
    """Model description, input features, class names and held-out test metrics."""
    return {
        "features": FEATURE_NAMES,
        "classes": CLASS_NAMES,
        "metrics": state.get("metrics", {}),
    }


@app.post("/predict", response_model=WinePrediction)
async def predict(wine: WineFeatures):
    """Predict the cultivar of a single wine, with class probabilities."""
    try:
        return predict_with_proba(state["model"], [wine.to_row()])[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(batch: BatchRequest):
    """Predict cultivars for up to 100 wines in one request."""
    try:
        preds = predict_with_proba(state["model"], [w.to_row() for w in batch.wines])
        return {"count": len(preds), "predictions": preds}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
