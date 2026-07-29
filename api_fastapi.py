"""FastAPI REST API for spam prediction."""
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src.predict import SpamPredictor

app = FastAPI(
    title="Spam Detection API",
    description="Classify SMS/email messages as Spam or Not Spam",
    version="1.0.0",
)

_predictor: SpamPredictor | None = None


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw message text")


class PredictResponse(BaseModel):
    label: str
    raw_label: str
    confidence: float
    processed_text: str


@app.on_event("startup")
def load_model():
    global _predictor
    try:
        _predictor = SpamPredictor()
    except FileNotFoundError as e:
        _predictor = None
        print(f"Warning: {e}")


@app.get("/")
def root():
    return {
        "service": "Spam Detection API",
        "endpoints": ["/predict", "/health", "/docs"],
    }


@app.get("/health")
def health():
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run train.py first.",
        )
    return {"status": "ok", "model": str(config.BEST_MODEL_PATH.name)}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run python train.py first.",
        )
    result = _predictor.predict(request.text)
    return PredictResponse(**result)
