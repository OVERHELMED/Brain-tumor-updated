"""
Phase 8 FastAPI endpoint that serves ensemble predictions.

Usage:
    uvicorn api:app --reload
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.utils.phase6_inference_utils import EnsembleService

app = FastAPI(title="Brain MRI Ensemble API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = EnsembleService(model_dir=Path("experiments/models/ensemble"))


class PredictionResponse(BaseModel):
    prediction: int
    probabilities: Dict[str, float]
    entropy: float
    variance: float
    agreement: float


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(
    feature: Optional[UploadFile] = File(None),
) -> PredictionResponse:
    if feature is None:
        raise HTTPException(status_code=400, detail="Feature vector (.npy) is required.")

    try:
        feature_bytes = await feature.read()
        arr = np.load(io.BytesIO(feature_bytes))
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=400, detail=f"Invalid feature file: {exc}") from exc

    outputs = service.predict_batch(arr)
    probabilities = outputs.ensemble_probabilities[0]
    result = PredictionResponse(
        prediction=int(outputs.ensemble_predictions[0]),
        probabilities={str(i): float(prob) for i, prob in enumerate(probabilities)},
        entropy=float(outputs.entropy[0]),
        variance=float(outputs.probability_variance[0]),
        agreement=float(outputs.agreement[0]),
    )
    return result

