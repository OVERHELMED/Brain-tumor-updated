"""
Phase 6 helpers for loading the Phase 3+4 artifacts and running inference.

Provides a simple `EnsembleService` that wraps the Phase 4 `EnsemblePredictor`
and exposes `predict_one` / `predict_batch` methods returning the ensemble
probabilities, predictions, and basic uncertainty stats. Designed for reuse in
interactive notebooks, APIs, or CLI tools.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

from src.ensemble_predictor import EnsemblePredictor, EnsembleOutputs
from src.utils.phase3_training_utils import prepare_data


class EnsembleService:
    """
    Thin wrapper around `EnsemblePredictor` that handles lazy loading and
    exposes convenience methods for downstream integrations.
    """

    def __init__(
        self,
        model_dir: Path | str = Path("experiments/models/ensemble"),
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.predictor = EnsemblePredictor(model_dir=Path(model_dir), weights=weights)

    def predict_batch(self, X: np.ndarray) -> EnsembleOutputs:
        """
        Returns ensemble probabilities, predictions, and uncertainty metrics.
        """
        return self.predictor.predict_batch(X)

    def predict_one(self, x: np.ndarray) -> Dict[str, Any]:
        """
        Convenience method for single samples; returns a dictionary capturing
        the ensemble's view of the instance (prediction, uncertainty, etc.).
        """
        outputs = self.predict_batch(x.reshape(1, -1))
        return {
            "prediction": int(outputs.ensemble_predictions[0]),
            "probabilities": outputs.ensemble_probabilities[0].tolist(),
            "entropy": float(outputs.entropy[0]),
            "variance": float(outputs.probability_variance[0]),
            "agreement": float(outputs.agreement[0]),
        }


def load_split(name: str = "testing") -> tuple[np.ndarray, np.ndarray]:
    """
    Leverages `prepare_data` to reconstruct the Phase 3 splits so we can
    quickly verify inference in downstream embeddings without reloading all
    `.npy` files manually.
    """
    data = prepare_data(external_only=False)
    if name == "training":
        return data.X_train, data.y_train
    if name == "calibration":
        return data.X_cal, data.y_cal
    if name == "testing":
        return data.X_test, data.y_test  # type: ignore[misc]
    if name == "external":
        return data.X_external, data.y_external  # type: ignore[misc]
    raise ValueError(f"Unknown split '{name}'.")

