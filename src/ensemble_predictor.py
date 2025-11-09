"""
Phase 4: Ensemble inference utilities.

Loads the calibrated Phase 3 classifiers and produces ensemble predictions,
uncertainty diagnostics, and split-level evaluations from the stored combined
feature matrices.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.utils.phase3_training_utils import (
    MODEL_OUTPUT_DIR,
    RESULTS_OUTPUT_DIR,
    compute_ece,
    log,
)

LABELS_PATH = Path("features/labels.json")
COMBINED_DIR = Path("features/combined")
ENSEMBLE_RESULTS_PATH = RESULTS_OUTPUT_DIR / "phase4_ensemble_metrics.json"
DEFAULT_MODEL_ORDER = [
    "logistic_regression",
    "svm_linear",
    "svm_rbf",
    "random_forest",
    "xgboost",
]


@dataclass
class EnsembleOutputs:
    ensemble_probabilities: np.ndarray
    ensemble_predictions: np.ndarray
    per_model_probabilities: Dict[str, np.ndarray]
    per_model_predictions: Dict[str, np.ndarray]
    weights: Dict[str, float]
    entropy: np.ndarray
    probability_variance: np.ndarray
    agreement: np.ndarray


class EnsemblePredictor:
    """
    Loads calibrated Phase 3 models and produces ensemble predictions.
    """

    def __init__(
        self,
        model_dir: Path = MODEL_OUTPUT_DIR,
        model_order: Optional[Sequence[str]] = None,
        weights: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_order: List[str] = list(model_order or DEFAULT_MODEL_ORDER)
        self.model_paths: Dict[str, Path] = {}
        self.models: Dict[str, object] = {}
        self.weights: Dict[str, float] = {}
        self.class_names: List[str] = []
        self._load_class_names()
        self._load_models(weights)

    def _load_class_names(self) -> None:
        if LABELS_PATH.exists():
            with LABELS_PATH.open("r", encoding="utf-8") as f:
                labels = json.load(f)
            self.class_names = labels.get("class_names", [])
        else:
            self.class_names = []

    def _load_models(self, weights: Optional[Mapping[str, float]]) -> None:
        for name in self.model_order:
            path = self.model_dir / f"{name}.pkl"
            if not path.exists():
                log(f"Warning: skipped missing model artifact '{path}'.")
                continue
            self.model_paths[name] = path
            self.models[name] = joblib.load(path)

        if not self.models:
            raise FileNotFoundError(
                f"No calibrated models found in {self.model_dir}. "
                "Run Phase 3 training before Phase 4 inference."
            )

        provided_weights = dict(weights) if weights else {}
        for name in self.models.keys():
            value = float(provided_weights.get(name, 1.0))
            self.weights[name] = max(value, 0.0)

        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError("Model weights must sum to a positive value.")
        for name in self.weights:
            self.weights[name] /= total

    @staticmethod
    def _ensure_2d(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {X.shape}.")
        return X

    def predict_batch(self, X: np.ndarray) -> EnsembleOutputs:
        X = self._ensure_2d(X)

        per_model_probs: Dict[str, np.ndarray] = {}
        per_model_preds: Dict[str, np.ndarray] = {}
        stacked_probs: List[np.ndarray] = []
        weight_vector: List[float] = []

        for name in self.model_order:
            model = self.models.get(name)
            if model is None:
                continue
            probs = model.predict_proba(X)
            per_model_probs[name] = probs
            per_model_preds[name] = probs.argmax(axis=1)
            stacked_probs.append(probs)
            weight_vector.append(self.weights[name])

        if not stacked_probs:
            raise RuntimeError("No models available for ensemble prediction.")

        probs_stack = np.stack(stacked_probs, axis=0)  # (M, N, C)
        weights_array = np.asarray(weight_vector, dtype=np.float64)
        weights_array /= weights_array.sum()

        ensemble_probs = np.tensordot(weights_array, probs_stack, axes=([0], [0]))
        ensemble_preds = ensemble_probs.argmax(axis=1)

        entropy = -np.sum(
            ensemble_probs * np.log(np.clip(ensemble_probs, 1e-12, 1.0)), axis=1
        )
        variance = probs_stack.var(axis=0).mean(axis=1)
        model_pred_matrix = np.argmax(probs_stack, axis=2)  # (M, N)
        agreement = (model_pred_matrix == ensemble_preds[None, :]).mean(axis=0)

        return EnsembleOutputs(
            ensemble_probabilities=ensemble_probs,
            ensemble_predictions=ensemble_preds,
            per_model_probabilities=per_model_probs,
            per_model_predictions=per_model_preds,
            weights={name: self.weights[name] for name in per_model_probs},
            entropy=entropy,
            probability_variance=variance,
            agreement=agreement,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_batch(X).ensemble_predictions

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict_batch(X).ensemble_probabilities

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        num_bins: int = 15,
    ) -> Dict[str, float]:
        outputs = self.predict_batch(X)
        probs = outputs.ensemble_probabilities
        preds = outputs.ensemble_predictions

        metrics: Dict[str, float] = {
            "accuracy": accuracy_score(y, preds),
            "macro_f1": f1_score(y, preds, average="macro"),
            "micro_f1": f1_score(y, preds, average="micro"),
            "log_loss": log_loss(y, probs),
            "true_class_probability": float(np.mean(probs[np.arange(len(y)), y])),
            "ece": compute_ece(probs, y, num_bins=num_bins),
            "mean_entropy": float(np.mean(outputs.entropy)),
            "mean_probability_variance": float(np.mean(outputs.probability_variance)),
            "mean_agreement": float(np.mean(outputs.agreement)),
        }

        try:
            metrics["roc_auc_ovr"] = roc_auc_score(y, probs, multi_class="ovr")
        except ValueError:
            metrics["roc_auc_ovr"] = float("nan")

        precision, recall, f1, _ = precision_recall_fscore_support(
            y, preds, average=None
        )
        metrics["per_class_precision"] = precision.tolist()
        metrics["per_class_recall"] = recall.tolist()
        metrics["per_class_f1"] = f1.tolist()

        return metrics

    def evaluate_split(self, split: str, save: bool = True) -> Dict[str, float]:
        X_path = COMBINED_DIR / f"{split}_X.npy"
        y_path = COMBINED_DIR / f"{split}_y.npy"
        if not X_path.exists() or not y_path.exists():
            raise FileNotFoundError(f"Missing combined features for split '{split}'.")

        log(f"Evaluating ensemble on '{split}' split...")
        X = np.load(X_path)
        y = np.load(y_path)
        metrics = self.evaluate(X, y)

        if save:
            ENSEMBLE_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            if ENSEMBLE_RESULTS_PATH.exists():
                with ENSEMBLE_RESULTS_PATH.open("r", encoding="utf-8") as f:
                    existing = json.load(f)
            else:
                existing = {}
            existing[split] = metrics
            with ENSEMBLE_RESULTS_PATH.open("w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2)

        log(
            f"Finished ensemble evaluation for '{split}'. "
            f"Accuracy={metrics['accuracy']:.4f}, Macro-F1={metrics['macro_f1']:.4f}"
        )
        return metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4 ensemble inference.")
    parser.add_argument(
        "--split",
        choices=["testing", "external", "calibration", "training"],
        default="testing",
        help="Dataset split to evaluate using stored combined features.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help=(
            "Optional JSON mapping of model weights for soft voting "
            "(e.g., '{\"xgboost\": 2.0, \"logistic_regression\": 1.0}')."
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip writing ensemble metrics to experiments/results.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    weights = json.loads(args.weights) if args.weights else None
    predictor = EnsemblePredictor(weights=weights)
    predictor.evaluate_split(args.split, save=not args.no_save)


if __name__ == "__main__":
    main()

