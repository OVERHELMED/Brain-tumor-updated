"""
Shared utilities for Phase 3 classical classifier training.

Centralises data loading, calibration preparation, training, evaluation,
and artifact persistence so that individual classifier entry points can
reuse identical logic without duplication.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import psutil
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

try:
    from sklearn.linear_model import SGDClassifier
except ImportError:  # pragma: no cover
    SGDClassifier = None

try:
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_XGBOOST = False

# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------

COMBINED_DIR = Path("features/combined")
MODEL_OUTPUT_DIR = Path("experiments/models/ensemble")
RESULTS_OUTPUT_DIR = Path("experiments/results")
SCALER_PATH = MODEL_OUTPUT_DIR / "feature_scaler.pkl"
CALIBRATION_INFO_PATH = MODEL_OUTPUT_DIR / "calibration_metadata.json"
METRICS_OUTPUT_PATH = RESULTS_OUTPUT_DIR / "phase3_metrics.json"
INDIVIDUAL_METRICS_TEMPLATE = "phase3_{name}_metrics.json"
CALIBRATION_FEATURE_PATH = Path("features/combined/calibration_X.npy")
CALIBRATION_LABEL_PATH = Path("features/combined/calibration_y.npy")

CLASSIFIER_CONFIGS = {
    "logistic_regression": {
        "estimator": LogisticRegression(max_iter=5000, solver="lbfgs"),
        "param_grid": {"clf__C": [0.1, 1.0, 10.0, 100.0]},
    },
    "svm_linear": {
        "estimator": SGDClassifier(
            loss="hinge",
            penalty="l2",
            max_iter=3000,
            tol=1e-4,
            random_state=42,
            early_stopping=True,
            n_iter_no_change=5,
            class_weight="balanced",
        )
        if SGDClassifier is not None
        else LinearSVC(dual=False, max_iter=5000),
        "param_grid": {"clf__alpha": [1e-4, 5e-4]} if SGDClassifier is not None else {"clf__C": [0.5, 1.0]},
        "pca_components": 1500,
    },
    "svm_rbf": {
        "estimator": SVC(kernel="rbf", probability=True),
        "param_grid": {
            "clf__C": [1.0, 10.0],
            "clf__gamma": ["scale", 0.001],
        },
        "pca_components": 1500,
    },
    "random_forest": {
        "estimator": RandomForestClassifier(random_state=42, n_jobs=-1),
        "param_grid": {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [None, 20, 30],
        },
    },
}

XGBOOST_CONFIG = {
    "estimator": XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="auto",
        use_label_encoder=False,
        random_state=42,
    )
    if HAS_XGBOOST
    else None,
    "param_grid": {
        "clf__n_estimators": [200],
        "clf__max_depth": [4, 6],
        "clf__learning_rate": [0.05, 0.1],
    },
}

CALIBRATION_TEST_SIZE = 0.1
CALIBRATION_RANDOM_STATE = 42
ECE_NUM_BINS = 15
DEFAULT_NOTES = "StandardScaler fitted on training split; calibration uses 10% hold-out."

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class CalibrationData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_cal: np.ndarray
    y_cal: np.ndarray
    X_test: Optional[np.ndarray]
    y_test: Optional[np.ndarray]
    X_external: Optional[np.ndarray]
    y_external: Optional[np.ndarray]
    external_available: bool
    external_only: bool


@dataclass
class ClassifierResult:
    name: str
    best_params: Dict
    calibration_method: str
    train_time_seconds: float
    peak_memory_mb: float
    metrics: Dict[str, Dict[str, float]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def ensure_output_dirs() -> None:
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}")


def load_split(split: str) -> Tuple[np.ndarray, np.ndarray]:
    feature_path = COMBINED_DIR / f"{split}_X.npy"
    label_path = COMBINED_DIR / f"{split}_y.npy"
    if not feature_path.exists() or not label_path.exists():
        raise FileNotFoundError(f"Missing combined features for split '{split}'.")
    X = np.load(feature_path)
    y = np.load(label_path)
    return X, y


def prepare_data(external_only: bool = False) -> CalibrationData:
    log(f"Loading combined feature matrices (external_only={external_only})...")
    X_train_full, y_train_full = load_split("training")
    X_test = y_test = None
    if not external_only:
        X_test, y_test = load_split("testing")

    try:
        X_external, y_external = load_split("external")
        external_available = True
    except FileNotFoundError:
        X_external = y_external = None
        external_available = False

    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full,
        y_train_full,
        test_size=CALIBRATION_TEST_SIZE,
        stratify=y_train_full,
        random_state=CALIBRATION_RANDOM_STATE,
    )

    log(
        "Prepared calibration split: "
        f"train={X_train.shape}, cal={X_cal.shape}"
        + (f", test={X_test.shape}" if X_test is not None else "")
        + (f", external={X_external.shape}" if external_available else "")
    )

    CALIBRATION_FEATURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(CALIBRATION_FEATURE_PATH, X_cal)
    np.save(CALIBRATION_LABEL_PATH, y_cal)
    log("Persisted calibration split arrays for Phase 4 evaluation.")

    return CalibrationData(
        X_train=X_train,
        y_train=y_train,
        X_cal=X_cal,
        y_cal=y_cal,
        X_test=X_test,
        y_test=y_test,
        X_external=X_external,
        y_external=y_external,
        external_available=external_available,
        external_only=external_only,
    )


def compute_ece(probs: np.ndarray, labels: np.ndarray, num_bins: int = ECE_NUM_BINS) -> float:
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    ece = 0.0
    for i in range(num_bins):
        mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        if not np.any(mask):
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += np.abs(bin_acc - bin_conf) * mask.mean()
    return float(ece)


def measure_peak_memory(process: psutil.Process) -> float:
    rss_bytes = process.memory_info().rss
    return rss_bytes / (1024**2)


def build_pipeline(estimator, pca_components: Optional[int] = None) -> Pipeline:
    steps = []
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, random_state=42)))
    steps.append(("scaler", StandardScaler()))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def calibrate_classifier(estimator, X_cal, y_cal):
    calibrator = CalibratedClassifierCV(estimator, cv="prefit", method="sigmoid")
    calibrator.fit(X_cal, y_cal)
    return calibrator


def evaluate_classifier(model, X, y) -> Dict[str, float]:
    probs = model.predict_proba(X)
    preds = probs.argmax(axis=1)

    metrics = {
        "accuracy": accuracy_score(y, preds),
        "macro_f1": f1_score(y, preds, average="macro"),
        "micro_f1": f1_score(y, preds, average="micro"),
        "log_loss": log_loss(y, probs),
        "true_class_probability": float(np.mean(probs[np.arange(len(y)), y])),
        "ece": compute_ece(probs, y),
    }

    try:
        metrics["roc_auc_ovr"] = roc_auc_score(y, probs, multi_class="ovr")
    except ValueError:
        metrics["roc_auc_ovr"] = float("nan")

    precision, recall, f1, _ = precision_recall_fscore_support(y, preds, average=None)
    metrics.update({
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
    })
    return metrics


def train_and_calibrate(
    name: str,
    config: Dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    cv_splits: int = 5,
) -> Tuple[object, Dict, float, float]:
    process = psutil.Process()
    start_time = time.perf_counter()
    baseline_memory = measure_peak_memory(process)

    log(f"Building pipeline and grid for {name} ({cv_splits}-fold CV)...")
    pipeline = build_pipeline(config["estimator"], config.get("pca_components"))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=config["param_grid"],
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        verbose=1,
    )
    total_candidates = len(list(ParameterGrid(config["param_grid"])))
    log(f"Starting grid search with {total_candidates} parameter combinations.")
    grid.fit(X_train, y_train)
    log(f"Grid search complete. Best params for {name}: {grid.best_params_}")
    best_pipeline = grid.best_estimator_

    scaler: StandardScaler = best_pipeline.named_steps["scaler"]
    joblib.dump(scaler, SCALER_PATH)
    log("Persisted fitted scaler state.")

    calibrated = calibrate_classifier(best_pipeline, X_cal, y_cal)
    log("Calibration complete (Platt scaling).")

    elapsed = time.perf_counter() - start_time
    peak_memory = max(measure_peak_memory(process) - baseline_memory, 0.0)
    log(f"Training + calibration finished for {name} in {elapsed:.1f}s (ΔRSS ≈ {peak_memory:.1f} MB).")

    metadata = {
        "best_params": grid.best_params_,
        "cv_results": {
            "mean_test_score": grid.cv_results_["mean_test_score"].tolist(),
            "params": grid.cv_results_["params"],
        },
    }
    return calibrated, metadata, elapsed, peak_memory


def _update_calibration_metadata(name: str, metadata: Dict) -> None:
    ensure_output_dirs()
    if CALIBRATION_INFO_PATH.exists():
        with CALIBRATION_INFO_PATH.open("r", encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = {}
    existing[name] = metadata
    with CALIBRATION_INFO_PATH.open("w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


def _update_training_summary(result: ClassifierResult) -> None:
    ensure_output_dirs()
    if METRICS_OUTPUT_PATH.exists():
        with METRICS_OUTPUT_PATH.open("r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {
            "scaler_path": str(SCALER_PATH),
            "calibration_metadata_path": str(CALIBRATION_INFO_PATH),
            "classifiers": [],
            "splits_evaluated": [],
            "notes": DEFAULT_NOTES,
        }

    classifiers = summary.get("classifiers", [])
    classifiers = [c for c in classifiers if c.get("name") != result.name]
    classifiers.append(asdict(result))
    summary["classifiers"] = classifiers

    splits = set(summary.get("splits_evaluated", []))
    splits.update(result.metrics.keys())
    summary["splits_evaluated"] = sorted(splits)

    if "notes" not in summary or not summary["notes"]:
        summary["notes"] = DEFAULT_NOTES

    with METRICS_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def _save_individual_metrics(name: str, result: ClassifierResult) -> None:
    ensure_output_dirs()
    output_path = RESULTS_OUTPUT_DIR / INDIVIDUAL_METRICS_TEMPLATE.format(name=name)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)


def get_classifier_config(name: str) -> Optional[Dict]:
    if name == "xgboost":
        return XGBOOST_CONFIG if HAS_XGBOOST else None
    return CLASSIFIER_CONFIGS.get(name)


def run_classifier(name: str, external_only: bool = False, cv_splits: int = 5) -> ClassifierResult:
    config = get_classifier_config(name)
    if config is None or config.get("estimator") is None:
        raise ValueError(f"Classifier '{name}' is unavailable. Check dependencies.")

    ensure_output_dirs()
    data = prepare_data(external_only=external_only)

    log(f"=== Training {name} ===")
    calibrated_model, meta, elapsed, peak_mem = train_and_calibrate(
        name,
        config,
        data.X_train,
        data.y_train,
        data.X_cal,
        data.y_cal,
        cv_splits=cv_splits,
    )

    model_path = MODEL_OUTPUT_DIR / f"{name}.pkl"
    joblib.dump(calibrated_model, model_path)
    log(f"Saved calibrated model to {model_path}")

    metrics_summary: Dict[str, Dict[str, float]] = {}
    if not data.external_only and data.X_test is not None and data.y_test is not None:
        metrics_summary["testing"] = evaluate_classifier(calibrated_model, data.X_test, data.y_test)
        log(f"Testing accuracy: {metrics_summary['testing']['accuracy']:.4f}")

    if data.external_available and data.X_external is not None and data.y_external is not None:
        metrics_summary["external"] = evaluate_classifier(calibrated_model, data.X_external, data.y_external)
        log(f"External accuracy: {metrics_summary['external']['accuracy']:.4f}")

    metrics_summary["calibration"] = evaluate_classifier(calibrated_model, data.X_cal, data.y_cal)
    log(f"Calibration split accuracy: {metrics_summary['calibration']['accuracy']:.4f}")

    result = ClassifierResult(
        name=name,
        best_params=meta["best_params"],
        calibration_method="sigmoid (Platt)",
        train_time_seconds=elapsed,
        peak_memory_mb=peak_mem,
        metrics=metrics_summary,
    )

    _update_calibration_metadata(name, meta)
    _update_training_summary(result)
    _save_individual_metrics(name, result)
    return result


__all__ = [
    "CALIBRATION_INFO_PATH",
    "CALIBRATION_RANDOM_STATE",
    "CALIBRATION_TEST_SIZE",
    "CalibrationData",
    "CLASSIFIER_CONFIGS",
    "ClassifierResult",
    "DEFAULT_NOTES",
    "HAS_XGBOOST",
    "INDIVIDUAL_METRICS_TEMPLATE",
    "METRICS_OUTPUT_PATH",
    "MODEL_OUTPUT_DIR",
    "RESULTS_OUTPUT_DIR",
    "SCALER_PATH",
    "XGBOOST_CONFIG",
    "compute_ece",
    "get_classifier_config",
    "prepare_data",
    "run_classifier",
]


