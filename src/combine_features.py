"""
Phase 2: Combine per-model feature embeddings into unified matrices.

This script loads the saved feature arrays from Phase 1 for each model
(MobileNetV2, EfficientNet-B0/B3, ResNet-18/50, DenseNet-121), verifies that
labels align across models, concatenates feature vectors horizontally, and
saves the combined matrices for training/testing/external splits. It also
produces metadata capturing per-model dimensional offsets and integrity hashes.

Usage (run from project root):
    python src/combine_features.py

Optionally restrict to a subset of splits or models:
    python src/combine_features.py --splits training testing
    python src/combine_features.py --models mobilenetv2 resnet50
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_ORDER: Sequence[str] = (
    "mobilenetv2",
    "efficientnet_b0",
    "efficientnet_b3",
    "resnet18",
    "resnet50",
    "densenet121",
)

DEFAULT_SPLITS: Sequence[str] = ("training", "testing", "external")

# Filenames used in Phase 1
FEATURE_FILENAME_TEMPLATE = "{split}_X.npy"
LABEL_FILENAME_TEMPLATE = "{split}_y.npy"
METADATA_FILENAME = "fusion_metadata.json"


# ---------------------------------------------------------------------------
# Data classes for metadata persistence
# ---------------------------------------------------------------------------

@dataclass
class ModelSliceInfo:
    model: str
    start_index: int
    end_index: int
    feature_dim: int
    feature_file: str
    label_file: str
    feature_md5: str
    label_md5: str


@dataclass
class SplitCombinationInfo:
    split: str
    num_samples: int
    combined_feature_dim: int
    label_md5: str
    model_slices: List[ModelSliceInfo]
    notes: str = ""


@dataclass
class CombinationSummary:
    base_directory: str
    combined_directory: str
    splits: List[SplitCombinationInfo]
    model_order: Sequence[str]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def compute_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute an MD5 hash for a file on disk."""
    md5 = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            md5.update(chunk)
    return md5.hexdigest()


def load_feature_pair(model_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray, Path, Path]:
    """Load X/y arrays for a specific model and split."""
    feature_path = model_dir / FEATURE_FILENAME_TEMPLATE.format(split=split)
    label_path = model_dir / LABEL_FILENAME_TEMPLATE.format(split=split)

    if not feature_path.exists():
        raise FileNotFoundError(f"Missing feature file: {feature_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")

    X = np.load(feature_path)
    y = np.load(label_path)
    return X, y, feature_path, label_path


def ensure_labels_match(reference: np.ndarray, candidate: np.ndarray, model: str, split: str) -> None:
    """Ensure that label arrays are identical across models."""
    if reference.shape != candidate.shape:
        raise ValueError(
            f"Label shape mismatch for model={model}, split={split}: "
            f"expected {reference.shape}, got {candidate.shape}"
        )
    if not np.array_equal(reference, candidate):
        raise ValueError(
            f"Label mismatch detected for model={model}, split={split}. "
            "Ensure Phase 1 outputs were generated on identical datasets."
        )


# ---------------------------------------------------------------------------
# Combination logic
# ---------------------------------------------------------------------------


def combine_split(
    features_dir: Path,
    combined_dir: Path,
    split: str,
    models: Sequence[str],
) -> SplitCombinationInfo:
    """Combine features for a single split and return metadata."""
    per_model_features: List[np.ndarray] = []
    model_slices: List[ModelSliceInfo] = []
    reference_labels: np.ndarray | None = None
    label_md5: str | None = None
    offset = 0

    for model_name in models:
        model_dir = features_dir / model_name
        if not model_dir.exists():
            raise FileNotFoundError(f"Expected feature directory missing: {model_dir}")

        X, y, feature_path, label_path = load_feature_pair(model_dir, split)

        if reference_labels is None:
            reference_labels = y
            label_md5 = compute_md5(label_path)
        else:
            ensure_labels_match(reference_labels, y, model_name, split)

        feature_md5 = compute_md5(feature_path)
        slice_info = ModelSliceInfo(
            model=model_name,
            start_index=offset,
            end_index=offset + X.shape[1],
            feature_dim=X.shape[1],
            feature_file=str(feature_path.relative_to(features_dir.parent)),
            label_file=str(label_path.relative_to(features_dir.parent)),
            feature_md5=feature_md5,
            label_md5=label_md5,
        )
        model_slices.append(slice_info)

        per_model_features.append(X)
        offset += X.shape[1]

    if reference_labels is None:
        raise RuntimeError(f"No features loaded for split '{split}'.")

    combined_X = np.concatenate(per_model_features, axis=1)
    combined_y = reference_labels

    combined_dir.mkdir(parents=True, exist_ok=True)
    combined_feature_path = combined_dir / FEATURE_FILENAME_TEMPLATE.format(split=split)
    combined_label_path = combined_dir / LABEL_FILENAME_TEMPLATE.format(split=split)

    np.save(combined_feature_path, combined_X)
    np.save(combined_label_path, combined_y)

    info = SplitCombinationInfo(
        split=split,
        num_samples=int(combined_X.shape[0]),
        combined_feature_dim=int(combined_X.shape[1]),
        label_md5=label_md5 or "",
        model_slices=model_slices,
    )

    print(
        f"[{split}] combined features -> {combined_feature_path.name} "
        f"(shape={combined_X.shape})"
    )
    return info


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: Combine model features")
    parser.add_argument(
        "--models",
        nargs="*",
        choices=list(MODEL_ORDER),
        default=list(MODEL_ORDER),
        help="Subset of models to include (default: all)",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        choices=list(DEFAULT_SPLITS),
        default=list(DEFAULT_SPLITS),
        help="Dataset splits to combine (default: training testing external)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    features_dir = base_dir / "features"
    combined_dir = features_dir / "combined"

    if not features_dir.exists():
        raise FileNotFoundError(f"Features directory not found: {features_dir}")

    print("=" * 70)
    print("Phase 2: Feature Combination")
    print("=" * 70)
    print(f"Models: {', '.join(args.models)}")
    print(f"Splits: {', '.join(args.splits)}\n")

    combined_info: List[SplitCombinationInfo] = []

    for split in args.splits:
        try:
            info = combine_split(features_dir, combined_dir, split, args.models)
            combined_info.append(info)
        except FileNotFoundError as err:
            print(f"[{split}] skipped -> {err}")
        except ValueError as err:
            print(f"[{split}] error -> {err}")
            raise

    summary = CombinationSummary(
        base_directory=str(base_dir),
        combined_directory=str(combined_dir),
        splits=combined_info,
        model_order=args.models,
    )

    metadata_path = combined_dir / METADATA_FILENAME
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2)

    print(f"\nMetadata saved to: {metadata_path}")
    print("Ready for Phase 3: Classifier Training")


if __name__ == "__main__":
    main()
