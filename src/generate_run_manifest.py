"""
Phase 6 utility: produce a reproducibility manifest capturing environment and
artifact fingerprints for the current run.

The manifest includes:
- Python version and key dependency versions (numpy, pandas, scikit-learn, torch,
  timm, xgboost if installed)
- MD5 hashes for combined feature arrays and trained ensemble artifacts
- Timestamp and user-provided notes

Usage:
    python src/generate_run_manifest.py --notes "Phase 6 baseline manifest"

The output is written to `experiments/results/run_manifest.json`. To keep the
manifest lightweight, hashes are restricted to a curated set of files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

try:
    from importlib.metadata import PackageNotFoundError, version
except ImportError:  # pragma: no cover
    from importlib_metadata import PackageNotFoundError, version  # type: ignore


RESULTS_DIR = Path("experiments/results")
OUTPUT_PATH = RESULTS_DIR / "run_manifest.json"

FEATURE_FILES = [
    Path("features/combined/training_X.npy"),
    Path("features/combined/training_y.npy"),
    Path("features/combined/calibration_X.npy"),
    Path("features/combined/calibration_y.npy"),
    Path("features/combined/testing_X.npy"),
    Path("features/combined/testing_y.npy"),
    Path("features/combined/external_X.npy"),
    Path("features/combined/external_y.npy"),
]

MODEL_FILES = [
    Path("experiments/models/ensemble/feature_scaler.pkl"),
    Path("experiments/models/ensemble/logistic_regression.pkl"),
    Path("experiments/models/ensemble/svm_linear.pkl"),
    Path("experiments/models/ensemble/svm_rbf.pkl"),
    Path("experiments/models/ensemble/random_forest.pkl"),
    Path("experiments/models/ensemble/xgboost.pkl"),
    Path("experiments/models/ensemble/calibration_metadata.json"),
]

DEPENDENCIES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "torch",
    "torchvision",
    "timm",
    "xgboost",
]


def compute_md5(path: Path, chunk_size: int = 1024 * 1024) -> Optional[str]:
    if not path.exists():
        return None
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_hashes(paths: Iterable[Path]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for path in paths:
        md5 = compute_md5(path)
        if md5 is not None:
            result[str(path)] = md5
    return result


def collect_versions(packages: Iterable[str]) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            continue
    return versions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Phase 6 run manifest.")
    parser.add_argument(
        "--notes",
        type=str,
        default="",
        help="Optional notes to include in the manifest.",
    )
    parser.add_argument(
        "--extra",
        nargs="*",
        default=[],
        help="Additional file paths to include in the hash list.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timestamp = datetime.utcnow().isoformat() + "Z"
    extra_files = [Path(p) for p in args.extra]

    manifest = {
        "generated_at": timestamp,
        "python_version": sys.version,
        "dependency_versions": collect_versions(DEPENDENCIES),
        "feature_hashes": collect_hashes(FEATURE_FILES),
        "model_hashes": collect_hashes(MODEL_FILES),
        "extra_hashes": collect_hashes(extra_files),
        "notes": args.notes,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"[Phase6] Run manifest written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

