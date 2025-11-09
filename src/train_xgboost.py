"""
Phase 3 convenience entry-point: train only the XGBoost classifier (if available).
"""

import argparse

from utils.phase3_training_utils import HAS_XGBOOST, run_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost classifier on combined features.")
    parser.add_argument(
        "--external-only",
        action="store_true",
        help="Evaluate only on the external split (skip testing split).",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Number of StratifiedKFold splits for GridSearchCV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not HAS_XGBOOST:
        raise RuntimeError("XGBoost is not installed. Install xgboost to enable this classifier.")

    run_classifier("xgboost", external_only=args.external_only, cv_splits=args.cv_splits)
    print("\nXGBoost training complete. Metrics appended to experiments/results/phase3_metrics.json.")


if __name__ == "__main__":
    main()


