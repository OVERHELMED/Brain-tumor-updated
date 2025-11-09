"""
Phase 3 convenience entry-point: train only the logistic regression classifier.
"""

import argparse

from utils.phase3_training_utils import run_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train logistic regression classifier on combined features.")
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
    run_classifier("logistic_regression", external_only=args.external_only, cv_splits=args.cv_splits)
    print("\nLogistic regression training complete. Metrics appended to experiments/results/phase3_metrics.json.")


if __name__ == "__main__":
    main()


