"""
Phase 5: Comprehensive evaluation and comparison.

Aggregates Phase 3 classifier metrics with the Phase 4 ensemble results to
produce split-wise comparison tables (accuracy, macro F1, log loss, ECE, ROC-AUC,
and uncertainty indicators where available). Outputs both CSV and JSON summaries
under experiments/results for downstream reporting and manuscript tables.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional

import numpy as np
import pandas as pd

PHASE3_METRICS_PATH = Path("experiments/results/phase3_metrics.json")
PHASE4_METRICS_PATH = Path("experiments/results/phase4_ensemble_metrics.json")
RESULTS_DIR = Path("experiments/results")
CSV_TEMPLATE = "phase5_{split}_summary.csv"
JSON_OUTPUT_PATH = RESULTS_DIR / "phase5_summary.json"


@dataclass
class SplitSummary:
    split: str
    table: pd.DataFrame
    best_by_metric: Mapping[str, str]


def load_json(path: Path) -> MutableMapping[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Required metrics file missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)  # type: ignore[return-value]


def extract_phase3_rows(data: Mapping[str, object]) -> Dict[str, List[Dict[str, float]]]:
    rows: Dict[str, List[Dict[str, float]]] = {}
    classifiers = data.get("classifiers", [])
    if not isinstance(classifiers, list):
        return rows

    for item in classifiers:
        name = item.get("name", "unknown")
        metrics_per_split = item.get("metrics", {})
        if not isinstance(metrics_per_split, Mapping):
            continue
        for split, metrics in metrics_per_split.items():
            if not isinstance(metrics, Mapping):
                continue
            rows.setdefault(split, []).append(
                {
                    "model": name,
                    "source": "classifier",
                    "accuracy": float(metrics.get("accuracy", np.nan)),
                    "macro_f1": float(metrics.get("macro_f1", np.nan)),
                    "log_loss": float(metrics.get("log_loss", np.nan)),
                    "ece": float(metrics.get("ece", np.nan)),
                    "roc_auc_ovr": float(metrics.get("roc_auc_ovr", np.nan)),
                    "mean_entropy": np.nan,
                    "mean_probability_variance": np.nan,
                    "mean_agreement": np.nan,
                }
            )
    return rows


def extract_phase4_rows(data: Mapping[str, object]) -> Dict[str, List[Dict[str, float]]]:
    rows: Dict[str, List[Dict[str, float]]] = {}
    for split, metrics in data.items():
        if not isinstance(metrics, Mapping):
            continue
        rows.setdefault(split, []).append(
            {
                "model": "ensemble",
                "source": "ensemble",
                "accuracy": float(metrics.get("accuracy", np.nan)),
                "macro_f1": float(metrics.get("macro_f1", np.nan)),
                "log_loss": float(metrics.get("log_loss", np.nan)),
                "ece": float(metrics.get("ece", np.nan)),
                "roc_auc_ovr": float(metrics.get("roc_auc_ovr", np.nan)),
                "mean_entropy": float(metrics.get("mean_entropy", np.nan)),
                "mean_probability_variance": float(
                    metrics.get("mean_probability_variance", np.nan)
                ),
                "mean_agreement": float(metrics.get("mean_agreement", np.nan)),
            }
        )
    return rows


def combine_rows(
    phase3_rows: Mapping[str, List[Dict[str, float]]],
    phase4_rows: Mapping[str, List[Dict[str, float]]],
    include_splits: Optional[Iterable[str]] = None,
) -> Dict[str, List[Dict[str, float]]]:
    splits = set(phase3_rows.keys()) | set(phase4_rows.keys())
    if include_splits is not None:
        splits &= set(include_splits)

    combined: Dict[str, List[Dict[str, float]]] = {}
    for split in sorted(splits):
        combined[split] = list(phase3_rows.get(split, [])) + list(
            phase4_rows.get(split, [])
        )
    return combined


def summarise_split(split: str, rows: List[Dict[str, float]]) -> SplitSummary:
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No metrics available for split '{split}'.")

    df = df.sort_values(by=["macro_f1", "accuracy"], ascending=False).reset_index(
        drop=True
    )

    best_by_metric: Dict[str, str] = {}
    for metric in ["accuracy", "macro_f1", "log_loss", "ece"]:
        if metric not in df.columns:
            continue
        if metric in {"log_loss", "ece"}:
            idx = df[metric].idxmin()
        else:
            idx = df[metric].idxmax()
        best_by_metric[metric] = df.loc[idx, "model"]

    return SplitSummary(split=split, table=df, best_by_metric=best_by_metric)


def write_outputs(summary: SplitSummary, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / CSV_TEMPLATE.format(split=summary.split)
    summary.table.to_csv(csv_path, index=False)
    print(f"[Phase5] Wrote split summary → {csv_path}")


def persist_json(summaries: List[SplitSummary], path: Path) -> None:
    payload = {}
    for summary in summaries:
        payload[summary.split] = {
            "best_by_metric": summary.best_by_metric,
            "rows": summary.table.to_dict(orient="records"),
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[Phase5] Wrote aggregate summary → {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5 evaluation: compare classifiers and ensemble metrics."
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="Optional list of dataset splits to include (e.g. testing external).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(RESULTS_DIR),
        help="Directory to store Phase 5 summary tables (default: experiments/results).",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        help="Print the split summaries to stdout in addition to writing files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase3 = load_json(PHASE3_METRICS_PATH)
    phase4 = load_json(PHASE4_METRICS_PATH)

    phase3_rows = extract_phase3_rows(phase3)
    phase4_rows = extract_phase4_rows(phase4)
    combined = combine_rows(phase3_rows, phase4_rows, args.splits)

    summaries: List[SplitSummary] = []
    output_dir = Path(args.output_dir)
    for split, rows in combined.items():
        summary = summarise_split(split, rows)
        summaries.append(summary)
        write_outputs(summary, output_dir)
        if args.print:
            print(f"\n=== {split.upper()} ===")
            print(summary.table.to_string(index=False))
            print("Best by metric:", summary.best_by_metric)

    persist_json(summaries, JSON_OUTPUT_PATH)


if __name__ == "__main__":
    main()

