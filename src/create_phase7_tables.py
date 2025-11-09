"""
Phase 7 utility: produce human-friendly tables and summaries for reporting.

Outputs:
1. tables/phase7_split_leaders.csv - top-performing model per split/metric
2. tables/phase7_ensemble_metrics.csv - ensemble uncertainty + performance snapshot
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

PHASE5_PATH = Path("experiments/results/phase5_summary.json")
OUTPUT_DIR = Path("tables")


def load_phase5() -> Dict[str, object]:
    if not PHASE5_PATH.exists():
        raise FileNotFoundError(
            "Missing phase5_summary.json. Run evaluate_ensemble.py first."
        )
    with PHASE5_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_leader_rows(summary: Dict[str, object]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for split, payload in summary.items():
        best_map = payload.get("best_by_metric", {})
        table = payload.get("rows", [])
        df = pd.DataFrame(table)

        for metric, model in best_map.items():
            match = df[df["model"] == model]
            if match.empty:
                continue
            value = float(match.iloc[0][metric])
            source = match.iloc[0]["source"]
            rows.append(
                {
                    "split": split,
                    "metric": metric,
                    "model": model,
                    "value": value,
                    "source": source,
                }
            )
    return pd.DataFrame(rows).sort_values(["split", "metric"]).reset_index(drop=True)


def build_ensemble_snapshot(summary: Dict[str, object]) -> pd.DataFrame:
    metrics_of_interest = [
        "accuracy",
        "macro_f1",
        "log_loss",
        "ece",
        "mean_entropy",
        "mean_probability_variance",
        "mean_agreement",
    ]

    rows: List[Dict[str, object]] = []
    for split, payload in summary.items():
        table = payload.get("rows", [])
        df = pd.DataFrame(table)
        ensemble = df[df["model"] == "ensemble"]
        if ensemble.empty:
            continue
        row = {"split": split}
        for metric in metrics_of_interest:
            if metric in ensemble:
                row[metric] = float(ensemble.iloc[0][metric])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("split").reset_index(drop=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_phase5()

    leaders = build_leader_rows(summary)
    leaders_path = OUTPUT_DIR / "phase7_split_leaders.csv"
    leaders.to_csv(leaders_path, index=False)
    print(f"[Phase7] Wrote {leaders_path}")

    ensemble = build_ensemble_snapshot(summary)
    ensemble_path = OUTPUT_DIR / "phase7_ensemble_metrics.csv"
    ensemble.to_csv(ensemble_path, index=False)
    print(f"[Phase7] Wrote {ensemble_path}")


if __name__ == "__main__":
    main()

