"""
Phase 7 utility: render CSV tables as publication-ready PNG figures.

Reads `tables/phase7_split_leaders.csv` and `tables/phase7_ensemble_metrics.csv`
and exports corresponding PNGs. Intended for inclusion in the manuscript.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import pandas as pd

TABLES_DIR = Path("tables")
LEADERS_CSV = TABLES_DIR / "phase7_split_leaders.csv"
ENSEMBLE_CSV = TABLES_DIR / "phase7_ensemble_metrics.csv"


def _format_dataframe(df: pd.DataFrame, numeric_cols: Iterable[str], decimals: int = 4) -> pd.DataFrame:
    formatted = df.copy()
    for col in numeric_cols:
        if col in formatted.columns:
            formatted[col] = formatted[col].map(lambda x: f"{x:.{decimals}f}")
    return formatted


def render_table(
    df: pd.DataFrame,
    output_path: Path,
    title: str,
    col_widths: Sequence[float] | None = None,
    font_size: int = 10,
    figsize: Sequence[float] = (10, 4.0),
    title_pad: float = 12,
    tight_rect: Sequence[float] = (0, 0, 1, 0.95),
    table_bbox: Sequence[float] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_title(title, fontweight="bold", fontsize=12, pad=title_pad)

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center",
        bbox=table_bbox,
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.4)

    if col_widths:
        for idx, width in enumerate(col_widths):
            table.auto_set_column_width(idx)
            for row_idx in range(df.shape[0] + 1):  # include header row
                table._cells[(row_idx, idx)].set_width(width)

    for key, cell in table._cells.items():
        r, _ = key
        if r == 0:
            cell.set_facecolor("#f0f0f0")
            cell.get_text().set_fontsize(font_size)
            cell.get_text().set_fontweight("bold")

    fig.tight_layout(rect=tight_rect)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Phase7] Saved table image → {output_path}")


def render_leaderboard_table() -> None:
    leaders_df = pd.read_csv(LEADERS_CSV)
    numeric_cols_leaders = ["value"]
    leaders_fmt = _format_dataframe(leaders_df, numeric_cols_leaders)
    col_widths = [0.18, 0.18, 0.22, 0.12, 0.18]
    render_table(
        leaders_fmt,
        TABLES_DIR / "phase7_split_leaders.png",
        "Model Leaderboard Across Splits",
        col_widths=col_widths,
        font_size=9,
        figsize=(10, 5.0),
        title_pad=18,
        tight_rect=(0, 0, 1, 0.90),
    )


def render_ensemble_summary_table() -> None:
    ensemble_df = pd.read_csv(ENSEMBLE_CSV)
    ensemble_df = ensemble_df.rename(
        columns={
            "macro_f1": "macro F1",
            "log_loss": "log loss",
            "mean_entropy": "mean entropy",
            "mean_probability_variance": "probability variance",
            "mean_agreement": "mean agreement",
        }
    )
    numeric_cols = [
        "accuracy",
        "macro F1",
        "log loss",
        "ece",
        "mean entropy",
        "probability variance",
        "mean agreement",
    ]
    ensemble_fmt = _format_dataframe(ensemble_df, numeric_cols)
    col_widths = [0.16, 0.14, 0.16, 0.14, 0.12, 0.16, 0.16]
    render_table(
        ensemble_fmt,
        TABLES_DIR / "phase7_ensemble_metrics.png",
        "Ensemble Performance Summary",
        col_widths=col_widths,
        font_size=9,
        figsize=(10, 3.6),
        title_pad=2,
        tight_rect=(0, 0, 1, 0.99),
        table_bbox=(0, 0, 1, 0.82),
    )


def main() -> None:
    if not LEADERS_CSV.exists() or not ENSEMBLE_CSV.exists():
        raise FileNotFoundError(
            "Missing Phase 7 CSV tables. Run create_phase7_tables.py first."
        )

    render_leaderboard_table()
    render_ensemble_summary_table()


if __name__ == "__main__":
    main()

