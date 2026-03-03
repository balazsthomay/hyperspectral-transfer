"""Cross-sensor comparison bar chart visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from hst.analysis.cross_sensor import CrossSensorResult


def plot_cross_sensor_comparison(
    results: list[CrossSensorResult],
    *,
    title: str = "Cross-Sensor Performance",
    figsize: tuple[float, float] = (10, 6),
    save_path: str | Path | None = None,
) -> Figure:
    """Plot cross-sensor performance comparison as a bar chart.

    Args:
        results: List of CrossSensorResult from experiment.
        title: Figure title.
        figsize: Figure size.
        save_path: If provided, save figure to this path.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    conditions = [r.condition.replace("_", " ").title() for r in results]
    accuracies = [r.accuracy for r in results]
    n_bands = [r.n_bands for r in results]

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    bars = ax.bar(
        range(len(conditions)), accuracies,
        color=[colors[i % len(colors)] for i in range(len(conditions))],
        edgecolor="black", linewidth=0.5,
    )

    # Add band count labels on bars
    for bar, n in zip(bars, n_bands):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{n} bands",
            ha="center", va="bottom", fontsize=9,
        )

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, rotation=15, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
