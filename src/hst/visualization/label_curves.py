"""Label efficiency curve visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from hst.training.label_efficiency import LabelEfficiencyResult


def plot_label_efficiency(
    results: dict[str, list[LabelEfficiencyResult]],
    *,
    title: str = "Label Efficiency",
    figsize: tuple[float, float] = (10, 6),
    save_path: str | Path | None = None,
) -> Figure:
    """Plot label efficiency curves for multiple methods.

    Args:
        results: Dict mapping method name to list of LabelEfficiencyResult.
        title: Figure title.
        figsize: Figure size.
        save_path: If provided, save figure to this path.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    markers = ["o", "s", "^", "D"]
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]

    for i, (method, method_results) in enumerate(results.items()):
        n_labels = [r.n_labels for r in method_results]
        means = [r.mean_accuracy for r in method_results]
        stds = [r.std_accuracy for r in method_results]

        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]

        ax.errorbar(
            n_labels, means, yerr=stds,
            label=method, marker=marker, color=color,
            capsize=4, linewidth=1.5, markersize=6,
        )

    ax.set_xlabel("Labels per class")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend()
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
