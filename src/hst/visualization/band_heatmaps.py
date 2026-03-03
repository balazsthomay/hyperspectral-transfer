"""Per-task band importance heatmap visualization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from torch import Tensor

from hst.data.band_wavelengths import ENMAP_WAVELENGTHS_NM, SPECTRAL_FEATURES


def plot_band_importance(
    importances: dict[str, Tensor | np.ndarray],
    *,
    title: str = "Band Importance by Task",
    figsize: tuple[float, float] = (14, 6),
    annotate_features: bool = True,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot band importance profiles for multiple tasks.

    Args:
        importances: Dict mapping task name to importance vector (202,).
        title: Figure title.
        figsize: Figure size.
        annotate_features: Whether to annotate known spectral features.
        save_path: If provided, save figure to this path.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    wavelengths = ENMAP_WAVELENGTHS_NM

    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]

    for i, (task, imp) in enumerate(importances.items()):
        if isinstance(imp, Tensor):
            imp = imp.detach().cpu().numpy()
        color = colors[i % len(colors)]
        ax.plot(wavelengths, imp, label=task, color=color, linewidth=1.5, alpha=0.8)
        ax.fill_between(wavelengths, imp, alpha=0.1, color=color)

    if annotate_features:
        for name, feat in SPECTRAL_FEATURES.items():
            wl = feat["center_nm"]
            if wavelengths[0] <= wl <= wavelengths[-1]:
                ax.axvline(x=wl, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)
                ax.text(
                    wl, ax.get_ylim()[1] * 0.95,
                    name.replace("_", " "),
                    rotation=90, fontsize=7, ha="right", va="top", alpha=0.6,
                )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Importance (normalized)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.set_xlim(wavelengths[0], wavelengths[-1])
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_band_importance_heatmap(
    importances: dict[str, Tensor | np.ndarray],
    *,
    title: str = "Band Importance Heatmap",
    figsize: tuple[float, float] = (14, 4),
    save_path: str | Path | None = None,
) -> Figure:
    """Plot band importance as a heatmap (tasks x wavelengths).

    Args:
        importances: Dict mapping task name to importance vector.
        title: Figure title.
        figsize: Figure size.
        save_path: If provided, save figure to this path.

    Returns:
        Matplotlib Figure.
    """
    tasks = list(importances.keys())
    data = []
    for task in tasks:
        imp = importances[task]
        if isinstance(imp, Tensor):
            imp = imp.detach().cpu().numpy()
        data.append(imp)

    data = np.array(data)
    wavelengths = ENMAP_WAVELENGTHS_NM

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd",
                   extent=[wavelengths[0], wavelengths[-1], len(tasks) - 0.5, -0.5])

    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(tasks)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Importance")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
