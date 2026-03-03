"""Band selection and drop curve analysis.

Given per-band importance scores, select top-k bands and evaluate
how performance degrades as bands are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from hst.training.metrics import accuracy


def select_top_k_bands(importance: Tensor, k: int) -> Tensor:
    """Select the k most important band indices.

    Args:
        importance: Band importance vector of shape ``(n_bands,)``.
        k: Number of bands to select.

    Returns:
        Sorted indices of the top-k bands.
    """
    _, indices = torch.topk(importance, k)
    return indices.sort().values


def select_bands_above_threshold(importance: Tensor, threshold: float) -> Tensor:
    """Select bands with importance above a threshold.

    Args:
        importance: Normalized importance vector (sums to ~1).
        threshold: Minimum importance to retain.

    Returns:
        Sorted indices of bands above threshold.
    """
    mask = importance >= threshold
    return torch.where(mask)[0].sort().values


@dataclass
class BandDropResult:
    """Result from a band drop curve experiment."""

    n_bands: list[int] = field(default_factory=list)
    accuracies: list[float] = field(default_factory=list)

    @property
    def relative_accuracies(self) -> list[float]:
        """Accuracy relative to full-band baseline."""
        if not self.accuracies:
            return []
        baseline = self.accuracies[-1]  # Full band count is last
        if baseline == 0:
            return [0.0] * len(self.accuracies)
        return [a / baseline for a in self.accuracies]


@torch.no_grad()
def band_drop_curve(
    model_factory,
    importance: Tensor,
    val_loader: DataLoader,
    *,
    band_counts: list[int] | None = None,
    device: torch.device | None = None,
) -> BandDropResult:
    """Evaluate performance at different numbers of retained bands.

    For each band count, selects the top-k most important bands,
    zeros out the rest, and evaluates the model.

    Args:
        model_factory: Callable returning a model (called once, reused).
        importance: Band importance vector.
        val_loader: Validation data loader.
        band_counts: List of band counts to evaluate.
        device: Device.

    Returns:
        BandDropResult with accuracies at each band count.
    """
    n_bands = len(importance)
    if band_counts is None:
        band_counts = [20, 40, 60, 80, 100, 150, n_bands]

    if device is None:
        device = torch.device("cpu")

    model = model_factory()
    model = model.to(device)
    model.eval()

    result = BandDropResult()

    for k in band_counts:
        k = min(k, n_bands)
        selected = select_top_k_bands(importance, k)
        mask = torch.zeros(n_bands, device=device)
        mask[selected] = 1.0

        all_preds = []
        all_labels = []

        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"]

            # Zero out non-selected bands
            masked_images = images * mask[None, :, None, None]
            logits = model(masked_images)

            all_preds.append(logits.cpu())
            all_labels.append(labels)

        preds = torch.cat(all_preds)
        labels = torch.cat(all_labels)
        acc = accuracy(preds, labels)

        result.n_bands.append(k)
        result.accuracies.append(acc)

    return result
