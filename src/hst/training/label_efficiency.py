"""Label efficiency experiment runner.

For each label count in a grid, subsample N labels per class,
train a model, evaluate on full test set. Repeat with multiple
seeds and report mean +/- std.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from hst.training.trainer import train, set_seed
from hst.training.metrics import accuracy, f1


@dataclass
class LabelEfficiencyResult:
    """Results for one label count."""

    n_labels: int
    accuracies: list[float] = field(default_factory=list)
    f1_scores: list[float] = field(default_factory=list)

    @property
    def mean_accuracy(self) -> float:
        return sum(self.accuracies) / len(self.accuracies) if self.accuracies else 0.0

    @property
    def std_accuracy(self) -> float:
        if len(self.accuracies) < 2:
            return 0.0
        mean = self.mean_accuracy
        return (sum((a - mean) ** 2 for a in self.accuracies) / (len(self.accuracies) - 1)) ** 0.5

    @property
    def mean_f1(self) -> float:
        return sum(self.f1_scores) / len(self.f1_scores) if self.f1_scores else 0.0


def subsample_dataset(
    dataset,
    n_per_class: int,
    label_key: str = "label",
    seed: int = 42,
) -> Subset:
    """Subsample N examples per class from a dataset.

    Args:
        dataset: Dataset with items containing a ``label_key``.
        n_per_class: Number of samples per class to keep.
        label_key: Key in dataset items for the label.
        seed: Random seed for reproducibility.

    Returns:
        Subset of the dataset with balanced classes.
    """
    generator = torch.Generator().manual_seed(seed)

    # Collect indices per class
    class_indices: dict[int, list[int]] = {}
    for i in range(len(dataset)):
        item = dataset[i]
        label = item[label_key]
        if isinstance(label, torch.Tensor):
            label = label.item()
        label = int(label)
        class_indices.setdefault(label, []).append(i)

    # Subsample
    selected = []
    for cls, indices in class_indices.items():
        n = min(n_per_class, len(indices))
        perm = torch.randperm(len(indices), generator=generator)[:n]
        selected.extend([indices[p] for p in perm])

    return Subset(dataset, selected)


def run_label_efficiency(
    model_factory,
    train_dataset,
    val_dataset,
    *,
    label_counts: list[int] | None = None,
    n_seeds: int = 5,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> list[LabelEfficiencyResult]:
    """Run label efficiency experiments across multiple label counts.

    Args:
        model_factory: Callable returning a fresh model for each run.
        train_dataset: Full training dataset.
        val_dataset: Validation dataset (used in full for evaluation).
        label_counts: List of per-class label counts to test.
        n_seeds: Number of random seeds per label count.
        epochs: Training epochs per run.
        lr: Learning rate.
        batch_size: Batch size.
        device: Device.

    Returns:
        List of LabelEfficiencyResult, one per label count.
    """
    if label_counts is None:
        label_counts = [10, 25, 50, 100, 250, 500]

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    results = []

    for n_labels in label_counts:
        result = LabelEfficiencyResult(n_labels=n_labels)

        for seed in range(n_seeds):
            model = model_factory()
            subset = subsample_dataset(train_dataset, n_per_class=n_labels, seed=seed)
            train_loader = DataLoader(subset, batch_size=batch_size, shuffle=True)

            train_result = train(
                model,
                train_loader,
                val_loader,
                epochs=epochs,
                lr=lr,
                device=device,
                seed=seed,
                verbose=False,
            )

            result.accuracies.append(train_result.val_accuracy[-1])
            result.f1_scores.append(train_result.val_f1[-1])

        results.append(result)

    return results
