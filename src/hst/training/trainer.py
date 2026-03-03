"""Plain PyTorch training and evaluation loop.

No Lightning or other frameworks — keeps things simple and testable
for linear probing and light fine-tuning experiments.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from hst.training.metrics import accuracy, f1


@dataclass
class TrainResult:
    """Results from a training run."""

    train_losses: list[float]
    val_losses: list[float]
    val_accuracy: list[float]
    val_f1: list[float]


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> float:
    """Train for one epoch.

    Args:
        model: The model to train.
        loader: Training data loader yielding dicts with ``"image"`` and ``"label"`` keys.
        optimizer: Optimizer.
        criterion: Loss function.
        device: Device to train on.
        use_amp: Whether to use automatic mixed precision.

    Returns:
        Mean training loss for the epoch.
    """
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate model on a dataset.

    Args:
        model: Model to evaluate.
        loader: Data loader yielding dicts with ``"image"`` and ``"label"`` keys.
        criterion: Loss function.
        device: Device.

    Returns:
        Dict with ``"loss"``, ``"accuracy"``, ``"f1"`` keys.
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item()

        all_preds.append(logits.cpu())
        all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    return {
        "loss": total_loss / max(len(loader), 1),
        "accuracy": accuracy(all_preds, all_labels),
        "f1": f1(all_preds, all_labels),
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = 20,
    lr: float = 1e-3,
    device: torch.device | None = None,
    use_amp: bool = False,
    seed: int = 42,
    verbose: bool = True,
) -> TrainResult:
    """Full training loop with validation.

    Args:
        model: Model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        epochs: Number of epochs.
        lr: Learning rate.
        device: Device (auto-detected if None).
        use_amp: Use automatic mixed precision.
        seed: Random seed.
        verbose: Show progress bar.

    Returns:
        TrainResult with loss/metric history.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # Only optimize parameters that require grad
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)

    result = TrainResult(
        train_losses=[], val_losses=[], val_accuracy=[], val_f1=[]
    )

    epoch_iter = tqdm(range(epochs), desc="Training", disable=not verbose)
    for epoch in epoch_iter:
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, use_amp
        )
        val_metrics = evaluate(model, val_loader, criterion, device)

        result.train_losses.append(train_loss)
        result.val_losses.append(val_metrics["loss"])
        result.val_accuracy.append(val_metrics["accuracy"])
        result.val_f1.append(val_metrics["f1"])

        if verbose:
            epoch_iter.set_postfix(
                train_loss=f"{train_loss:.4f}",
                val_acc=f"{val_metrics['accuracy']:.3f}",
            )

    return result
