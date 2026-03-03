"""Band importance attribution via integrated gradients and ablation.

Two complementary methods:
1. Integrated Gradients (IG): Cheap, gradient-based, primary method
2. Ablation: Zero-out band groups, measure performance drop — validation
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader


class IntegratedGradientsAttribution:
    """Compute per-band importance using integrated gradients.

    Interpolates from a zero baseline to the input in ``n_steps`` steps,
    accumulates gradients, and averages absolute attribution across
    spatial dimensions and samples.

    Args:
        model: Model accepting ``(B, bands, H, W)`` input.
        n_steps: Number of interpolation steps.
        target_class: Class index to attribute to. If None, uses argmax.
    """

    def __init__(
        self,
        model: nn.Module,
        n_steps: int = 50,
        target_class: int | None = None,
    ) -> None:
        self.model = model
        self.n_steps = n_steps
        self.target_class = target_class

    @torch.no_grad()
    def _get_target(self, logits: Tensor) -> Tensor:
        if self.target_class is not None:
            return torch.full((logits.shape[0],), self.target_class, device=logits.device)
        return logits.argmax(dim=-1)

    def attribute_batch(self, images: Tensor) -> Tensor:
        """Compute per-band attribution for a batch.

        Args:
            images: Input tensor of shape ``(B, bands, H, W)``.

        Returns:
            Attribution tensor of shape ``(bands,)``, averaged over batch and spatial dims.
        """
        device = images.device
        baseline = torch.zeros_like(images)
        n_bands = images.shape[1]

        # Accumulate gradients across interpolation steps
        total_grads = torch.zeros(n_bands, device=device)

        was_training = self.model.training
        self.model.eval()

        for step in range(1, self.n_steps + 1):
            alpha = step / self.n_steps
            interpolated = baseline + alpha * (images - baseline)
            interpolated = interpolated.detach().requires_grad_(True)

            logits = self.model(interpolated)
            targets = self._get_target(logits.detach())

            # Gather target class logits
            target_logits = logits[torch.arange(len(logits)), targets]
            loss = target_logits.sum()

            self.model.zero_grad()
            loss.backward()

            # Gradient shape: (B, bands, H, W) — average over batch and spatial
            grad = interpolated.grad.abs().mean(dim=(0, 2, 3))  # (bands,)
            total_grads += grad

        if was_training:
            self.model.train()

        # IG formula: (input - baseline) * average_gradients
        # Since baseline=0, this simplifies to input * avg_grad
        # We want attribution magnitude, so take abs of input-averaged values
        input_scale = images.abs().mean(dim=(0, 2, 3))  # (bands,)
        attribution = input_scale * (total_grads / self.n_steps)

        return attribution

    def attribute_dataset(
        self,
        loader: DataLoader,
        device: torch.device | None = None,
        max_batches: int | None = None,
    ) -> Tensor:
        """Compute band importance over an entire dataset.

        Args:
            loader: Data loader yielding dicts with ``"image"`` key.
            device: Device for computation.
            max_batches: Limit number of batches processed.

        Returns:
            Importance vector of shape ``(bands,)``, normalized to sum to 1.
        """
        if device is None:
            device = next(self.model.parameters()).device

        total_importance = None
        n_batches = 0

        for batch in loader:
            images = batch["image"].to(device)
            importance = self.attribute_batch(images)

            if total_importance is None:
                total_importance = importance
            else:
                total_importance += importance

            n_batches += 1
            if max_batches and n_batches >= max_batches:
                break

        if total_importance is None:
            raise ValueError("Empty data loader")

        total_importance = total_importance / n_batches
        # Normalize to sum to 1
        total_importance = total_importance / (total_importance.sum() + 1e-10)
        return total_importance.detach()


class AblationAttribution:
    """Compute band importance by zeroing band groups and measuring perf drop.

    Slides a window of ``window_size`` bands across the spectrum,
    zeros each group, and measures performance degradation.

    Args:
        model: Model accepting ``(B, bands, H, W)`` input.
        criterion: Loss function for evaluation.
        window_size: Number of bands to zero at once.
        stride: Step between windows.
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        window_size: int = 10,
        stride: int = 5,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.window_size = window_size
        self.stride = stride

    @torch.no_grad()
    def attribute_dataset(
        self,
        loader: DataLoader,
        device: torch.device | None = None,
    ) -> Tensor:
        """Compute ablation-based band importance.

        Args:
            loader: Data loader yielding dicts with ``"image"`` and ``"label"`` keys.
            device: Device.

        Returns:
            Importance vector of shape ``(bands,)`` where higher = more important.
        """
        if device is None:
            device = next(self.model.parameters()).device

        self.model.eval()

        # First compute baseline performance
        baseline_loss = self._compute_loss(loader, device, ablate_start=None)

        # Get number of bands from first batch
        first_batch = next(iter(loader))
        n_bands = first_batch["image"].shape[1]

        # Compute importance for each window position
        importance = torch.zeros(n_bands, device=device)
        counts = torch.zeros(n_bands, device=device)

        for start in range(0, n_bands - self.window_size + 1, self.stride):
            ablated_loss = self._compute_loss(loader, device, ablate_start=start)
            # Performance drop = importance
            drop = ablated_loss - baseline_loss
            importance[start : start + self.window_size] += drop
            counts[start : start + self.window_size] += 1

        # Average overlapping windows
        importance = importance / counts.clamp(min=1)
        # Clamp to non-negative (some ablations might improve loss)
        importance = importance.clamp(min=0)
        # Normalize
        importance = importance / (importance.sum() + 1e-10)
        return importance

    def _compute_loss(
        self,
        loader: DataLoader,
        device: torch.device,
        ablate_start: int | None,
    ) -> float:
        total_loss = 0.0
        n = 0
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            if ablate_start is not None:
                images = images.clone()
                images[:, ablate_start : ablate_start + self.window_size] = 0.0

            logits = self.model(images)
            loss = self.criterion(logits, labels)
            total_loss += loss.item()
            n += 1

        return total_loss / max(n, 1)
