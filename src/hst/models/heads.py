"""Classification and anomaly detection heads for downstream tasks.

These attach on top of the frozen/unfrozen SpectralEncoder's CLS token
output (384-dim for ViT-S, 768-dim for ViT-B).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearProbeHead(nn.Module):
    """Single linear layer for linear probing experiments.

    Args:
        in_dim: Input feature dimension (e.g., 384 for ViT-S).
        num_classes: Number of output classes.
    """

    def __init__(self, in_dim: int, num_classes: int = 2) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class MLPHead(nn.Module):
    """Two-layer MLP head with ReLU and dropout.

    Args:
        in_dim: Input feature dimension.
        hidden_dim: Hidden layer dimension.
        num_classes: Number of output classes.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AnomalyHead(nn.Module):
    """Autoencoder-based anomaly detection head.

    Anomaly score = reconstruction error (MSE between input and output).
    High reconstruction error indicates anomalous spectra.

    Args:
        in_dim: Input feature dimension.
        bottleneck_dim: Bottleneck (latent) dimension.
    """

    def __init__(self, in_dim: int, bottleneck_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input features.

        Args:
            x: Feature tensor of shape ``(B, in_dim)``.

        Returns:
            Reconstructed features of shape ``(B, in_dim)``.
        """
        return self.decoder(self.encoder(x))

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-sample anomaly scores (MSE reconstruction error).

        Args:
            x: Feature tensor of shape ``(B, in_dim)``.

        Returns:
            Anomaly scores of shape ``(B,)``.
        """
        reconstructed = self.forward(x)
        return ((x - reconstructed) ** 2).mean(dim=-1)
