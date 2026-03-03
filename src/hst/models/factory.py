"""Model factory: build encoder + head from task configuration."""

from __future__ import annotations

import torch.nn as nn

from hst.models.encoder import SpectralEncoder
from hst.models.heads import LinearProbeHead, MLPHead, AnomalyHead


def build_model(
    task: str,
    head_type: str = "linear",
    frozen: bool = True,
    num_classes: int = 2,
    encoder: SpectralEncoder | None = None,
    **head_kwargs,
) -> nn.Module:
    """Build a complete model (encoder + head) for a given task.

    Args:
        task: Task name (``"vegetation_stress"``, ``"algal_bloom"``, ``"anomaly"``).
        head_type: Head type (``"linear"``, ``"mlp"``, ``"anomaly"``).
        frozen: Whether to freeze the encoder.
        num_classes: Number of output classes (ignored for anomaly).
        encoder: Pre-built encoder. If None, creates a new one.
        **head_kwargs: Additional kwargs passed to the head constructor.

    Returns:
        nn.Module wrapping encoder and head as a Sequential-like model.
    """
    if encoder is None:
        encoder = SpectralEncoder(frozen=frozen)

    in_dim = encoder.embed_dim

    if task == "anomaly" or head_type == "anomaly":
        head = AnomalyHead(in_dim=in_dim, **head_kwargs)
    elif head_type == "linear":
        head = LinearProbeHead(in_dim=in_dim, num_classes=num_classes, **head_kwargs)
    elif head_type == "mlp":
        head = MLPHead(in_dim=in_dim, num_classes=num_classes, **head_kwargs)
    else:
        raise ValueError(f"Unknown head_type: {head_type}")

    return DownstreamModel(encoder=encoder, head=head)


class DownstreamModel(nn.Module):
    """Encoder + head wrapper for downstream tasks."""

    def __init__(self, encoder: SpectralEncoder, head: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features)
