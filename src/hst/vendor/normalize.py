"""NormalizeMeanStd transform from SpectralEarth.

Vendored from https://github.com/AABNassim/spectral_earth
See ATTRIBUTION.md for license and credit information.
"""

import torch
import torch.nn as nn
from torch import Tensor


class NormalizeMeanStd(nn.Module):
    """Z-score normalization using precomputed per-band mean and std."""

    def __init__(self, mean: Tensor, std: Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean[None, :, None, None].to(x.device)) / self.std[
            None, :, None, None
        ].to(x.device)
