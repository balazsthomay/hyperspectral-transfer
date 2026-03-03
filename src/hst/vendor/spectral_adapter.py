"""SpectralAdapter from SpectralEarth.

Vendored from https://github.com/AABNassim/spectral_earth
See ATTRIBUTION.md for license and credit information.
"""

import torch.nn as nn


class SpectralAdapter(nn.Sequential):
    """Reduces spectral dimensionality via 1D convolutions along spectral axis.

    Three Conv3d blocks (conv -> batchnorm -> relu) followed by adaptive pooling.
    Converts hyperspectral input with arbitrary band count to 128 feature channels
    while preserving spatial dimensions.
    """

    def __init__(self) -> None:
        super().__init__(
            nn.Conv3d(1, 32, kernel_size=(7, 1, 1), stride=(5, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=(7, 1, 1), stride=(5, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=(5, 1, 1), stride=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, None, None)),
        )

    def forward(self, x):
        """Forward pass.

        Args:
            x: Input tensor of shape [batch, bands, height, width].

        Returns:
            Tensor of shape [batch, 128, height, width].
        """
        x = x.unsqueeze(1)  # [B, 1, bands, H, W]
        x = super().forward(x)  # [B, 128, 1, H, W]
        x = x.squeeze(2)  # [B, 128, H, W]
        return x
