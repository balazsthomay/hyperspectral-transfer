"""Frozen/unfrozen encoder wrapper with feature extraction.

Wraps ``SpecViTSmall``/``SpecViTBase`` to provide:
- CLS token extraction (384-dim for Small, 768-dim for Base)
- Freeze/unfreeze control for transfer learning experiments
- Optional intermediate layer access
"""

from __future__ import annotations

import torch
import torch.nn as nn

from hst.vendor.spec_vit import SpecViTSmall, SpecVisionTransformer


class SpectralEncoder(nn.Module):
    """Wraps a SpecVisionTransformer for downstream feature extraction.

    By default the encoder is frozen (no gradient updates). Call
    ``unfreeze()`` to enable fine-tuning.

    The forward pass returns the CLS token embedding, suitable for
    feeding into a classification head.
    """

    def __init__(
        self,
        backbone: SpecVisionTransformer | None = None,
        *,
        frozen: bool = True,
        token_patch_size: int = 4,
        patch_size: int = 128,
    ) -> None:
        """Initialize encoder.

        Args:
            backbone: Pre-built SpecVisionTransformer. If None, creates SpecViTSmall.
            frozen: Whether to freeze backbone parameters.
            token_patch_size: Patch size for tokenization (only used if backbone is None).
            patch_size: Spatial input size (only used if backbone is None).
        """
        super().__init__()
        if backbone is None:
            backbone = SpecViTSmall(
                token_patch_size=token_patch_size,
                patch_size=patch_size,
            )
        self.backbone = backbone
        self.embed_dim = backbone.num_features
        # Remove the default classification head — we use our own downstream
        self.backbone.vit_core.head = nn.Identity()

        if frozen:
            self.freeze()

    @property
    def frozen(self) -> bool:
        return not next(self.backbone.parameters()).requires_grad

    def freeze(self) -> None:
        """Freeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def unfreeze(self) -> None:
        """Unfreeze all backbone parameters for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        self.backbone.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract CLS token embedding.

        Args:
            x: Input tensor of shape ``[B, 202, H, W]``.

        Returns:
            CLS token embedding of shape ``[B, embed_dim]``.
        """
        # get_intermediate_layers with norm=True returns the last layer output
        # with the final LayerNorm applied
        (features,) = self.backbone.get_intermediate_layers(
            x, n=1, return_prefix_tokens=True, norm=True
        )
        # features is (patch_tokens, prefix_tokens) tuple
        patch_tokens, prefix_tokens = features
        # CLS token is the first prefix token
        cls_token = prefix_tokens[:, 0]
        return cls_token

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract all patch token features (no CLS).

        Args:
            x: Input tensor of shape ``[B, 202, H, W]``.

        Returns:
            Patch features of shape ``[B, num_patches, embed_dim]``.
        """
        (features,) = self.backbone.get_intermediate_layers(
            x, n=1, return_prefix_tokens=False, norm=True
        )
        return features

    def train(self, mode: bool = True) -> SpectralEncoder:
        """Override train to keep frozen backbone in eval mode."""
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self
