"""SpecVisionTransformer variants from SpectralEarth.

Vendored from https://github.com/AABNassim/spectral_earth
See ATTRIBUTION.md for license and credit information.
"""

from __future__ import annotations

from functools import partial
from typing import Sequence, Union

import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer

from .spectral_adapter import SpectralAdapter


class SpecVisionTransformer(nn.Module):
    """Vision Transformer with spectral adapter for hyperspectral input."""

    def __init__(
        self,
        token_patch_size: int = 4,
        patch_size: int = 128,
        embed_dim: int = 768,
        reduced_channels: int = 128,
        dynamic_img_size: bool = False,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4,
        **kwargs,
    ) -> None:
        super().__init__()
        self.spectral_adapter = SpectralAdapter()
        self.vit_core = VisionTransformer(
            img_size=patch_size,
            patch_size=token_patch_size,
            in_chans=reduced_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            dynamic_img_size=dynamic_img_size,
            **kwargs,
        )
        self.num_features = self.vit_core.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spectral_adapter(x)
        x = self.vit_core(x)
        return x

    def _intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence] = 1,
    ) -> list[torch.Tensor]:
        outputs, num_blocks = [], len(self.vit_core.blocks)
        take_indices = set(range(num_blocks - n, num_blocks) if isinstance(n, int) else n)

        x = self.spectral_adapter(x)
        x = self.vit_core.patch_embed(x)
        x = self.vit_core._pos_embed(x)
        x = self.vit_core.patch_drop(x)
        x = self.vit_core.norm_pre(x)
        for i, blk in enumerate(self.vit_core.blocks):
            x = blk(x)
            if i in take_indices:
                outputs.append(x)

        return outputs

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence] = 1,
        reshape: bool = False,
        return_prefix_tokens: bool = False,
        norm: bool = False,
    ) -> tuple:
        outputs = self._intermediate_layers(x, n)
        if norm:
            outputs = [self.vit_core.norm(out) for out in outputs]
        prefix_tokens = [out[:, 0 : self.vit_core.num_prefix_tokens] for out in outputs]
        outputs = [out[:, self.vit_core.num_prefix_tokens :] for out in outputs]

        if reshape:
            grid_size = self.vit_core.patch_embed.grid_size
            outputs = [
                out.reshape(x.shape[0], grid_size[0], grid_size[1], -1)
                .permute(0, 3, 1, 2)
                .contiguous()
                for out in outputs
            ]

        if return_prefix_tokens:
            return tuple(zip(outputs, prefix_tokens))
        return tuple(outputs)

    def get_classifier(self):
        return self.vit_core.head


class SpecViTSmall(SpecVisionTransformer):
    """ViT-Small: embed_dim=384, depth=12, num_heads=6."""

    def __init__(self, **kwargs) -> None:
        super().__init__(embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, **kwargs)


class SpecViTBase(SpecVisionTransformer):
    """ViT-Base: embed_dim=768, depth=12, num_heads=12."""

    def __init__(self, **kwargs) -> None:
        super().__init__(embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, **kwargs)
