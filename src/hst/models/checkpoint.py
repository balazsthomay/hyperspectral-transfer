"""SpectralEarth MAE checkpoint loading with key remapping.

The MAE checkpoint is a PyTorch Lightning checkpoint where the encoder
lives under a deeply nested prefix due to wrapping layers:

    MAEModule.encoder (MaskedVisionTransformerTIMM)
        .vit (WrappedVisionTransformer)
            .spec_vit (SpecViTSmall/Base)
                .spectral_adapter.*
                .vit_core.*

To load into a bare SpecViTSmall, we strip the prefix
``encoder.vit.spec_vit.`` and handle the PatchEmbedWrapper keys
that the MAE training code introduces.
"""

from __future__ import annotations

from pathlib import Path

import torch

# Prefix chain: MAEModule -> MaskedVisionTransformerTIMM.vit -> WrappedVisionTransformer.spec_vit
_MAE_ENCODER_PREFIX = "encoder.vit.spec_vit."

# The MAE wraps patch_embed with PatchEmbedWrapper, which nests the
# original projection under .original_patch_embed.proj.*
# A bare SpecViTSmall expects .vit_core.patch_embed.proj.*
_PATCH_EMBED_WRAPPED = "vit_core.patch_embed.original_patch_embed."
_PATCH_EMBED_DIRECT = "vit_core.patch_embed."

# Keys from WrappedVisionTransformer that duplicate the spectral_adapter
# inside patch_embed — skip these since we already have spectral_adapter.*
_PATCH_EMBED_ADAPTER_PREFIX = "vit_core.patch_embed.spectral_adapter."


def remap_mae_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip Lightning/MAE prefixes and fix PatchEmbedWrapper key paths.

    Args:
        state_dict: Raw ``state_dict`` from a Lightning MAE checkpoint.

    Returns:
        State dict loadable into a bare ``SpecViTSmall``/``SpecViTBase``.
    """
    remapped: dict[str, torch.Tensor] = {}

    for key, value in state_dict.items():
        if not key.startswith(_MAE_ENCODER_PREFIX):
            continue

        new_key = key[len(_MAE_ENCODER_PREFIX) :]

        # Skip duplicated spectral_adapter keys from PatchEmbedWrapper
        if new_key.startswith(_PATCH_EMBED_ADAPTER_PREFIX):
            continue

        # Unwrap PatchEmbedWrapper: original_patch_embed.proj -> proj
        if _PATCH_EMBED_WRAPPED in new_key:
            new_key = new_key.replace(_PATCH_EMBED_WRAPPED, _PATCH_EMBED_DIRECT)

        remapped[new_key] = value

    return remapped


def _is_flat_state_dict(checkpoint: dict) -> bool:
    """Check if checkpoint is already a flat state_dict (keys are tensor names)."""
    return any(
        k.startswith(("spectral_adapter.", "vit_core."))
        for k in checkpoint.keys()
    )


def load_mae_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load a SpectralEarth MAE checkpoint and return encoder weights.

    Handles two formats:
    - Pre-extracted ``.pth`` files with flat state_dict (keys start with
      ``spectral_adapter.*`` / ``vit_core.*``)
    - Lightning ``.ckpt`` files with nested ``state_dict`` key requiring
      prefix stripping

    Args:
        checkpoint_path: Path to the ``.ckpt`` or ``.pth`` file.
        map_location: Device to map tensors to.

    Returns:
        State dict loadable into ``SpecViTSmall`` or ``SpecViTBase``.

    Raises:
        FileNotFoundError: If checkpoint file doesn't exist.
        KeyError: If checkpoint format is unrecognized.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=map_location, weights_only=False)

    # Format 1: Pre-extracted .pth with flat state_dict
    if _is_flat_state_dict(checkpoint):
        return checkpoint

    # Format 2: Lightning .ckpt with nested state_dict
    if "state_dict" in checkpoint:
        return remap_mae_keys(checkpoint["state_dict"])

    raise KeyError(
        f"Unrecognized checkpoint format. Found keys: {list(checkpoint.keys())[:10]}"
    )
