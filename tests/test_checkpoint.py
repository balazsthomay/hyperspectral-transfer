"""Tests for checkpoint loading and key remapping."""

import torch
import pytest

from hst.models.checkpoint import remap_mae_keys, load_mae_checkpoint


def _make_fake_mae_state_dict() -> dict[str, torch.Tensor]:
    """Build a minimal fake MAE Lightning state_dict."""
    prefix = "encoder.vit.spec_vit."
    return {
        # Spectral adapter Conv3d layer 0
        f"{prefix}spectral_adapter.0.weight": torch.randn(32, 1, 7, 1, 1),
        f"{prefix}spectral_adapter.0.bias": torch.randn(32),
        # BatchNorm3d layer 1
        f"{prefix}spectral_adapter.1.weight": torch.randn(32),
        f"{prefix}spectral_adapter.1.bias": torch.randn(32),
        f"{prefix}spectral_adapter.1.running_mean": torch.randn(32),
        f"{prefix}spectral_adapter.1.running_var": torch.randn(32),
        # ViT core
        f"{prefix}vit_core.cls_token": torch.randn(1, 1, 384),
        f"{prefix}vit_core.pos_embed": torch.randn(1, 65, 384),
        f"{prefix}vit_core.blocks.0.norm1.weight": torch.randn(384),
        f"{prefix}vit_core.blocks.0.attn.qkv.weight": torch.randn(1152, 384),
        f"{prefix}vit_core.norm.weight": torch.randn(384),
        # PatchEmbedWrapper keys (should be unwrapped)
        f"{prefix}vit_core.patch_embed.original_patch_embed.proj.weight": torch.randn(
            384, 128, 4, 4
        ),
        f"{prefix}vit_core.patch_embed.original_patch_embed.proj.bias": torch.randn(384),
        # Duplicate spectral_adapter inside PatchEmbedWrapper (should be skipped)
        f"{prefix}vit_core.patch_embed.spectral_adapter.0.weight": torch.randn(32, 1, 7, 1, 1),
        # Decoder keys (should be skipped entirely)
        "decoder.decoder_embed.weight": torch.randn(512, 384),
        "decoder.mask_token": torch.randn(1, 1, 512),
        # Augmentation keys (should be skipped)
        "augmentations.0._params": torch.tensor([1.0]),
    }


class TestRemapMaeKeys:
    def test_strips_encoder_prefix(self):
        state = _make_fake_mae_state_dict()
        remapped = remap_mae_keys(state)
        for key in remapped:
            assert not key.startswith("encoder.")

    def test_skips_decoder_keys(self):
        state = _make_fake_mae_state_dict()
        remapped = remap_mae_keys(state)
        for key in remapped:
            assert "decoder" not in key

    def test_skips_augmentation_keys(self):
        state = _make_fake_mae_state_dict()
        remapped = remap_mae_keys(state)
        for key in remapped:
            assert "augmentation" not in key

    def test_unwraps_patch_embed(self):
        state = _make_fake_mae_state_dict()
        remapped = remap_mae_keys(state)
        assert "vit_core.patch_embed.proj.weight" in remapped
        assert "vit_core.patch_embed.proj.bias" in remapped
        # original_patch_embed should be gone
        for key in remapped:
            assert "original_patch_embed" not in key

    def test_skips_duplicate_adapter_in_patch_embed(self):
        state = _make_fake_mae_state_dict()
        remapped = remap_mae_keys(state)
        # Only one spectral_adapter.0.weight (top-level, not patch_embed nested)
        adapter_keys = [k for k in remapped if "spectral_adapter" in k]
        # Should have top-level adapter keys but not patch_embed nested ones
        for k in adapter_keys:
            assert not k.startswith("vit_core.patch_embed.spectral_adapter")

    def test_retains_all_encoder_keys(self):
        state = _make_fake_mae_state_dict()
        remapped = remap_mae_keys(state)
        expected_keys = {
            "spectral_adapter.0.weight",
            "spectral_adapter.0.bias",
            "spectral_adapter.1.weight",
            "spectral_adapter.1.bias",
            "spectral_adapter.1.running_mean",
            "spectral_adapter.1.running_var",
            "vit_core.cls_token",
            "vit_core.pos_embed",
            "vit_core.blocks.0.norm1.weight",
            "vit_core.blocks.0.attn.qkv.weight",
            "vit_core.norm.weight",
            "vit_core.patch_embed.proj.weight",
            "vit_core.patch_embed.proj.bias",
        }
        assert set(remapped.keys()) == expected_keys

    def test_loadable_into_spec_vit_small(self):
        """Remapped keys should load into SpecViTSmall (strict=False for missing keys)."""
        from hst.vendor.spec_vit import SpecViTSmall

        state = _make_fake_mae_state_dict()
        remapped = remap_mae_keys(state)
        model = SpecViTSmall(token_patch_size=4, patch_size=32)
        # strict=False because our fake state_dict is incomplete
        missing, unexpected = model.load_state_dict(remapped, strict=False)
        # All remapped keys should be accepted (no unexpected)
        assert len(unexpected) == 0
        # There will be missing keys since we only have a subset
        assert len(missing) > 0


class TestLoadMaeCheckpoint:
    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_mae_checkpoint(tmp_path / "nonexistent.ckpt")

    def test_unrecognized_format(self, tmp_path):
        path = tmp_path / "bad.ckpt"
        torch.save({"model": {}}, path)
        with pytest.raises(KeyError, match="Unrecognized checkpoint format"):
            load_mae_checkpoint(path)

    def test_round_trip_lightning_format(self, tmp_path):
        path = tmp_path / "test.ckpt"
        fake_sd = _make_fake_mae_state_dict()
        torch.save({"state_dict": fake_sd}, path)
        remapped = load_mae_checkpoint(path)
        assert "spectral_adapter.0.weight" in remapped
        assert "vit_core.patch_embed.proj.weight" in remapped

    def test_flat_state_dict_format(self, tmp_path):
        path = tmp_path / "mae.pth"
        flat_sd = {
            "spectral_adapter.0.weight": torch.randn(32, 1, 5, 1, 1),
            "vit_core.cls_token": torch.randn(1, 1, 384),
            "vit_core.patch_embed.proj.weight": torch.randn(384, 128, 4, 4),
        }
        torch.save(flat_sd, path)
        loaded = load_mae_checkpoint(path)
        assert set(loaded.keys()) == set(flat_sd.keys())
        assert "spectral_adapter.0.weight" in loaded
