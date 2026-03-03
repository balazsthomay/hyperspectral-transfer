"""Tests for SpectralEncoder wrapper."""

import torch
import pytest

from hst.models.encoder import SpectralEncoder


class TestSpectralEncoder:
    @pytest.fixture
    def encoder(self):
        return SpectralEncoder(frozen=True, patch_size=32, token_patch_size=4)

    def test_cls_output_shape(self, encoder):
        x = torch.randn(2, 202, 32, 32)
        with torch.no_grad():
            cls = encoder(x)
        assert cls.shape == (2, 384)

    def test_features_output_shape(self, encoder):
        x = torch.randn(2, 202, 32, 32)
        with torch.no_grad():
            features = encoder.forward_features(x)
        # (32/4)^2 = 64 patches
        assert features.shape == (2, 64, 384)

    def test_embed_dim(self, encoder):
        assert encoder.embed_dim == 384

    def test_frozen_by_default(self, encoder):
        assert encoder.frozen
        for param in encoder.backbone.parameters():
            assert not param.requires_grad

    def test_unfreeze(self, encoder):
        encoder.unfreeze()
        assert not encoder.frozen
        for param in encoder.backbone.parameters():
            assert param.requires_grad

    def test_freeze_after_unfreeze(self, encoder):
        encoder.unfreeze()
        encoder.freeze()
        assert encoder.frozen

    def test_gradient_flow_when_unfrozen(self):
        encoder = SpectralEncoder(frozen=False, patch_size=32, token_patch_size=4)
        x = torch.randn(1, 202, 32, 32)
        cls = encoder(x)
        loss = cls.sum()
        loss.backward()
        # Check gradients exist on backbone params
        conv_weight = encoder.backbone.spectral_adapter[0].weight
        assert conv_weight.grad is not None

    def test_no_gradient_when_frozen(self):
        encoder = SpectralEncoder(frozen=True, patch_size=32, token_patch_size=4)
        x = torch.randn(1, 202, 32, 32)
        with torch.no_grad():
            cls = encoder(x)
        # Frozen params should have no grad
        conv_weight = encoder.backbone.spectral_adapter[0].weight
        assert conv_weight.grad is None

    def test_train_mode_keeps_frozen_in_eval(self):
        encoder = SpectralEncoder(frozen=True, patch_size=32, token_patch_size=4)
        encoder.train()
        assert not encoder.backbone.training

    def test_custom_backbone(self):
        from hst.vendor.spec_vit import SpecViTBase

        backbone = SpecViTBase(token_patch_size=4, patch_size=32)
        encoder = SpectralEncoder(backbone=backbone, frozen=True)
        assert encoder.embed_dim == 768
        x = torch.randn(1, 202, 32, 32)
        with torch.no_grad():
            cls = encoder(x)
        assert cls.shape == (1, 768)
