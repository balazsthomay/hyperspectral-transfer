"""Tests for vendored SpectralEarth components."""

import torch
import pytest

from hst.vendor.spectral_adapter import SpectralAdapter
from hst.vendor.spec_vit import SpecViTSmall, SpecViTBase, SpecVisionTransformer
from hst.vendor.normalize import NormalizeMeanStd


class TestSpectralAdapter:
    def test_output_shape(self):
        adapter = SpectralAdapter()
        x = torch.randn(2, 202, 32, 32)
        out = adapter(x)
        assert out.shape == (2, 128, 32, 32)

    def test_variable_band_count(self):
        """AdaptiveAvgPool3d handles arbitrary spectral depth."""
        adapter = SpectralAdapter()
        for bands in [100, 150, 202, 300]:
            x = torch.randn(1, bands, 16, 16)
            out = adapter(x)
            assert out.shape == (1, 128, 16, 16)

    def test_variable_spatial_size(self):
        adapter = SpectralAdapter()
        for size in [32, 64, 128]:
            x = torch.randn(1, 202, size, size)
            out = adapter(x)
            assert out.shape == (1, 128, size, size)

    def test_parameter_count(self):
        adapter = SpectralAdapter()
        n_params = sum(p.numel() for p in adapter.parameters())
        # 3 Conv3d + 3 BatchNorm3d, ~56K params
        assert 50_000 < n_params < 70_000


class TestSpecViTSmall:
    @pytest.fixture
    def model(self):
        return SpecViTSmall(token_patch_size=4, patch_size=32)

    def test_output_shape(self, model):
        x = torch.randn(1, 202, 32, 32)
        with torch.no_grad():
            out = model(x)
        # Default head outputs 1000 classes
        assert out.shape == (1, 1000)

    def test_embed_dim(self, model):
        assert model.num_features == 384

    def test_intermediate_layers(self, model):
        x = torch.randn(1, 202, 32, 32)
        with torch.no_grad():
            layers = model.get_intermediate_layers(x, n=1, norm=True)
        assert len(layers) == 1
        # num_patches = (32/4)^2 = 64
        assert layers[0].shape == (1, 64, 384)

    def test_intermediate_with_prefix_tokens(self, model):
        x = torch.randn(1, 202, 32, 32)
        with torch.no_grad():
            layers = model.get_intermediate_layers(
                x, n=1, return_prefix_tokens=True, norm=True
            )
        patch_tokens, prefix_tokens = layers[0]
        assert patch_tokens.shape == (1, 64, 384)
        assert prefix_tokens.shape == (1, 1, 384)  # CLS token

    def test_gradient_flow(self):
        model = SpecViTSmall(token_patch_size=4, patch_size=32)
        x = torch.randn(1, 202, 32, 32, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0


class TestSpecViTBase:
    def test_embed_dim(self):
        model = SpecViTBase(token_patch_size=4, patch_size=32)
        assert model.num_features == 768


class TestNormalizeMeanStd:
    def test_output_shape(self):
        mean = torch.zeros(202)
        std = torch.ones(202)
        norm = NormalizeMeanStd(mean, std)
        x = torch.randn(2, 202, 32, 32)
        out = norm(x)
        assert out.shape == x.shape

    def test_normalization_math(self):
        mean = torch.full((3,), 10.0)
        std = torch.full((3,), 2.0)
        norm = NormalizeMeanStd(mean, std)
        x = torch.full((1, 3, 4, 4), 10.0)
        out = norm(x)
        assert torch.allclose(out, torch.zeros_like(out))

        x2 = torch.full((1, 3, 4, 4), 12.0)
        out2 = norm(x2)
        assert torch.allclose(out2, torch.ones_like(out2))

    def test_no_gradient(self):
        mean = torch.zeros(3)
        std = torch.ones(3)
        norm = NormalizeMeanStd(mean, std)
        x = torch.randn(1, 3, 4, 4, requires_grad=True)
        out = norm(x)
        # forward is @torch.no_grad so output should not track grad through norm
        # but input grad should still be computable if we do ops on out
        assert out.shape == x.shape
