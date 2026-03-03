"""Tests for model factory."""

import torch
import pytest

from hst.models.factory import build_model, DownstreamModel
from hst.models.heads import LinearProbeHead, MLPHead, AnomalyHead


class TestBuildModel:
    def test_linear_probe(self):
        model = build_model(
            task="vegetation_stress", head_type="linear",
            frozen=True, num_classes=2,
        )
        assert isinstance(model, DownstreamModel)
        assert isinstance(model.head, LinearProbeHead)

    def test_mlp_head(self):
        model = build_model(
            task="algal_bloom", head_type="mlp",
            frozen=True, num_classes=2,
        )
        assert isinstance(model.head, MLPHead)

    def test_anomaly_head(self):
        model = build_model(task="anomaly", head_type="anomaly", frozen=True)
        assert isinstance(model.head, AnomalyHead)

    def test_anomaly_task_overrides_head_type(self):
        model = build_model(task="anomaly", head_type="linear", frozen=True)
        assert isinstance(model.head, AnomalyHead)

    def test_unknown_head_type(self):
        with pytest.raises(ValueError, match="Unknown head_type"):
            build_model(task="vegetation_stress", head_type="transformer")

    def test_forward_pass(self):
        from hst.models.encoder import SpectralEncoder

        encoder = SpectralEncoder(frozen=True, patch_size=32, token_patch_size=4)
        model = build_model(
            task="vegetation_stress", head_type="linear",
            frozen=True, num_classes=2, encoder=encoder,
        )
        x = torch.randn(1, 202, 32, 32)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 2)
