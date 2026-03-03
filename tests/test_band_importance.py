"""Tests for band importance attribution methods."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pytest

from hst.analysis.band_importance import IntegratedGradientsAttribution, AblationAttribution


def _make_loader(n=16, n_bands=20, spatial=4, batch_size=8):
    """Create a simple dict-style data loader."""
    class DS:
        def __init__(self):
            self.images = torch.randn(n, n_bands, spatial, spatial)
            self.labels = torch.randint(0, 2, (n,))

        def __len__(self):
            return n

        def __getitem__(self, idx):
            return {"image": self.images[idx], "label": self.labels[idx]}

    return DataLoader(DS(), batch_size=batch_size)


class TestIntegratedGradients:
    def test_output_shape(self):
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(20, 2),
        )
        ig = IntegratedGradientsAttribution(model, n_steps=5)
        images = torch.randn(4, 20, 4, 4)
        attr = ig.attribute_batch(images)
        assert attr.shape == (20,)

    def test_nonnegative(self):
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(20, 2),
        )
        ig = IntegratedGradientsAttribution(model, n_steps=5)
        images = torch.randn(4, 20, 4, 4)
        attr = ig.attribute_batch(images)
        assert (attr >= 0).all()

    def test_sensitive_band_has_higher_importance(self):
        """A linear model that only uses band 5 should attribute high importance to it."""
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(20, 2),
        )
        # Set weights to only respond to band 5
        with torch.no_grad():
            model[-1].weight.zero_()
            model[-1].weight[0, 5] = 10.0  # Class 0 driven by band 5
            model[-1].weight[1, 5] = -10.0
            model[-1].bias.zero_()

        ig = IntegratedGradientsAttribution(model, n_steps=20)
        images = torch.randn(8, 20, 4, 4)
        attr = ig.attribute_batch(images)
        # Band 5 should have the highest attribution
        assert attr.argmax() == 5

    def test_dataset_attribution_sums_to_one(self):
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(20, 2),
        )
        ig = IntegratedGradientsAttribution(model, n_steps=5)
        loader = _make_loader()
        attr = ig.attribute_dataset(loader)
        assert abs(attr.sum().item() - 1.0) < 0.01


class TestAblation:
    def test_output_shape(self):
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(20, 2),
        )
        ablation = AblationAttribution(model, nn.CrossEntropyLoss(), window_size=5, stride=5)
        loader = _make_loader()
        attr = ablation.attribute_dataset(loader)
        assert attr.shape == (20,)

    def test_nonnegative(self):
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(20, 2),
        )
        ablation = AblationAttribution(model, nn.CrossEntropyLoss(), window_size=5, stride=5)
        loader = _make_loader()
        attr = ablation.attribute_dataset(loader)
        assert (attr >= 0).all()

    def test_sums_to_about_one(self):
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(20, 2),
        )
        ablation = AblationAttribution(model, nn.CrossEntropyLoss(), window_size=5, stride=5)
        loader = _make_loader()
        attr = ablation.attribute_dataset(loader)
        assert abs(attr.sum().item() - 1.0) < 0.1 or attr.sum().item() == 0.0
