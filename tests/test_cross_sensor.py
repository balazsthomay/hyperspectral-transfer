"""Tests for cross-sensor experiment runner."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pytest

from hst.analysis.cross_sensor import (
    evaluate_condition,
    run_cross_sensor_experiment,
    CrossSensorResult,
)


def _make_model_and_loader(n_bands=202, n=16, spatial=4, batch_size=8):
    model = nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(n_bands, 2),
    )

    class DS:
        def __init__(self):
            self.images = torch.randn(n, n_bands, spatial, spatial)
            self.labels = torch.randint(0, 2, (n,))

        def __len__(self):
            return n

        def __getitem__(self, idx):
            return {"image": self.images[idx], "label": self.labels[idx]}

    loader = DataLoader(DS(), batch_size=batch_size)
    return model, loader


class TestEvaluateCondition:
    def test_returns_result(self):
        model, loader = _make_model_and_loader()
        result = evaluate_condition(
            model, loader, None, "test", 202, torch.device("cpu")
        )
        assert isinstance(result, CrossSensorResult)
        assert result.condition == "test"
        assert 0.0 <= result.accuracy <= 1.0

    def test_with_transform(self):
        model, loader = _make_model_and_loader()

        class ZeroFirstBand(nn.Module):
            def forward(self, x):
                x = x.clone()
                x[:, 0] = 0
                return x

        result = evaluate_condition(
            model, loader, ZeroFirstBand(), "zeroed", 201, torch.device("cpu")
        )
        assert result.n_bands == 201


class TestRunCrossSensorExperiment:
    def test_returns_three_conditions_without_optimal(self):
        model, loader = _make_model_and_loader()
        results = run_cross_sensor_experiment(model, loader, device=torch.device("cpu"))
        assert len(results) == 3
        conditions = [r.condition for r in results]
        assert "full_spectrum" in conditions
        assert "vnir_only" in conditions
        assert "hyperfield_simulated" in conditions

    def test_returns_four_conditions_with_optimal(self):
        model, loader = _make_model_and_loader()
        optimal = torch.tensor([0, 5, 10, 30, 50])
        results = run_cross_sensor_experiment(
            model, loader, optimal_band_indices=optimal, device=torch.device("cpu")
        )
        assert len(results) == 4
        assert results[-1].condition == "optimal_subset"
        assert results[-1].n_bands == 5

    def test_full_spectrum_has_202_bands(self):
        model, loader = _make_model_and_loader()
        results = run_cross_sensor_experiment(model, loader, device=torch.device("cpu"))
        full = [r for r in results if r.condition == "full_spectrum"][0]
        assert full.n_bands == 202
