"""Cross-sensor transfer experiment runner.

Evaluates model performance under 4 conditions:
(a) Full 202-band EnMAP (upper bound)
(b) VNIR-only (~55 bands)
(c) Hyperfield-simulated (VNIR + spectral degradation)
(d) Optimal band subset from band importance analysis
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from hst.data.sensor_simulation import VNIRRestriction, SpectralDegradation
from hst.training.metrics import accuracy, f1


@dataclass
class CrossSensorResult:
    """Results for one experimental condition."""

    condition: str
    n_bands: int
    accuracy: float = 0.0
    f1_score: float = 0.0


@torch.no_grad()
def evaluate_condition(
    model: nn.Module,
    loader: DataLoader,
    transform: nn.Module | None,
    condition_name: str,
    n_bands: int,
    device: torch.device,
) -> CrossSensorResult:
    """Evaluate model under a single sensor condition.

    Args:
        model: Trained model.
        loader: Data loader with ``"image"`` and ``"label"`` keys.
        transform: Optional transform to apply to images before model.
        condition_name: Name of the condition.
        n_bands: Number of bands after transform.
        device: Device.

    Returns:
        CrossSensorResult with metrics.
    """
    model.eval()
    all_preds = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"]

        if transform is not None:
            images = transform(images)

        logits = model(images)
        all_preds.append(logits.cpu())
        all_labels.append(labels)

    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)

    return CrossSensorResult(
        condition=condition_name,
        n_bands=n_bands,
        accuracy=accuracy(preds, labels),
        f1_score=f1(preds, labels),
    )


def run_cross_sensor_experiment(
    model: nn.Module,
    loader: DataLoader,
    optimal_band_indices: Tensor | None = None,
    device: torch.device | None = None,
) -> list[CrossSensorResult]:
    """Run all 4 cross-sensor conditions.

    Args:
        model: Trained model expecting 202-band input.
        loader: Test data loader with full 202-band images.
        optimal_band_indices: Indices of optimal bands from importance analysis.
        device: Device.

    Returns:
        List of 4 CrossSensorResult objects.
    """
    if device is None:
        device = next(model.parameters()).device

    model = model.to(device)
    results = []

    # (a) Full spectrum
    results.append(
        evaluate_condition(model, loader, None, "full_spectrum", 202, device)
    )

    # (b) VNIR-only
    vnir = VNIRRestriction()

    class VNIRPad(nn.Module):
        """Apply VNIR restriction and zero-pad back to 202 bands."""

        def __init__(self, vnir_restriction: VNIRRestriction):
            super().__init__()
            self.vnir = vnir_restriction

        def forward(self, x: Tensor) -> Tensor:
            out = torch.zeros_like(x)
            indices = torch.from_numpy(self.vnir.band_indices).long()
            if x.ndim == 4:
                out[:, indices] = x[:, indices]
            else:
                out[indices] = x[indices]
            return out

    vnir_pad = VNIRPad(vnir)
    results.append(
        evaluate_condition(model, loader, vnir_pad, "vnir_only", vnir.num_bands, device)
    )

    # (c) Hyperfield simulated (VNIR + degradation)
    class HyperfieldSim(nn.Module):
        """Apply VNIR restriction + spectral degradation, zero-pad to 202."""

        def __init__(self):
            super().__init__()
            self.vnir = VNIRRestriction()
            self.degradation = SpectralDegradation(
                fwhm_nm=25.0, source_wavelengths=self.vnir.wavelengths
            )

        def forward(self, x: Tensor) -> Tensor:
            indices = torch.from_numpy(self.vnir.band_indices).long()
            if x.ndim == 4:
                vnir_data = x[:, indices]
            else:
                vnir_data = x[indices]

            degraded = self.degradation(vnir_data)

            out = torch.zeros_like(x)
            if x.ndim == 4:
                out[:, indices] = degraded
            else:
                out[indices] = degraded
            return out

    hyperfield = HyperfieldSim()
    results.append(
        evaluate_condition(
            model, loader, hyperfield, "hyperfield_simulated", vnir.num_bands, device
        )
    )

    # (d) Optimal band subset
    if optimal_band_indices is not None:
        n_optimal = len(optimal_band_indices)

        class OptimalSubset(nn.Module):
            def __init__(self, indices: Tensor):
                super().__init__()
                self.indices = indices

            def forward(self, x: Tensor) -> Tensor:
                out = torch.zeros_like(x)
                if x.ndim == 4:
                    out[:, self.indices] = x[:, self.indices]
                else:
                    out[self.indices] = x[self.indices]
                return out

        optimal = OptimalSubset(optimal_band_indices)
        results.append(
            evaluate_condition(
                model, loader, optimal, "optimal_subset", n_optimal, device
            )
        )

    return results
