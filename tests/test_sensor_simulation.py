"""Tests for sensor simulation modules."""

import numpy as np
import torch
import pytest

from hst.data.sensor_simulation import (
    VNIRRestriction,
    SpectralDegradation,
    simulate_hyperfield,
)
from hst.data.band_wavelengths import ENMAP_WAVELENGTHS_NM, NUM_BANDS


class TestVNIRRestriction:
    @pytest.fixture
    def vnir(self):
        return VNIRRestriction(low_nm=475.0, high_nm=950.0)

    def test_band_count(self, vnir):
        assert 40 < vnir.num_bands < 80

    def test_wavelength_range(self, vnir):
        assert vnir.wavelengths.min() >= 475.0
        assert vnir.wavelengths.max() <= 950.0

    def test_output_shape_3d(self, vnir):
        image = torch.randn(NUM_BANDS, 32, 32)
        out = vnir(image)
        assert out.shape == (vnir.num_bands, 32, 32)

    def test_output_shape_4d(self, vnir):
        image = torch.randn(2, NUM_BANDS, 32, 32)
        out = vnir(image)
        assert out.shape == (2, vnir.num_bands, 32, 32)

    def test_values_are_subset(self, vnir):
        """Output values should be exact subsets of input."""
        image = torch.randn(NUM_BANDS, 8, 8)
        out = vnir(image)
        for i, band_idx in enumerate(vnir.band_indices):
            assert torch.equal(out[i], image[band_idx])


class TestSpectralDegradation:
    def test_output_shape_3d(self):
        deg = SpectralDegradation(fwhm_nm=25.0)
        image = torch.randn(NUM_BANDS, 16, 16)
        out = deg(image)
        assert out.shape == image.shape

    def test_output_shape_4d(self):
        deg = SpectralDegradation(fwhm_nm=25.0)
        image = torch.randn(2, NUM_BANDS, 16, 16)
        out = deg(image)
        assert out.shape == image.shape

    def test_kernel_rows_sum_to_one(self):
        deg = SpectralDegradation(fwhm_nm=25.0)
        row_sums = deg._kernel.sum(dim=1)
        assert torch.allclose(row_sums, torch.ones(NUM_BANDS), atol=1e-5)

    def test_smoothing_effect(self):
        """Degraded signal should have lower variance (smoothing)."""
        deg = SpectralDegradation(fwhm_nm=50.0)
        # Create a signal with sharp spectral features
        image = torch.randn(NUM_BANDS, 8, 8)
        out = deg(image)
        # Spectral variance should decrease
        in_var = image[:, 0, 0].var()
        out_var = out[:, 0, 0].var()
        assert out_var < in_var

    def test_identity_with_zero_fwhm(self):
        """Very narrow FWHM should approximate identity."""
        deg = SpectralDegradation(fwhm_nm=0.01)
        image = torch.randn(NUM_BANDS, 4, 4)
        out = deg(image)
        assert torch.allclose(out, image, atol=1e-4)

    def test_custom_wavelengths(self):
        wl = np.linspace(500, 900, 50)
        deg = SpectralDegradation(fwhm_nm=25.0, source_wavelengths=wl)
        image = torch.randn(50, 8, 8)
        out = deg(image)
        assert out.shape == (50, 8, 8)


class TestSimulateHyperfield:
    def test_output_shape(self):
        image = torch.randn(NUM_BANDS, 16, 16)
        out = simulate_hyperfield(image)
        vnir = VNIRRestriction()
        assert out.shape[0] == vnir.num_bands
        assert out.shape[1:] == (16, 16)

    def test_batch_output(self):
        image = torch.randn(2, NUM_BANDS, 16, 16)
        out = simulate_hyperfield(image)
        vnir = VNIRRestriction()
        assert out.shape == (2, vnir.num_bands, 16, 16)
