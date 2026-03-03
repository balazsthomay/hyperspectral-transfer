"""Tests for band wavelength mapping and helpers."""

import numpy as np

from hst.data.band_wavelengths import (
    ENMAP_WAVELENGTHS_NM,
    NUM_BANDS,
    find_nearest_band,
    find_bands_in_range,
    SPECTRAL_FEATURES,
)


class TestWavelengthArray:
    def test_num_bands(self):
        assert NUM_BANDS == 202
        assert len(ENMAP_WAVELENGTHS_NM) == 202

    def test_monotonically_increasing(self):
        diffs = np.diff(ENMAP_WAVELENGTHS_NM)
        assert np.all(diffs > 0)

    def test_wavelength_range(self):
        assert ENMAP_WAVELENGTHS_NM[0] >= 400
        assert ENMAP_WAVELENGTHS_NM[0] <= 430
        assert ENMAP_WAVELENGTHS_NM[-1] >= 2200
        assert ENMAP_WAVELENGTHS_NM[-1] <= 2250


class TestFindNearestBand:
    def test_exact_match(self):
        # First wavelength
        idx = find_nearest_band(ENMAP_WAVELENGTHS_NM[0])
        assert idx == 0

    def test_approximate_red(self):
        idx = find_nearest_band(680.0)
        wl = ENMAP_WAVELENGTHS_NM[idx]
        assert abs(wl - 680.0) < 10.0

    def test_approximate_nir(self):
        idx = find_nearest_band(800.0)
        wl = ENMAP_WAVELENGTHS_NM[idx]
        assert abs(wl - 800.0) < 10.0

    def test_boundary_low(self):
        idx = find_nearest_band(300.0)  # Below range
        assert idx == 0

    def test_boundary_high(self):
        idx = find_nearest_band(3000.0)  # Above range
        assert idx == NUM_BANDS - 1


class TestFindBandsInRange:
    def test_vnir_range(self):
        bands = find_bands_in_range(475.0, 950.0)
        assert len(bands) > 40
        assert len(bands) < 100
        # All selected wavelengths should be in range
        for idx in bands:
            assert 475.0 <= ENMAP_WAVELENGTHS_NM[idx] <= 950.0

    def test_narrow_range(self):
        bands = find_bands_in_range(680.0, 690.0)
        assert len(bands) >= 1
        for idx in bands:
            assert 680.0 <= ENMAP_WAVELENGTHS_NM[idx] <= 690.0

    def test_empty_range(self):
        bands = find_bands_in_range(1180.0, 1200.0)
        # Gap between VNIR and SWIR — may be empty or have 1-2 bands
        for idx in bands:
            assert 1180.0 <= ENMAP_WAVELENGTHS_NM[idx] <= 1200.0

    def test_full_range(self):
        bands = find_bands_in_range(0.0, 5000.0)
        assert len(bands) == NUM_BANDS


class TestSpectralFeatures:
    def test_known_features_exist(self):
        assert "red_absorption" in SPECTRAL_FEATURES
        assert "red_edge" in SPECTRAL_FEATURES
        assert "green_peak" in SPECTRAL_FEATURES

    def test_feature_wavelengths_in_range(self):
        for name, feat in SPECTRAL_FEATURES.items():
            wl = feat["center_nm"]
            assert 400.0 <= wl <= 2500.0, f"{name} wavelength {wl} out of range"
