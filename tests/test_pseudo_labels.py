"""Tests for pseudo-label generators."""

import torch
import pytest

from hst.data.pseudo_labels import VegetationStressLabeler, AlgalBloomLabeler
from hst.data.band_wavelengths import NUM_BANDS


class TestVegetationStressLabeler:
    @pytest.fixture
    def labeler(self):
        return VegetationStressLabeler(ndvi_threshold=0.3)

    def test_healthy_vegetation(self, labeler):
        """High NDVI (high NIR, low red) → healthy (label=0)."""
        image = torch.zeros(NUM_BANDS, 32, 32)
        image[labeler.red_band] = 0.05  # Low red reflectance
        image[labeler.nir_band] = 0.5  # High NIR reflectance
        result = labeler(image)
        # NDVI ≈ (0.5 - 0.05) / (0.5 + 0.05) ≈ 0.818 > 0.3
        assert result["valid"]
        assert result["label"].item() == 0

    def test_stressed_vegetation(self, labeler):
        """Low NDVI → stressed (label=1)."""
        image = torch.zeros(NUM_BANDS, 32, 32)
        image[labeler.red_band] = 0.3  # High red
        image[labeler.nir_band] = 0.35  # Low NIR
        result = labeler(image)
        # NDVI ≈ (0.35 - 0.3) / (0.35 + 0.3) ≈ 0.077 — but need NDVI > 0.1 for veg mask
        # This won't have enough vegetation
        # Let's make it clearer
        image[labeler.nir_band] = 0.4
        result = labeler(image)
        # NDVI ≈ (0.4 - 0.3) / (0.4 + 0.3) ≈ 0.143
        # veg_mask: NDVI > 0.1 → True, mean_ndvi ≈ 0.143 < 0.3 → stressed
        assert result["label"].item() == 1

    def test_no_vegetation(self, labeler):
        """All zeros → no vegetation, invalid."""
        image = torch.zeros(NUM_BANDS, 32, 32)
        result = labeler(image)
        assert not result["valid"]

    def test_ndvi_shape(self, labeler):
        image = torch.rand(NUM_BANDS, 16, 16)
        result = labeler(image)
        assert result["ndvi"].shape == (16, 16)

    def test_custom_threshold(self):
        labeler = VegetationStressLabeler(ndvi_threshold=0.5)
        image = torch.zeros(NUM_BANDS, 32, 32)
        image[labeler.red_band] = 0.1
        image[labeler.nir_band] = 0.3
        result = labeler(image)
        # NDVI ≈ (0.3 - 0.1)/(0.3 + 0.1) = 0.5 — borderline
        # With threshold=0.5, mean_ndvi=0.5 is NOT < 0.5, so healthy
        assert result["label"].item() == 0


class TestAlgalBloomLabeler:
    @pytest.fixture
    def labeler(self):
        return AlgalBloomLabeler(ndwi_threshold=0.0, chlorophyll_threshold=1.0)

    def test_water_with_bloom(self, labeler):
        """Water pixels with high chlorophyll index → bloom."""
        image = torch.zeros(NUM_BANDS, 32, 32)
        image[labeler.green_band] = 0.3  # Green > NIR for water
        image[labeler.nir_band] = 0.1
        image[labeler.red_band] = 0.02  # Very low red → high NIR/red ratio
        result = labeler(image)
        # NDWI = (0.3 - 0.1)/(0.3 + 0.1) = 0.5 > 0 → water
        # chlorophyll = 0.1/0.02 - 1 = 4.0 > 1.0 → bloom
        assert result["valid"]
        assert result["label"].item() == 1

    def test_water_no_bloom(self, labeler):
        """Water pixels with low chlorophyll → no bloom."""
        image = torch.zeros(NUM_BANDS, 32, 32)
        image[labeler.green_band] = 0.3
        image[labeler.nir_band] = 0.1
        image[labeler.red_band] = 0.2  # Higher red → lower chlorophyll index
        result = labeler(image)
        # chlorophyll = 0.1/0.2 - 1 = -0.5 < 1.0 → no bloom
        assert result["valid"]
        assert result["label"].item() == 0

    def test_no_water(self, labeler):
        """No water pixels → invalid."""
        image = torch.zeros(NUM_BANDS, 32, 32)
        image[labeler.green_band] = 0.1
        image[labeler.nir_band] = 0.5  # NIR > Green → land
        result = labeler(image)
        assert not result["valid"]

    def test_ndwi_shape(self, labeler):
        image = torch.rand(NUM_BANDS, 16, 16)
        result = labeler(image)
        assert result["ndwi"].shape == (16, 16)
