"""Tests for pseudo-label generators."""

from pathlib import Path

import numpy as np
import torch
import pytest

from hst.data.pseudo_labels import (
    VegetationStressLabeler,
    AlgalBloomLabeler,
    CDLLabeler,
    _majority_class,
    make_vegetation_stress_labeler,
    INVALID_LABEL,
)
from hst.data.band_wavelengths import NUM_BANDS, find_nearest_band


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


class TestMajorityClass:
    def test_corn_dominant(self):
        cdl = np.full((32, 32), 1, dtype=np.int16)  # All corn
        label = _majority_class(cdl, min_coverage=0.5)
        assert label.item() == 0  # Corn = class 0

    def test_soybeans_dominant(self):
        cdl = np.full((32, 32), 5, dtype=np.int16)
        label = _majority_class(cdl, min_coverage=0.5)
        assert label.item() == 1  # Soybeans = class 1

    def test_grassland(self):
        cdl = np.full((32, 32), 176, dtype=np.int16)
        label = _majority_class(cdl, min_coverage=0.5)
        assert label.item() == 3  # Grassland = class 3

    def test_forest_variants(self):
        """Deciduous, evergreen, mixed all map to Forest (class 4)."""
        for code in [141, 142, 143]:
            cdl = np.full((32, 32), code, dtype=np.int16)
            label = _majority_class(cdl, min_coverage=0.5)
            assert label.item() == 4

    def test_below_coverage_threshold(self):
        """If no known class covers 50%, return invalid."""
        cdl = np.full((32, 32), 999, dtype=np.int16)  # Unknown class
        label = _majority_class(cdl, min_coverage=0.5)
        assert label.item() == INVALID_LABEL

    def test_mixed_patch_majority_wins(self):
        cdl = np.full((32, 32), 176, dtype=np.int16)  # 75% grassland
        cdl[:8, :] = 1  # 25% corn
        label = _majority_class(cdl, min_coverage=0.5)
        assert label.item() == 3  # Grassland wins


class TestCDLLabeler:
    @pytest.fixture
    def cdl_setup(self, tmp_path):
        """Create paired enmap/cdl directory structure."""
        import rasterio
        from rasterio.transform import from_bounds

        enmap_root = tmp_path / "enmap"
        cdl_root = tmp_path / "cdl"

        for scene, code in [("s1", 1), ("s2", 5), ("s3", 176)]:
            # EnMAP image
            ep = enmap_root / scene / "patch.tif"
            ep.parent.mkdir(parents=True, exist_ok=True)
            transform = from_bounds(0, 0, 1, 1, 32, 32)
            with rasterio.open(
                ep, "w", driver="GTiff", height=32, width=32,
                count=202, dtype="float32", transform=transform,
            ) as dst:
                dst.write(np.random.rand(202, 32, 32).astype(np.float32))

            # CDL label
            cp = cdl_root / scene / "patch.tif"
            cp.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(
                cp, "w", driver="GTiff", height=32, width=32,
                count=1, dtype="int16", transform=transform,
            ) as dst:
                dst.write(np.full((1, 32, 32), code, dtype=np.int16))

        return enmap_root, cdl_root

    def test_labels_correct(self, cdl_setup):
        enmap_root, cdl_root = cdl_setup
        labeler = CDLLabeler(cdl_root, enmap_root)

        dummy_image = torch.zeros(202, 32, 32)
        # Corn
        label = labeler(dummy_image, enmap_root / "s1" / "patch.tif")
        assert label.item() == 0
        # Soybeans
        label = labeler(dummy_image, enmap_root / "s2" / "patch.tif")
        assert label.item() == 1
        # Grassland
        label = labeler(dummy_image, enmap_root / "s3" / "patch.tif")
        assert label.item() == 3

    def test_missing_cdl_file(self, cdl_setup):
        enmap_root, cdl_root = cdl_setup
        labeler = CDLLabeler(cdl_root, enmap_root)
        label = labeler(torch.zeros(202, 32, 32), enmap_root / "missing" / "x.tif")
        assert label.item() == INVALID_LABEL


class TestMakeVegetationStressLabeler:
    def test_returns_tensor(self):
        labeler = make_vegetation_stress_labeler(ndvi_threshold=0.3)
        image = torch.zeros(NUM_BANDS, 32, 32)
        image[find_nearest_band(680.0)] = 0.05
        image[find_nearest_band(800.0)] = 0.5
        label = labeler(image, Path("/dummy"))
        assert isinstance(label, torch.Tensor)
        assert label.shape == ()  # scalar

    def test_invalid_returns_negative(self):
        labeler = make_vegetation_stress_labeler()
        image = torch.zeros(NUM_BANDS, 32, 32)  # No vegetation
        label = labeler(image, Path("/dummy"))
        assert label.item() == INVALID_LABEL
