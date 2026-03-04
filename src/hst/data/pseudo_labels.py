"""Pseudo-label generators for downstream tasks.

These produce noisy binary labels from spectral indices, suitable for
demonstrating transfer learning methodology. Not meant for production use.

Supported tasks:
- Vegetation stress: NDVI-based (red ~680nm vs NIR ~800nm)
- Algal bloom: NDWI + chlorophyll index on water pixels
- Crop type: CDL (Cropland Data Layer) majority class from raster labels
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from hst.data.band_wavelengths import find_nearest_band


# ── CDL class grouping ──────────────────────────────────────────────────────

# Map CDL codes to 5-class scheme for crop type classification.
# Classes chosen for spectral diversity and sufficient sample counts.
CDL_CLASS_NAMES = {
    0: "Corn",
    1: "Soybeans",
    2: "Tree Crops",
    3: "Grassland",
    4: "Forest",
}
NUM_CDL_CLASSES = len(CDL_CLASS_NAMES)

# CDL code → grouped class index
CDL_CODE_TO_CLASS: dict[int, int] = {
    # Corn
    1: 0,
    # Soybeans
    5: 1,
    # Tree crops (almonds, pistachios, walnuts, grapes, citrus)
    75: 2, 204: 2, 76: 2, 69: 2, 72: 2,
    # Grassland / Pasture
    176: 3,
    # Forest (deciduous, evergreen, mixed)
    141: 4, 142: 4, 143: 4,
}

INVALID_LABEL = -1


class CDLLabeler:
    """Assigns crop type labels from CDL raster files.

    Reads a corresponding CDL GeoTIFF and computes the majority class
    per patch, mapped to a 5-class grouping.

    The CDL directory must mirror the EnMAP directory structure:
    ``cdl_root/{scene_id}/{patch_id}.tif``.

    Args:
        cdl_root: Root directory of CDL label rasters.
        enmap_root: Root directory of EnMAP images (to compute relative paths).
        min_coverage: Minimum fraction of patch pixels that must belong to
            a known class. Patches below this are labeled as invalid (-1).
    """

    def __init__(
        self,
        cdl_root: str | Path,
        enmap_root: str | Path,
        min_coverage: float = 0.5,
    ) -> None:
        self.cdl_root = Path(cdl_root)
        self.enmap_root = Path(enmap_root)
        self.min_coverage = min_coverage

    def __call__(self, image: Tensor, path: Path) -> Tensor:
        """Compute majority-class label for a patch.

        Args:
            image: Unused (labels come from CDL raster).
            path: Path to the EnMAP image file.

        Returns:
            Scalar int tensor: class index (0-4) or -1 if invalid.
        """
        path = Path(path)
        # Map enmap path to cdl path: .../enmap/scene_id/patch.tif → .../cdl/scene_id/patch.tif
        relative = path.relative_to(self.enmap_root)
        cdl_path = self.cdl_root / relative

        if not cdl_path.exists():
            return torch.tensor(INVALID_LABEL)

        import rasterio

        with rasterio.open(cdl_path) as src:
            cdl_data = src.read(1)  # (H, W) int16

        return _majority_class(cdl_data, self.min_coverage)


def _majority_class(cdl_data: np.ndarray, min_coverage: float) -> Tensor:
    """Compute majority CDL class for a patch.

    Args:
        cdl_data: 2D array of CDL codes.
        min_coverage: Minimum fraction of pixels in a known class.

    Returns:
        Scalar tensor: class index or -1 if below coverage threshold.
    """
    total_pixels = cdl_data.size

    # Map CDL codes to our class indices
    best_class = INVALID_LABEL
    best_count = 0

    for code, cls_idx in CDL_CODE_TO_CLASS.items():
        count = int((cdl_data == code).sum())
        if count > best_count:
            best_count = count
            best_class = cls_idx

    if best_count / total_pixels < min_coverage:
        return torch.tensor(INVALID_LABEL)

    return torch.tensor(best_class)


# ── Dataset-compatible labeler factories ────────────────────────────────────

def make_vegetation_stress_labeler(
    ndvi_threshold: float = 0.3,
) -> Callable[[Tensor, Path], Tensor]:
    """Create a dataset-compatible vegetation stress labeler.

    Returns -1 for patches without enough vegetation.
    """
    inner = VegetationStressLabeler(ndvi_threshold=ndvi_threshold)

    def _label(image: Tensor, path: Path) -> Tensor:
        result = inner(image)
        if not result["valid"]:
            return torch.tensor(INVALID_LABEL)
        return result["label"]

    return _label


# ── Detailed labelers (for analysis, return dicts) ──────────────────────────


class VegetationStressLabeler:
    """Binary vegetation stress labels from NDVI.

    NDVI = (NIR - Red) / (NIR + Red + eps)
    Stressed vegetation has lower NDVI (0.2-0.4 range).

    Args:
        ndvi_threshold: Pixels below this are labeled stressed (1).
            Default 0.3 is a common stress indicator.
        red_nm: Center wavelength for red band.
        nir_nm: Center wavelength for NIR band.
    """

    def __init__(
        self,
        ndvi_threshold: float = 0.3,
        red_nm: float = 680.0,
        nir_nm: float = 800.0,
    ) -> None:
        self.ndvi_threshold = ndvi_threshold
        self.red_band = find_nearest_band(red_nm)
        self.nir_band = find_nearest_band(nir_nm)

    def __call__(self, image: Tensor) -> dict[str, Tensor]:
        """Generate vegetation stress label for a patch.

        Args:
            image: Tensor of shape ``(bands, H, W)``, raw reflectance (not normalized).

        Returns:
            Dict with:
            - ``"label"``: Binary int tensor, 1 = stressed, 0 = healthy.
                Patch-level label (majority vote over spatial dims).
            - ``"ndvi"``: NDVI map of shape ``(H, W)``.
            - ``"valid"``: Bool, True if patch has enough vegetation (NDVI > 0.1).
        """
        red = image[self.red_band]
        nir = image[self.nir_band]
        ndvi = (nir - red) / (nir + red + 1e-8)

        # Vegetation mask: NDVI > 0.1 indicates some vegetation
        veg_mask = ndvi > 0.1
        veg_fraction = veg_mask.float().mean()

        # Need at least 10% vegetation to be a valid sample
        valid = veg_fraction > 0.1

        if valid:
            # Mean NDVI over vegetated pixels
            mean_ndvi = ndvi[veg_mask].mean()
            label = torch.tensor(1 if mean_ndvi < self.ndvi_threshold else 0)
        else:
            label = torch.tensor(0)

        return {"label": label, "ndvi": ndvi, "valid": valid}


class AlgalBloomLabeler:
    """Binary algal bloom labels from NDWI and chlorophyll index.

    Uses NDWI to identify water pixels, then checks chlorophyll
    absorption strength as a bloom indicator.

    NDWI = (Green - NIR) / (Green + NIR + eps)
    Chlorophyll index = NIR / Red - 1

    Args:
        ndwi_threshold: Pixels above this are water. Default 0.0.
        chlorophyll_threshold: Water pixels above this indicate bloom.
        green_nm: Center wavelength for green band.
        red_nm: Center wavelength for red band.
        nir_nm: Center wavelength for NIR band.
    """

    def __init__(
        self,
        ndwi_threshold: float = 0.0,
        chlorophyll_threshold: float = 1.0,
        green_nm: float = 560.0,
        red_nm: float = 680.0,
        nir_nm: float = 800.0,
    ) -> None:
        self.ndwi_threshold = ndwi_threshold
        self.chlorophyll_threshold = chlorophyll_threshold
        self.green_band = find_nearest_band(green_nm)
        self.red_band = find_nearest_band(red_nm)
        self.nir_band = find_nearest_band(nir_nm)

    def __call__(self, image: Tensor) -> dict[str, Tensor]:
        """Generate algal bloom label for a patch.

        Args:
            image: Tensor of shape ``(bands, H, W)``, raw reflectance.

        Returns:
            Dict with:
            - ``"label"``: Binary int tensor, 1 = bloom, 0 = no bloom.
            - ``"ndwi"``: NDWI map of shape ``(H, W)``.
            - ``"valid"``: Bool, True if patch has enough water (NDWI > threshold).
        """
        green = image[self.green_band]
        red = image[self.red_band]
        nir = image[self.nir_band]

        ndwi = (green - nir) / (green + nir + 1e-8)

        # Water mask
        water_mask = ndwi > self.ndwi_threshold
        water_fraction = water_mask.float().mean()

        # Need at least 10% water
        valid = water_fraction > 0.1

        if valid:
            # Chlorophyll index on water pixels
            chlorophyll_idx = nir[water_mask] / (red[water_mask] + 1e-8) - 1
            mean_chlorophyll = chlorophyll_idx.mean()
            label = torch.tensor(
                1 if mean_chlorophyll > self.chlorophyll_threshold else 0
            )
        else:
            label = torch.tensor(0)

        return {"label": label, "ndwi": ndwi, "valid": valid}
