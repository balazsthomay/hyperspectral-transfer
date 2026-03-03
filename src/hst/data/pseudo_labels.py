"""Pseudo-label generators for downstream tasks.

These produce noisy binary labels from spectral indices, suitable for
demonstrating transfer learning methodology. Not meant for production use.

Supported tasks:
- Vegetation stress: NDVI-based (red ~680nm vs NIR ~800nm)
- Algal bloom: NDWI + chlorophyll index on water pixels
"""

from __future__ import annotations

import torch
from torch import Tensor

from hst.data.band_wavelengths import find_nearest_band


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
