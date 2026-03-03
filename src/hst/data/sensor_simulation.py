"""Sensor simulation for cross-sensor transfer experiments.

Simulates Kuva Space Hyperfield sensor characteristics on EnMAP data:
1. VNIR restriction: subset to 475–950 nm
2. Spectral degradation: convolve with Gaussian kernels (FWHM ~25nm)
   to simulate Hyperfield's 20–30nm spectral bandwidth
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from hst.data.band_wavelengths import ENMAP_WAVELENGTHS_NM, find_bands_in_range


class VNIRRestriction:
    """Restrict to VNIR wavelength range (475–950 nm).

    Kuva Space Hyperfield operates in this range. This simulates
    dropping all SWIR bands.

    Args:
        low_nm: Lower bound of VNIR range.
        high_nm: Upper bound of VNIR range.
    """

    def __init__(self, low_nm: float = 475.0, high_nm: float = 950.0) -> None:
        self.band_indices = find_bands_in_range(low_nm, high_nm)
        self.wavelengths = ENMAP_WAVELENGTHS_NM[self.band_indices]

    @property
    def num_bands(self) -> int:
        return len(self.band_indices)

    def __call__(self, image: Tensor) -> Tensor:
        """Subset image to VNIR bands.

        Args:
            image: Tensor of shape ``(202, H, W)`` or ``(B, 202, H, W)``.

        Returns:
            Tensor with only VNIR bands along the spectral dimension.
        """
        indices = torch.from_numpy(self.band_indices).long()
        if image.ndim == 3:
            return image[indices]
        return image[:, indices]


class SpectralDegradation:
    """Simulate lower spectral resolution via Gaussian convolution.

    Convolves along the spectral axis with Gaussian kernels to simulate
    a sensor with broader spectral response functions (e.g., 20–30nm FWHM
    vs EnMAP's ~6.5nm).

    Args:
        fwhm_nm: Full width at half maximum of the Gaussian kernel in nm.
        source_wavelengths: Wavelength array for the input bands.
            Defaults to full EnMAP 202-band set.
    """

    def __init__(
        self,
        fwhm_nm: float = 25.0,
        source_wavelengths: np.ndarray | None = None,
    ) -> None:
        if source_wavelengths is None:
            source_wavelengths = ENMAP_WAVELENGTHS_NM
        self.source_wavelengths = source_wavelengths
        self.fwhm_nm = fwhm_nm

        # Build Gaussian convolution matrix
        sigma = fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        n_bands = len(source_wavelengths)
        # Each output band is a weighted average of neighboring input bands
        kernel = np.zeros((n_bands, n_bands), dtype=np.float64)
        for i in range(n_bands):
            weights = np.exp(
                -0.5 * ((source_wavelengths - source_wavelengths[i]) / sigma) ** 2
            )
            weights /= weights.sum()
            kernel[i] = weights

        # Store as 1D conv weight: (out_channels, 1, kernel_size) isn't right
        # since kernel is full NxN. Use matrix multiply instead.
        self._kernel = torch.from_numpy(kernel).float()

    def __call__(self, image: Tensor) -> Tensor:
        """Apply spectral degradation.

        Args:
            image: Tensor of shape ``(bands, H, W)`` or ``(B, bands, H, W)``.

        Returns:
            Spectrally degraded tensor with same shape.
        """
        kernel = self._kernel.to(image.device)

        if image.ndim == 3:
            # (bands, H, W) -> (H*W, bands) @ kernel.T -> (H*W, bands) -> (bands, H, W)
            bands, h, w = image.shape
            flat = image.reshape(bands, h * w).T  # (H*W, bands)
            degraded = flat @ kernel.T  # (H*W, bands)
            return degraded.T.reshape(bands, h, w)
        else:
            # (B, bands, H, W)
            b, bands, h, w = image.shape
            flat = image.reshape(b, bands, h * w).permute(0, 2, 1)  # (B, H*W, bands)
            degraded = flat @ kernel.T  # (B, H*W, bands)
            return degraded.permute(0, 2, 1).reshape(b, bands, h, w)


def simulate_hyperfield(
    image: Tensor,
    vnir_range: tuple[float, float] = (475.0, 950.0),
    fwhm_nm: float = 25.0,
) -> Tensor:
    """Apply full Hyperfield simulation pipeline: VNIR restriction + spectral degradation.

    Args:
        image: Tensor of shape ``(202, H, W)`` or ``(B, 202, H, W)``.
        vnir_range: (low_nm, high_nm) for VNIR restriction.
        fwhm_nm: Gaussian FWHM for spectral degradation.

    Returns:
        Simulated Hyperfield observation (VNIR bands, degraded resolution).
    """
    vnir = VNIRRestriction(low_nm=vnir_range[0], high_nm=vnir_range[1])
    restricted = vnir(image)

    degradation = SpectralDegradation(
        fwhm_nm=fwhm_nm, source_wavelengths=vnir.wavelengths
    )
    return degradation(restricted)
