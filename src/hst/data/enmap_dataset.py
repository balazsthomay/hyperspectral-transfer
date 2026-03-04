"""EnMAP GeoTIFF patch dataset for SpectralEarth pretrained models.

Loads 128x128 EnMAP L2A patches (202 bands) from GeoTIFF files,
applies z-score normalization using SpectralEarth's precomputed
per-band mean/std, and provides deterministic train/val/test splits.

Supports both flat and nested directory structures:
- Flat: ``root/*.tif``
- Nested: ``root/{scene_id}/{patch_id}.tif`` (SpectralEarth format)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from hst.data.band_wavelengths import NUM_BANDS


class Labeler(Protocol):
    """Protocol for patch labelers."""

    def __call__(self, image: Tensor, path: Path) -> Tensor: ...


def _deterministic_split(file_path: Path, train: float, val: float) -> str:
    """Assign a file to train/val/test based on its name hash.

    Uses MD5 of the filename (not content) for speed and reproducibility.
    The hash is mapped to [0, 1) and compared against cumulative thresholds.

    Args:
        file_path: Path to the file.
        train: Fraction for training set.
        val: Fraction for validation set.

    Returns:
        One of ``"train"``, ``"val"``, ``"test"``.
    """
    h = hashlib.md5(file_path.name.encode()).hexdigest()
    value = int(h[:8], 16) / 0xFFFFFFFF
    if value < train:
        return "train"
    elif value < train + val:
        return "val"
    return "test"


def _find_tif_files(root: Path) -> list[Path]:
    """Find .tif files in flat or nested directory structure."""
    # Try flat first
    files = sorted(root.glob("*.tif"))
    if not files:
        files = sorted(root.glob("*.tiff"))
    # Try nested (scene_id/patch_id.tif)
    if not files:
        files = sorted(root.glob("**/*.tif"))
    if not files:
        files = sorted(root.glob("**/*.tiff"))
    return files


class EnMAPDataset(Dataset):
    """Dataset loading EnMAP GeoTIFF patches.

    Each GeoTIFF is expected to have shape ``(202, H, W)`` where H, W >= 128.
    Normalization uses precomputed per-band mean/std from SpectralEarth.

    Args:
        root: Directory containing ``.tif`` files (flat or nested).
        split: One of ``"train"``, ``"val"``, ``"test"``, or ``"all"``.
        mean: Per-band mean array of shape ``(202,)`` for z-score normalization.
            If None, no normalization is applied.
        std: Per-band std array of shape ``(202,)`` for z-score normalization.
            If None, no normalization is applied.
        labeler: Callable ``(image, path) -> label_tensor``. Called with raw
            (unnormalized) image so spectral indices work correctly.
            If None, no label is returned.
        train_frac: Fraction of data for training split.
        val_frac: Fraction of data for validation split.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        labeler: Callable[[Tensor, Path], Tensor] | None = None,
        train_frac: float = 0.7,
        val_frac: float = 0.15,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.labeler = labeler

        if mean is not None and std is not None:
            self.mean = torch.from_numpy(mean).float()
            self.std = torch.from_numpy(std).float()
        else:
            self.mean = None
            self.std = None

        all_files = _find_tif_files(self.root)

        if split == "all":
            self.files = all_files
        else:
            self.files = [
                f
                for f in all_files
                if _deterministic_split(f, train_frac, val_frac) == split
            ]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, Tensor | str]:
        """Load a single patch.

        Returns:
            Dict with keys:
            - ``"image"``: Tensor of shape ``(202, H, W)``, normalized if stats provided
            - ``"label"``: Label tensor (only if labeler is set)
            - ``"path"``: String path to the source file
        """
        import rasterio

        path = self.files[idx]
        with rasterio.open(path) as src:
            data = src.read().astype(np.float32)  # (bands, H, W)

        if data.shape[0] != NUM_BANDS:
            raise ValueError(
                f"Expected {NUM_BANDS} bands, got {data.shape[0]} in {path}"
            )

        image = torch.from_numpy(data)

        result: dict[str, Tensor | str] = {"path": str(path)}

        # Compute label from raw (unnormalized) image so spectral indices work
        if self.labeler is not None:
            result["label"] = self.labeler(image, path)

        # Normalize after labeling
        if self.mean is not None and self.std is not None:
            image = (image - self.mean[:, None, None]) / self.std[:, None, None]

        result["image"] = image
        return result
