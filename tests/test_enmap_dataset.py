"""Tests for EnMAP dataset loader."""

import numpy as np
import pytest
import torch

from hst.data.enmap_dataset import EnMAPDataset, _deterministic_split


@pytest.fixture
def fake_tif_dir(tmp_path):
    """Create fake GeoTIFF files using rasterio."""
    import rasterio
    from rasterio.transform import from_bounds

    for i in range(20):
        path = tmp_path / f"patch_{i:04d}.tif"
        data = np.random.rand(202, 32, 32).astype(np.float32)
        transform = from_bounds(0, 0, 1, 1, 32, 32)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=32,
            width=32,
            count=202,
            dtype="float32",
            transform=transform,
        ) as dst:
            dst.write(data)

    return tmp_path


class TestDeterministicSplit:
    def test_reproducible(self, tmp_path):
        p = tmp_path / "test.tif"
        split1 = _deterministic_split(p, 0.7, 0.15)
        split2 = _deterministic_split(p, 0.7, 0.15)
        assert split1 == split2

    def test_valid_splits(self, tmp_path):
        for i in range(100):
            p = tmp_path / f"file_{i}.tif"
            split = _deterministic_split(p, 0.7, 0.15)
            assert split in ("train", "val", "test")

    def test_approximate_distribution(self, tmp_path):
        splits = {"train": 0, "val": 0, "test": 0}
        n = 1000
        for i in range(n):
            p = tmp_path / f"file_{i}.tif"
            splits[_deterministic_split(p, 0.7, 0.15)] += 1
        # Allow 10% tolerance
        assert abs(splits["train"] / n - 0.7) < 0.1
        assert abs(splits["val"] / n - 0.15) < 0.1
        assert abs(splits["test"] / n - 0.15) < 0.1


class TestEnMAPDataset:
    def test_loads_all(self, fake_tif_dir):
        ds = EnMAPDataset(fake_tif_dir, split="all")
        assert len(ds) == 20

    def test_split_sums(self, fake_tif_dir):
        train = EnMAPDataset(fake_tif_dir, split="train")
        val = EnMAPDataset(fake_tif_dir, split="val")
        test = EnMAPDataset(fake_tif_dir, split="test")
        assert len(train) + len(val) + len(test) == 20

    def test_item_shape(self, fake_tif_dir):
        ds = EnMAPDataset(fake_tif_dir, split="all")
        item = ds[0]
        assert item["image"].shape == (202, 32, 32)
        assert isinstance(item["path"], str)

    def test_normalization(self, fake_tif_dir):
        mean = np.zeros(202, dtype=np.float32)
        std = np.ones(202, dtype=np.float32)
        ds = EnMAPDataset(fake_tif_dir, split="all", mean=mean, std=std)
        item = ds[0]
        # With mean=0, std=1, output should equal input
        assert item["image"].dtype == torch.float32

    def test_normalization_math(self, fake_tif_dir):
        mean = np.full(202, 0.5, dtype=np.float32)
        std = np.full(202, 0.25, dtype=np.float32)
        ds_raw = EnMAPDataset(fake_tif_dir, split="all")
        ds_norm = EnMAPDataset(fake_tif_dir, split="all", mean=mean, std=std)

        raw = ds_raw[0]["image"]
        normed = ds_norm[0]["image"]
        expected = (raw - 0.5) / 0.25
        assert torch.allclose(normed, expected, atol=1e-5)

    def test_empty_dir(self, tmp_path):
        ds = EnMAPDataset(tmp_path, split="all")
        assert len(ds) == 0
