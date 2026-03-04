"""Tests for EnMAP dataset loader."""

import numpy as np
import pytest
import torch
from pathlib import Path

from hst.data.enmap_dataset import EnMAPDataset, _deterministic_split, _find_tif_files


def _write_tif(path, data, count=202, height=32, width=32):
    """Helper to write a GeoTIFF."""
    import rasterio
    from rasterio.transform import from_bounds

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = from_bounds(0, 0, 1, 1, width, height)
    with rasterio.open(
        path, "w", driver="GTiff",
        height=height, width=width, count=count,
        dtype=str(data.dtype), transform=transform,
    ) as dst:
        dst.write(data)


@pytest.fixture
def fake_tif_dir(tmp_path):
    """Create fake GeoTIFF files using rasterio."""
    for i in range(20):
        data = np.random.rand(202, 32, 32).astype(np.float32)
        _write_tif(tmp_path / f"patch_{i:04d}.tif", data)
    return tmp_path


@pytest.fixture
def fake_nested_dir(tmp_path):
    """Create nested dir structure mimicking SpectralEarth: enmap/{scene_id}/{patch_id}.tif."""
    enmap_root = tmp_path / "enmap"
    cdl_root = tmp_path / "cdl"
    scenes = ["000001", "000002", "000003", "000004"]
    for scene in scenes:
        for patch_idx in range(5):
            patch_name = f"{patch_idx:05d}.tif"
            # EnMAP image
            data = np.random.rand(202, 32, 32).astype(np.float32) * 5000
            _write_tif(enmap_root / scene / patch_name, data)
            # CDL label (single band, int16)
            cdl = np.full((1, 32, 32), 176, dtype=np.int16)  # Grass/Pasture
            if patch_idx < 2:
                cdl[:] = 1  # Corn
            elif patch_idx < 3:
                cdl[:] = 5  # Soybeans
            _write_tif(cdl_root / scene / patch_name, cdl, count=1)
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

    def test_labeler_integration(self, fake_tif_dir):
        """Dataset passes raw image and path to labeler."""
        calls = []

        def mock_labeler(image, path):
            calls.append((image.shape, Path(path).name))
            return torch.tensor(42)

        ds = EnMAPDataset(fake_tif_dir, split="all", labeler=mock_labeler)
        item = ds[0]
        assert "label" in item
        assert item["label"].item() == 42
        assert len(calls) == 1
        assert calls[0][0] == (202, 32, 32)

    def test_no_labeler_no_label_key(self, fake_tif_dir):
        ds = EnMAPDataset(fake_tif_dir, split="all")
        item = ds[0]
        assert "label" not in item


class TestFindTifFiles:
    def test_flat_dir(self, fake_tif_dir):
        files = _find_tif_files(fake_tif_dir)
        assert len(files) == 20

    def test_nested_dir(self, fake_nested_dir):
        files = _find_tif_files(fake_nested_dir / "enmap")
        assert len(files) == 20  # 4 scenes × 5 patches


class TestNestedDataset:
    def test_loads_nested(self, fake_nested_dir):
        ds = EnMAPDataset(fake_nested_dir / "enmap", split="all")
        assert len(ds) == 20

    def test_with_cdl_labeler(self, fake_nested_dir):
        from hst.data.pseudo_labels import CDLLabeler

        labeler = CDLLabeler(
            cdl_root=fake_nested_dir / "cdl",
            enmap_root=fake_nested_dir / "enmap",
            min_coverage=0.5,
        )
        ds = EnMAPDataset(
            fake_nested_dir / "enmap",
            split="all",
            labeler=labeler,
        )
        # Check that labels are assigned
        labels = [ds[i]["label"].item() for i in range(len(ds))]
        # Should have corn (0), soybeans (1), grassland (3)
        assert 0 in labels  # Corn
        assert 1 in labels  # Soybeans
        assert 3 in labels  # Grassland
