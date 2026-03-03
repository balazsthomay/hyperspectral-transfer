"""Tests for training loop and label efficiency runner."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest

from hst.training.trainer import train_one_epoch, evaluate, train, set_seed
from hst.training.label_efficiency import subsample_dataset, LabelEfficiencyResult


def _make_toy_loader(n: int = 32, in_dim: int = 16, num_classes: int = 2, batch_size: int = 8):
    """Create a simple data loader with dict-style items."""
    images = torch.randn(n, in_dim)
    labels = torch.randint(0, num_classes, (n,))

    class DictDataset:
        def __init__(self, images, labels):
            self.images = images
            self.labels = labels

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            return {"image": self.images[idx], "label": self.labels[idx]}

    ds = DictDataset(images, labels)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


class TestTrainOneEpoch:
    def test_returns_float_loss(self):
        model = nn.Linear(16, 2)
        loader = _make_toy_loader()
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.CrossEntropyLoss()
        loss = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"))
        assert isinstance(loss, float)
        assert loss > 0

    def test_loss_decreases(self):
        """Training for multiple epochs should decrease loss."""
        set_seed(42)
        model = nn.Linear(16, 2)
        loader = _make_toy_loader(n=64)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        losses = []
        for _ in range(10):
            loss = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"))
            losses.append(loss)

        # Loss should generally decrease
        assert losses[-1] < losses[0]


class TestEvaluate:
    def test_returns_metrics(self):
        model = nn.Linear(16, 2)
        loader = _make_toy_loader()
        criterion = nn.CrossEntropyLoss()
        metrics = evaluate(model, loader, criterion, torch.device("cpu"))
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert "f1" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0


class TestTrain:
    def test_returns_result(self):
        model = nn.Linear(16, 2)
        train_loader = _make_toy_loader()
        val_loader = _make_toy_loader()
        result = train(
            model, train_loader, val_loader,
            epochs=3, lr=0.01, device=torch.device("cpu"), verbose=False
        )
        assert len(result.train_losses) == 3
        assert len(result.val_losses) == 3
        assert len(result.val_accuracy) == 3


class TestSubsampleDataset:
    def test_correct_count(self):
        class SimpleDS:
            def __len__(self):
                return 100

            def __getitem__(self, idx):
                return {"label": torch.tensor(idx % 2), "image": torch.zeros(1)}

        ds = SimpleDS()
        subset = subsample_dataset(ds, n_per_class=10)
        # 2 classes, 10 per class = 20
        assert len(subset) == 20

    def test_reproducible(self):
        class SimpleDS:
            def __len__(self):
                return 50

            def __getitem__(self, idx):
                return {"label": torch.tensor(idx % 3), "image": torch.zeros(1)}

        ds = SimpleDS()
        s1 = subsample_dataset(ds, n_per_class=5, seed=0)
        s2 = subsample_dataset(ds, n_per_class=5, seed=0)
        assert s1.indices == s2.indices


class TestLabelEfficiencyResult:
    def test_statistics(self):
        result = LabelEfficiencyResult(n_labels=50)
        result.accuracies = [0.8, 0.85, 0.9]
        assert abs(result.mean_accuracy - 0.85) < 1e-6
        assert result.std_accuracy > 0
