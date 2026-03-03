"""Tests for metric wrappers."""

import torch
import numpy as np
import pytest

from hst.training.metrics import accuracy, f1, roc_auc


class TestAccuracy:
    def test_perfect_predictions(self):
        preds = torch.tensor([0, 1, 0, 1])
        targets = torch.tensor([0, 1, 0, 1])
        assert accuracy(preds, targets) == 1.0

    def test_from_logits(self):
        preds = torch.tensor([[2.0, 0.1], [0.1, 2.0], [2.0, 0.1]])
        targets = torch.tensor([0, 1, 0])
        assert accuracy(preds, targets) == 1.0

    def test_wrong_predictions(self):
        preds = torch.tensor([1, 0, 1, 0])
        targets = torch.tensor([0, 1, 0, 1])
        assert accuracy(preds, targets) == 0.0

    def test_half_correct(self):
        preds = torch.tensor([0, 0, 1, 1])
        targets = torch.tensor([0, 1, 0, 1])
        assert accuracy(preds, targets) == 0.5


class TestF1:
    def test_perfect_binary(self):
        preds = torch.tensor([0, 1, 0, 1])
        targets = torch.tensor([0, 1, 0, 1])
        assert f1(preds, targets) == 1.0

    def test_from_logits(self):
        preds = torch.tensor([[2.0, 0.1], [0.1, 2.0]])
        targets = torch.tensor([0, 1])
        assert f1(preds, targets) == 1.0

    def test_zero_f1(self):
        preds = torch.tensor([0, 0, 0, 0])
        targets = torch.tensor([1, 1, 1, 1])
        assert f1(preds, targets) == 0.0


class TestRocAuc:
    def test_perfect_separation(self):
        preds = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
        targets = torch.tensor([0, 0, 1, 1])
        assert roc_auc(preds, targets) == 1.0

    def test_single_class_returns_zero(self):
        preds = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        targets = torch.tensor([0, 0])
        assert roc_auc(preds, targets) == 0.0

    def test_1d_binary(self):
        preds = torch.tensor([0.1, 0.2, 0.8, 0.9])
        targets = torch.tensor([0, 0, 1, 1])
        assert roc_auc(preds, targets) == 1.0
