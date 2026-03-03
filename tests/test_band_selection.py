"""Tests for band selection and drop curves."""

import torch
import pytest

from hst.analysis.band_selection import (
    select_top_k_bands,
    select_bands_above_threshold,
    BandDropResult,
)


class TestSelectTopKBands:
    def test_correct_count(self):
        importance = torch.tensor([0.1, 0.5, 0.2, 0.8, 0.3])
        selected = select_top_k_bands(importance, k=2)
        assert len(selected) == 2

    def test_correct_indices(self):
        importance = torch.tensor([0.1, 0.5, 0.2, 0.8, 0.3])
        selected = select_top_k_bands(importance, k=2)
        # Top 2 are indices 3 (0.8) and 1 (0.5)
        assert 3 in selected
        assert 1 in selected

    def test_sorted_output(self):
        importance = torch.tensor([0.1, 0.5, 0.2, 0.8, 0.3])
        selected = select_top_k_bands(importance, k=3)
        # Should be sorted
        assert (selected[1:] >= selected[:-1]).all()

    def test_k_equals_total(self):
        importance = torch.randn(10)
        selected = select_top_k_bands(importance, k=10)
        assert len(selected) == 10


class TestSelectBandsAboveThreshold:
    def test_correct_selection(self):
        importance = torch.tensor([0.05, 0.3, 0.05, 0.5, 0.1])
        selected = select_bands_above_threshold(importance, threshold=0.1)
        assert 1 in selected  # 0.3
        assert 3 in selected  # 0.5
        assert 4 in selected  # 0.1
        assert 0 not in selected  # 0.05

    def test_none_above_threshold(self):
        importance = torch.tensor([0.01, 0.02, 0.03])
        selected = select_bands_above_threshold(importance, threshold=0.1)
        assert len(selected) == 0

    def test_all_above_threshold(self):
        importance = torch.tensor([0.5, 0.5, 0.5])
        selected = select_bands_above_threshold(importance, threshold=0.1)
        assert len(selected) == 3


class TestBandDropResult:
    def test_relative_accuracies(self):
        result = BandDropResult(
            n_bands=[20, 40, 60],
            accuracies=[0.6, 0.8, 1.0],
        )
        rel = result.relative_accuracies
        assert len(rel) == 3
        assert rel[-1] == 1.0
        assert abs(rel[0] - 0.6) < 1e-6

    def test_empty_result(self):
        result = BandDropResult()
        assert result.relative_accuracies == []
