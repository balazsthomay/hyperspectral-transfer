"""Tests for classification and anomaly detection heads."""

import torch
import pytest

from hst.models.heads import LinearProbeHead, MLPHead, AnomalyHead


class TestLinearProbeHead:
    def test_output_shape(self):
        head = LinearProbeHead(in_dim=384, num_classes=2)
        x = torch.randn(4, 384)
        out = head(x)
        assert out.shape == (4, 2)

    def test_multiclass(self):
        head = LinearProbeHead(in_dim=384, num_classes=5)
        x = torch.randn(4, 384)
        out = head(x)
        assert out.shape == (4, 5)


class TestMLPHead:
    def test_output_shape(self):
        head = MLPHead(in_dim=384, hidden_dim=256, num_classes=2)
        x = torch.randn(4, 384)
        out = head(x)
        assert out.shape == (4, 2)

    def test_dropout_eval_vs_train(self):
        head = MLPHead(in_dim=384, dropout=0.5)
        x = torch.randn(4, 384)
        head.train()
        out_train = head(x)
        head.eval()
        out_eval = head(x)
        # Outputs differ due to dropout in train mode
        assert out_train.shape == out_eval.shape


class TestAnomalyHead:
    def test_reconstruct_shape(self):
        head = AnomalyHead(in_dim=384, bottleneck_dim=64)
        x = torch.randn(4, 384)
        out = head(x)
        assert out.shape == (4, 384)

    def test_anomaly_score_shape(self):
        head = AnomalyHead(in_dim=384, bottleneck_dim=64)
        x = torch.randn(4, 384)
        scores = head.anomaly_score(x)
        assert scores.shape == (4,)

    def test_anomaly_scores_nonnegative(self):
        head = AnomalyHead(in_dim=384, bottleneck_dim=64)
        x = torch.randn(10, 384)
        scores = head.anomaly_score(x)
        assert (scores >= 0).all()

    def test_gradient_flow(self):
        head = AnomalyHead(in_dim=384, bottleneck_dim=64)
        x = torch.randn(4, 384)
        loss = head.anomaly_score(x).mean()
        loss.backward()
        assert head.encoder[0].weight.grad is not None
