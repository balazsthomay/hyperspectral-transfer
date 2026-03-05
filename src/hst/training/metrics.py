"""Evaluation metric wrappers for downstream tasks.

Wraps sklearn metrics with tensor-friendly interfaces.
"""

from __future__ import annotations

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def _to_numpy(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return t


def accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute accuracy from logits or class predictions.

    Args:
        preds: Predictions — logits ``(N, C)`` or class indices ``(N,)``.
        targets: Ground truth class indices ``(N,)``.

    Returns:
        Accuracy as a float in [0, 1].
    """
    p = _to_numpy(preds)
    t = _to_numpy(targets)
    if p.ndim == 2:
        p = p.argmax(axis=1)
    return float(accuracy_score(t, p))


def f1(preds: torch.Tensor, targets: torch.Tensor, average: str = "auto") -> float:
    """Compute F1 score.

    Args:
        preds: Predictions — logits ``(N, C)`` or class indices ``(N,)``.
        targets: Ground truth class indices ``(N,)``.
        average: Averaging method. ``"auto"`` selects ``"binary"`` for 2 classes,
            ``"weighted"`` otherwise.

    Returns:
        F1 score as a float.
    """
    p = _to_numpy(preds)
    t = _to_numpy(targets)
    if p.ndim == 2:
        p = p.argmax(axis=1)
    if average == "auto":
        num_classes = len(np.unique(np.concatenate([t, p])))
        average = "binary" if num_classes <= 2 else "weighted"
    return float(f1_score(t, p, average=average, zero_division=0))


def roc_auc(
    preds: torch.Tensor, targets: torch.Tensor, multi_class: str = "ovr"
) -> float:
    """Compute ROC-AUC score from probabilities or logits.

    Args:
        preds: Prediction probabilities or logits ``(N, C)`` or ``(N,)`` for binary.
        targets: Ground truth class indices ``(N,)``.
        multi_class: Multi-class strategy (``"ovr"`` or ``"ovo"``).

    Returns:
        ROC-AUC score, or 0.0 if only one class is present.
    """
    p = _to_numpy(preds)
    t = _to_numpy(targets)

    if len(np.unique(t)) < 2:
        return 0.0

    if p.ndim == 2 and p.shape[1] == 2:
        # Binary: use probability of positive class
        p = p[:, 1]

    return float(roc_auc_score(t, p, multi_class=multi_class))
