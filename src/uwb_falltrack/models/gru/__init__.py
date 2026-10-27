"""A small unidirectional GRU and masked frame-level binary loss."""
from __future__ import annotations

from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F


class FrameGRU(nn.Module):
    """Map ``(batch, time, input_size)`` to unbounded logits ``(batch, time)``."""

    def __init__(
        self,
        input_size: int = 528,
        projection_size: int = 64,
        hidden_size: int = 32,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.projection = nn.Linear(input_size, projection_size)
        self.activation = nn.ReLU()
        self.gru = nn.GRU(
            input_size=projection_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Keep every time step; dtype and device follow normal PyTorch rules."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.ndim != 3:
            raise ValueError(
                f"Expected x with shape (batch, time, {self.input_size}), got {tuple(x.shape)}"
            )
        if any(size == 0 for size in x.shape):
            raise ValueError("x must have nonempty batch, time and feature dimensions")
        if x.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features per frame, got {x.shape[-1]}"
            )
        projected = self.activation(self.projection(x))
        sequence, _ = self.gru(projected)
        return self.classifier(sequence).squeeze(-1)


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    pos_weight: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean BCE for targets 0/1, omitting -1 before loss computation.

    Both tensors have shape ``(batch, time)`` and must contain finite values.
    Integer targets are accepted; logits remain in their original floating dtype.
    A positive scalar ``pos_weight`` scales only positive-label penalties; the
    mean still divides by the number of valid frames, not the sum of weights.
    """
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("logits and targets must be torch.Tensor instances")
    if logits.ndim != 2 or targets.ndim != 2:
        raise ValueError("logits and targets must have shape (batch, time)")
    if logits.shape != targets.shape:
        raise ValueError("logits and targets must have the same shape")
    if logits.device != targets.device:
        raise ValueError("logits and targets must be on the same device")
    if not logits.is_floating_point():
        raise TypeError("logits must have a floating-point dtype")
    if targets.is_complex():
        raise TypeError("targets must contain real labels 0, 1 or -1")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must contain only finite values")
    if not torch.isfinite(targets).all():
        raise ValueError("targets must contain only finite values")
    if not ((targets == 0) | (targets == 1) | (targets == -1)).all():
        raise ValueError("targets must contain only labels 0, 1 or -1")
    valid = targets != -1
    if not valid.any():
        raise ValueError("Need at least one non-ignored target")
    weight = None
    if pos_weight is not None:
        if isinstance(pos_weight, torch.Tensor):
            if pos_weight.ndim != 0:
                raise ValueError("pos_weight must be a scalar tensor")
            if pos_weight.device != logits.device:
                raise ValueError("pos_weight must be on the same device as logits")
            if pos_weight.is_complex() or pos_weight.dtype == torch.bool:
                raise TypeError("pos_weight must be a real scalar")
            weight = pos_weight.to(dtype=logits.dtype)
        elif isinstance(pos_weight, Real) and not isinstance(pos_weight, bool):
            weight = torch.tensor(pos_weight, dtype=logits.dtype, device=logits.device)
        else:
            raise TypeError("pos_weight must be a real scalar or scalar tensor")
        if not torch.isfinite(weight) or weight <= 0:
            raise ValueError("pos_weight must be positive and finite in the logits dtype")
    # Select first: an ignored label is never passed to BCE.
    return F.binary_cross_entropy_with_logits(
        logits[valid], targets[valid].to(dtype=logits.dtype),
        pos_weight=weight, reduction="mean",
    )
