"""Training layer: the flow-matching objective and a single-process trainer."""

from __future__ import annotations

from .loss import LossConfig, OperatorFlowLoss, SemigroupPenalty
from .trainer import EMA, TrainConfig, Trainer

__all__ = ["EMA", "LossConfig", "OperatorFlowLoss", "SemigroupPenalty", "TrainConfig", "Trainer"]
