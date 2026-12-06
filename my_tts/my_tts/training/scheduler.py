"""Noam learning-rate schedule for FastSpeech2 training."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class NoamLRScheduler(LRScheduler):
    """Inverse-square-root schedule with linear warmup.

    ``lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)``
    (Vaswani et al., 2017).  ``step`` starts at 1 to avoid division by zero.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        d_model: int,
        warmup_steps: int,
        last_epoch: int = -1,
    ) -> None:
        if d_model <= 0:
            raise ValueError("d_model must be positive.")
        if warmup_steps <= 0:
            raise ValueError("warmup_steps must be positive.")
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        step = max(self.last_epoch, 1)
        scale = self.d_model**-0.5
        factor = min(step**-0.5, step * self.warmup_steps**-1.5)
        return [base_lr * scale * factor for base_lr in self.base_lrs]

    @property
    def peak_lr(self) -> float:
        """Learning rate at ``warmup_steps`` for logging and documentation."""

        return self.d_model**-0.5 * math.sqrt(1.0 / self.warmup_steps) * self.base_lrs[0]
