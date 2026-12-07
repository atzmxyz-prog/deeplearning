from __future__ import annotations

import torch
from torch import nn


class DualTaskLoss(nn.Module):
    def __init__(self, lam: float = 1.0) -> None:
        super().__init__()
        self.lam = lam
        self.huber = nn.HuberLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        pred_ret: torch.Tensor,
        logit: torch.Tensor,
        target_ret: torch.Tensor,
        target_dir: torch.Tensor,
    ) -> torch.Tensor:
        return self.huber(pred_ret, target_ret) + self.lam * self.bce(logit, target_dir)
