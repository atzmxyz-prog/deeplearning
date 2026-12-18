from __future__ import annotations

import torch
from torch import nn


TASKS = ("dual", "regression_only", "classification_only")


class DualTaskLoss(nn.Module):
    def __init__(self, lam: float = 1.0, task: str = "dual") -> None:
        super().__init__()
        if task not in TASKS:
            raise ValueError(f"unknown task: {task}")
        self.lam = lam
        self.task = task
        self.huber = nn.HuberLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        pred_ret: torch.Tensor,
        logit: torch.Tensor,
        target_ret: torch.Tensor,
        target_dir: torch.Tensor,
    ) -> torch.Tensor:
        if self.task == "regression_only":
            return self.huber(pred_ret, target_ret)
        if self.task == "classification_only":
            return self.lam * self.bce(logit, target_dir)
        return self.huber(pred_ret, target_ret) + self.lam * self.bce(logit, target_dir)
