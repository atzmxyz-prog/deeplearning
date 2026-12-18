from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from src.training.logger import RunLogger
from src.training.losses import DualTaskLoss


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
) -> float:
    train = optimizer is not None
    model.train(train)
    device = next(model.parameters()).device
    total, count = 0.0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            if len(batch) == 5:
                xb, docs, mask, yb_ret, yb_dir = batch
                extra = (docs.to(device), mask.to(device))
            elif len(batch) == 4:
                xb, news, yb_ret, yb_dir = batch
                extra = (news.to(device),)
            else:
                xb, yb_ret, yb_dir = batch
                extra = ()
            xb = xb.to(device)
            yb_ret = yb_ret.to(device)
            yb_dir = yb_dir.to(device)
            pred_ret, logit = model(xb, *extra)
            loss = criterion(pred_ret, logit, yb_ret, yb_dir)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total += loss.item() * len(xb)
            count += len(xb)
    return total / count


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 25,
    patience: int = 5,
    lam: float = 1.0,
    task: str = "dual",
    grad_clip: float = 1.0,
    log_dir: str | Path | None = None,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = DualTaskLoss(lam=lam, task=task)
    logger = RunLogger(log_dir)
    history: dict[str, list[float]] = {"train": [], "val": []}
    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, max_epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, grad_clip)
        val_loss = run_epoch(model, val_loader, criterion, grad_clip=grad_clip)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        logger.scalars({"loss/train": train_loss, "loss/val": val_loss}, epoch)
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    logger.scalar("loss/best_val", best_val, best_epoch)
    logger.close()
    model.load_state_dict(best_state)
    return model, history, best_val
