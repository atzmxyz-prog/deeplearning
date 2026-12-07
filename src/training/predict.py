from __future__ import annotations

import torch
from torch import nn


def predict(
    model: nn.Module, loader, ret_mean: float, ret_std: float
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    device = next(model.parameters()).device
    preds, probs = [], []
    with torch.no_grad():
        for xb, *_ in loader:
            pred_ret, logit = model(xb.to(device))
            preds.append(pred_ret.cpu())
            probs.append(torch.sigmoid(logit).cpu())
    return torch.cat(preds).numpy() * ret_std + ret_mean, torch.cat(probs).numpy()
