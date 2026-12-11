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
        for batch in loader:
            xb = batch[0].to(device)
            news = batch[1].to(device) if len(batch) == 4 else None
            pred_ret, logit = model(xb, news) if news is not None else model(xb)
            preds.append(pred_ret.cpu())
            probs.append(torch.sigmoid(logit).cpu())
    return torch.cat(preds).numpy() * ret_std + ret_mean, torch.cat(probs).numpy()
