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
            if len(batch) == 5:
                extra = (batch[1].to(device), batch[2].to(device))
            elif len(batch) == 4:
                extra = (batch[1].to(device),)
            else:
                extra = ()
            pred_ret, logit = model(xb, *extra)
            preds.append(pred_ret.cpu())
            probs.append(torch.sigmoid(logit).cpu())
    return torch.cat(preds).numpy() * ret_std + ret_mean, torch.cat(probs).numpy()
