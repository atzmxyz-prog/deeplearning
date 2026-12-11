from __future__ import annotations

import torch
from torch import nn


class AttentionBiLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
        )
        self.attn = nn.Linear(hidden * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.reg_head = nn.Linear(hidden * 2, 1)
        self.cls_head = nn.Linear(hidden * 2, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        weights = torch.softmax(self.attn(out).squeeze(-1), dim=1)
        return self.dropout(torch.sum(weights.unsqueeze(-1) * out, dim=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        return self.reg_head(h).squeeze(-1), self.cls_head(h).squeeze(-1)
