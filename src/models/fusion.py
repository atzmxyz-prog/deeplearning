from __future__ import annotations

import torch
from torch import nn

from src.models.attention import AttentionBiLSTM


class ConcatFusion(nn.Module):
    def __init__(
        self,
        n_features: int,
        news_dim: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.price = AttentionBiLSTM(n_features, hidden=hidden, layers=layers, dropout=dropout)
        width = hidden * 2
        self.news = nn.Sequential(
            nn.Linear(news_dim, width),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.reg_head = nn.Linear(width * 2, 1)
        self.cls_head = nn.Linear(width * 2, 1)

    def forward(
        self, price: torch.Tensor, news: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_price = self.price.encode(price)
        h_news = self.news(news)
        h = torch.cat([h_price, h_news], dim=-1)
        return self.reg_head(h).squeeze(-1), self.cls_head(h).squeeze(-1)
