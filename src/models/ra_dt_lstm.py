from __future__ import annotations

import torch
from torch import nn

from src.models.attention import AttentionBiLSTM


class RADTLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        news_dim: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
        cross_heads: int = 4,
    ) -> None:
        super().__init__()
        width = hidden * 2
        self.price = AttentionBiLSTM(n_features, hidden=hidden, layers=layers, dropout=dropout)
        self.news = nn.Sequential(
            nn.Linear(news_dim, width),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cross = nn.MultiheadAttention(
            width, cross_heads, dropout=dropout, batch_first=True
        )
        self.gate = nn.Linear(width * 2, width)
        self.reg_head = nn.Linear(width, 1)
        self.cls_head = nn.Linear(width, 1)

    def forward(
        self, price: torch.Tensor, docs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_price = self.price.encode(price)
        context = torch.zeros_like(h_price)
        valid = mask.any(dim=1)
        if valid.any():
            query = h_price[valid].unsqueeze(1)
            news = self.news(docs[valid])
            context[valid] = self.cross(
                query,
                news,
                news,
                key_padding_mask=~mask[valid],
                need_weights=False,
            )[0].squeeze(1)
        gate = torch.sigmoid(self.gate(torch.cat([h_price, context], dim=-1)))
        h = gate * h_price + (1.0 - gate) * context
        return self.reg_head(h).squeeze(-1), self.cls_head(h).squeeze(-1)
