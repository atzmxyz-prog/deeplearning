from __future__ import annotations

import torch
from torch import nn

from src.models.attention import AttentionBiLSTM


FUSIONS = ("cross_attn_gated", "no_cross_attention", "no_gated_fusion")


class RADTLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        news_dim: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
        cross_heads: int = 4,
        fusion: str = "cross_attn_gated",
    ) -> None:
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"unknown fusion: {fusion}")
        self.fusion = fusion
        width = hidden * 2
        self.price = AttentionBiLSTM(n_features, hidden=hidden, layers=layers, dropout=dropout)
        self.news = nn.Sequential(
            nn.Linear(news_dim, width),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cross = (
            None
            if fusion == "no_cross_attention"
            else nn.MultiheadAttention(width, cross_heads, dropout=dropout, batch_first=True)
        )
        self.gate = None if fusion == "no_gated_fusion" else nn.Linear(width * 2, width)
        head_width = width * 2 if fusion == "no_gated_fusion" else width
        self.reg_head = nn.Linear(head_width, 1)
        self.cls_head = nn.Linear(head_width, 1)

    @staticmethod
    def _masked_mean(news: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(news.dtype)
        return (news * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

    def forward(
        self, price: torch.Tensor, docs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_price = self.price.encode(price)
        context = torch.zeros_like(h_price)
        valid = mask.any(dim=1)
        if valid.any():
            news = self.news(docs[valid])
            if self.cross is None:
                context[valid] = self._masked_mean(news, mask[valid])
            else:
                query = h_price[valid].unsqueeze(1)
                context[valid] = self.cross(
                    query,
                    news,
                    news,
                    key_padding_mask=~mask[valid],
                    need_weights=False,
                )[0].squeeze(1)
        if self.gate is None:
            h = torch.cat([h_price, context], dim=-1)
        else:
            gate = torch.sigmoid(self.gate(torch.cat([h_price, context], dim=-1)))
            h = gate * h_price + (1.0 - gate) * context
        return self.reg_head(h).squeeze(-1), self.cls_head(h).squeeze(-1)
