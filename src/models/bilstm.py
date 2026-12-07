from __future__ import annotations

from src.models.lstm import LSTMForecaster


class BiLSTMForecaster(LSTMForecaster):
    def __init__(
        self,
        n_features: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(
            n_features,
            hidden=hidden,
            layers=layers,
            dropout=dropout,
            bidirectional=True,
        )
