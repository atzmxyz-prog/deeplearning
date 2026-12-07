from __future__ import annotations

import numpy as np


class RandomWalkForecaster:
    def fit(self, X, y=None) -> "RandomWalkForecaster":
        return self

    def predict(self, X) -> np.ndarray:
        return np.zeros(len(X), dtype=float)

    def predict_proba(self, X) -> np.ndarray:
        return np.full(len(X), 0.5)
