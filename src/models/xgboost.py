from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor


def summarize_windows(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X[:, -1, :], X.mean(axis=1), X.std(axis=1)], axis=1)


def make_xgboost(**overrides) -> XGBRegressor:
    params = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_jobs": -1,
        "random_state": 42,
    }
    params.update(overrides)
    return XGBRegressor(**params)
