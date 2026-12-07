from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.models.arima import ARIMAForecaster
from src.models.random_walk import RandomWalkForecaster


def test_random_walk():
    X = np.zeros((4, 2))
    model = RandomWalkForecaster().fit(X)
    assert model.predict(X).shape == (4,)
    assert np.all(model.predict(X) == 0)
    assert np.all(model.predict_proba(X) == 0.5)


def test_arima_forecast():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 120)))
    model = ARIMAForecaster(order=(1, 0, 0)).fit(close)
    returns = model.forecast_returns(steps=3)
    assert returns.shape == (3,)
    assert np.isfinite(returns).all()


def test_arima_update_predict():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 120)))
    model = ARIMAForecaster(order=(1, 0, 0)).fit(close[:100])
    pred = model.update_predict(close[100])
    assert np.isfinite(pred)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
