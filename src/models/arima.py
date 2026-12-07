from __future__ import annotations

import numpy as np
from statsmodels.tsa.arima.model import ARIMA


class ARIMAForecaster:
    def __init__(self, order: tuple[int, int, int] = (1, 0, 0)) -> None:
        self.order = order
        self.fitted = None

    def fit(self, close) -> "ARIMAForecaster":
        log_close = np.log(np.asarray(close, dtype=float))
        self.fitted = ARIMA(log_close, order=self.order).fit()
        self.last_log = float(log_close[-1])
        return self

    def forecast_returns(self, steps: int = 1) -> np.ndarray:
        if self.fitted is None:
            raise RuntimeError("fit() must be called first")
        forecast = np.asarray(self.fitted.forecast(steps=steps), dtype=float)
        return np.diff(np.concatenate([[self.last_log], forecast]))

    def update_predict(self, close: float) -> float:
        if self.fitted is None:
            raise RuntimeError("fit() must be called first")
        log_close = float(np.log(close))
        self.fitted = self.fitted.append([log_close], refit=False)
        return float(self.fitted.forecast(steps=1)[0]) - log_close
