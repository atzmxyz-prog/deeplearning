from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.stats import t_stat


def long_short(score, future_ret, dates, q: float = 0.3, min_tickers: int = 6) -> dict:
    df = pd.DataFrame(
        {"score": np.asarray(score), "ret": np.asarray(future_ret), "date": pd.to_datetime(dates)}
    )
    daily = []
    for _, group in df.groupby("date"):
        if len(group) < min_tickers:
            continue
        k = max(1, int(len(group) * q))
        ordered = group.sort_values("score")
        daily.append(ordered.iloc[-k:]["ret"].mean() - ordered.iloc[:k]["ret"].mean())
    daily = np.asarray(daily, dtype=float)
    if len(daily) < 2:
        return {
            "ann_ret": float("nan"),
            "sharpe": float("nan"),
            "t": float("nan"),
            "cum": float("nan"),
            "max_dd": float("nan"),
            "days": len(daily),
            "daily": daily,
        }
    std = daily.std(ddof=1)
    equity = np.cumprod(1 + daily)
    max_dd = float((equity / np.maximum.accumulate(equity) - 1).min())
    return {
        "ann_ret": float(daily.mean() * 252),
        "sharpe": float(daily.mean() / std * np.sqrt(252)) if std else float("nan"),
        "t": t_stat(daily),
        "cum": float(equity[-1] - 1),
        "max_dd": max_dd,
        "days": len(daily),
        "daily": daily,
    }
