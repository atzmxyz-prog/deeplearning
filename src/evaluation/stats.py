from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def t_stat(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or values.std(ddof=1) == 0:
        return float("nan")
    return float(values.mean() / (values.std(ddof=1) / np.sqrt(len(values))))


def daily_ic(score, target, dates, min_obs: int = 5) -> tuple[float, float, int]:
    df = pd.DataFrame(
        {"score": np.asarray(score), "target": np.asarray(target), "date": pd.to_datetime(dates)}
    )
    ics = []
    for _, group in df.groupby("date"):
        if (
            len(group) >= min_obs
            and group["score"].nunique() > 1
            and group["target"].nunique() > 1
        ):
            ics.append(group["score"].corr(group["target"], method="spearman"))
    ics = np.asarray([v for v in ics if np.isfinite(v)])
    if len(ics) < 2:
        return float("nan"), float("nan"), len(ics)
    return float(ics.mean()), t_stat(ics), len(ics)


def _newey_west_var(values: np.ndarray, lag: int) -> float:
    centered = values - values.mean()
    n = len(centered)
    var = float(np.dot(centered, centered) / n)
    for k in range(1, lag + 1):
        gamma = float(np.dot(centered[k:], centered[:-k]) / n)
        var += 2 * (1 - k / (lag + 1)) * gamma
    return var


def diebold_mariano(
    errors_a, errors_b, horizon: int = 1, power: int = 2
) -> tuple[float, float]:
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    d = np.abs(a) ** power - np.abs(b) ** power
    var = _newey_west_var(d, max(horizon - 1, 0))
    if var <= 0:
        return float("nan"), float("nan")
    stat = float(d.mean() / np.sqrt(var / len(d)))
    p_value = float(2 * (1 - norm.cdf(abs(stat))))
    return stat, p_value


def block_bootstrap_ci(
    values, block: int = 5, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < block:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(values) / block))
    means = []
    for _ in range(n_boot):
        starts = rng.integers(0, len(values) - block + 1, size=n_blocks)
        sample = np.concatenate([values[s : s + block] for s in starts])[: len(values)]
        means.append(sample.mean())
    means = np.asarray(means)
    return (
        float(values.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )


def holm_adjust(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return adjusted
    values = p[valid]
    order = np.argsort(values)
    scaled = np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values))))
    result = np.empty_like(values)
    result[order] = np.minimum(scaled, 1.0)
    adjusted[valid] = result
    return adjusted


def block_bootstrap_rmse_ci(
    errors, block: int = 5, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float, float]:
    squared = np.asarray(errors, dtype=float) ** 2
    mean, low, high = block_bootstrap_ci(squared, block, n_boot, seed, alpha)
    return float(np.sqrt(mean)), float(np.sqrt(max(low, 0))), float(np.sqrt(max(high, 0)))
