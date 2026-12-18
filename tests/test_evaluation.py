from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.evaluation import retrieval
from src.evaluation.evaluate import evaluate_frame
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.evaluation.stats import (
    block_bootstrap_rmse_ci,
    daily_ic,
    diebold_mariano,
    holm_adjust,
)
from src.evaluation.trading import long_short


def test_metrics():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0, 1, 1, 1, 0, 0])
    metrics = classification_metrics(y, p)
    assert abs(metrics["Accuracy"] - 4 / 6) < 1e-9
    assert -1 <= metrics["MCC"] <= 1
    reg = regression_metrics(np.array([1.0, 2.0]), np.array([1.0, 1.0]))
    assert abs(reg["RMSE"] - 0.5**0.5) < 1e-9


def test_metrics_ties_are_down():
    metrics = classification_metrics(np.array([0, 1]), np.array([0.5, 0.5]))
    assert metrics["Accuracy"] == 0.5
    assert metrics["Precision"] == 0.0
    assert metrics["Recall"] == 0.0


def test_stats():
    dates = np.repeat(pd.date_range("2024-01-01", periods=5), 6)
    score = np.tile(np.arange(6), 5)
    target = np.tile(np.arange(6), 5) + np.random.default_rng(0).normal(0, 0.1, 30)
    ic, ic_t, days = daily_ic(score, target, dates, min_obs=5)
    assert np.isfinite(ic) and days == 5
    rmse, low, high = block_bootstrap_rmse_ci(np.random.default_rng(1).normal(0, 1, 50))
    assert low <= rmse <= high
    stat, p_value = diebold_mariano([0.1, 0.2, 0.3], [0.2, 0.3, 0.4])
    assert np.isfinite(stat) and 0 <= p_value <= 1


def test_holm_adjust():
    adjusted = holm_adjust(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])
    assert np.allclose(holm_adjust(np.array([0.2, 0.04, np.nan])), [0.2, 0.08, np.nan], equal_nan=True)


def test_trading():
    dates = np.repeat(pd.date_range("2024-01-01", periods=3), 10)
    scores = np.tile(np.arange(10), 3)
    rets = np.tile(np.linspace(-0.01, 0.01, 10), 3)
    result = long_short(scores, rets, dates)
    assert result["days"] == 3
    assert result["ann_ret"] > 0
    small = long_short(scores[:6], rets[:6], dates[:6], min_tickers=2)
    assert small["days"] == 3


def test_retrieval():
    judgments = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q1", "q2"],
            "doc_id": ["a", "b", "c", "x"],
            "relevance": [2, 0, 1, 1],
        }
    )
    table = retrieval.evaluate_queries(judgments, k=2)
    assert abs(table.loc[0, "precision@2"] - 0.5) < 1e-9
    assert abs(table.loc[0, "mrr"] - 1.0) < 1e-9
    assert table.loc[0, "ndcg@2"] > 0
    assert abs(retrieval.summary(table)["mrr"] - 1.0) < 1e-9


def test_evaluate_frame():
    rng = np.random.default_rng(0)
    dates = np.repeat(pd.date_range("2024-01-01", periods=3), 6)
    tickers = np.tile([f"T{i}" for i in range(6)], 3)
    yret = rng.normal(0, 0.01, 18)
    pred = yret + rng.normal(0, 0.005, 18)
    df = pd.DataFrame(
        {
            "date": dates,
            "ticker": tickers,
            "yret_true": yret,
            "yret_pred": pred,
            "ydir_true": (yret > 0).astype(int),
            "prob_up": 1 / (1 + np.exp(-pred * 100)),
        }
    )
    result = evaluate_frame(df, min_obs=5)
    assert np.isfinite(result["RMSE"])
    assert result["RMSE_ci_low"] <= result["RMSE"] <= result["RMSE_ci_high"]
    assert "IC" in result and "LS_sharpe" in result


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
