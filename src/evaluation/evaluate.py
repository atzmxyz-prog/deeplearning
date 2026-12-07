from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    classification_metrics,
    direction_accuracy,
    regression_metrics,
)
from src.evaluation.stats import block_bootstrap_rmse_ci, daily_ic, diebold_mariano
from src.evaluation.trading import long_short


def load_predictions(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def evaluate_frame(df: pd.DataFrame, min_obs: int = 5, seed: int = 42) -> dict:
    required = {"date", "yret_true", "yret_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"predictions is missing columns: {sorted(missing)}")
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    if "ydir_true" not in work.columns:
        work["ydir_true"] = (work["yret_true"] > 0).astype(int)
    if "prob_up" not in work.columns:
        work["prob_up"] = (work["yret_pred"] > 0).astype(float)

    row = {
        **regression_metrics(work["yret_true"], work["yret_pred"]),
        "DirAcc": direction_accuracy(work["yret_true"], work["yret_pred"]),
        **classification_metrics(work["ydir_true"], work["prob_up"]),
    }
    rmse, low, high = block_bootstrap_rmse_ci(
        work["yret_true"] - work["yret_pred"], seed=seed
    )
    row.update({"RMSE_ci_low": low, "RMSE_ci_high": high})

    if "ticker" in work.columns:
        ic, ic_t, ic_days = daily_ic(
            work["yret_pred"], work["yret_true"], work["date"], min_obs=min_obs
        )
        ls = long_short(work["yret_pred"], work["yret_true"], work["date"])
        row.update(
            {
                "IC": ic,
                "IC_t": ic_t,
                "IC_days": ic_days,
                "LS_ann": ls["ann_ret"],
                "LS_sharpe": ls["sharpe"],
                "LS_t": ls["t"],
                "LS_cum": ls["cum"],
                "LS_max_dd": ls["max_dd"],
                "LS_days": ls["days"],
            }
        )
    else:
        row.update(
            {
                "IC": float("nan"),
                "IC_t": float("nan"),
                "IC_days": 0,
                "LS_ann": float("nan"),
                "LS_sharpe": float("nan"),
                "LS_t": float("nan"),
                "LS_cum": float("nan"),
                "LS_max_dd": float("nan"),
                "LS_days": 0,
            }
        )
    return row


def evaluate_files(paths: list[str | Path], min_obs: int = 5, seed: int = 42) -> pd.DataFrame:
    rows = []
    for path in paths:
        path = Path(path)
        row = {
            "source": path.parent.name or path.stem,
            **evaluate_frame(pd.read_csv(path), min_obs=min_obs, seed=seed),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_metrics(results: pd.DataFrame) -> pd.DataFrame:
    numeric = results.drop(columns=["source"], errors="ignore").select_dtypes(include=[np.number])
    return pd.DataFrame({"mean": numeric.mean(), "std": numeric.std(ddof=1)})


def compare_files(path_a: str | Path, path_b: str | Path) -> tuple[float, float]:
    a = pd.read_csv(path_a, parse_dates=["date"])
    b = pd.read_csv(path_b, parse_dates=["date"])
    keys = ["ticker", "date"] if {"ticker", "date"} <= set(a.columns) & set(b.columns) else ["date"]
    merged = a.merge(b, on=keys, suffixes=("_a", "_b"))
    if merged.empty:
        return float("nan"), float("nan")
    return diebold_mariano(
        merged["yret_true_a"] - merged["yret_pred_a"],
        merged["yret_true_b"] - merged["yret_pred_b"],
    )
