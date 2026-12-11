from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close", "adj close", "volume"]


def load_panel(prices_dir: str | Path, tickers: list[str] | None = None) -> pd.DataFrame:
    prices_dir = Path(prices_dir)
    paths = (
        sorted(prices_dir.glob("*.csv"))
        if tickers is None
        else [prices_dir / f"{ticker}.csv" for ticker in tickers]
    )
    frames = []
    for path in paths:
        df = pd.read_csv(path, parse_dates=["date"])
        for col in PRICE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["ticker"] = path.stem.upper()
        frames.append(df)
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


def coverage_table(prices: pd.DataFrame) -> pd.DataFrame:
    return (
        prices.groupby("ticker")
        .agg(
            rows=("date", "size"),
            start=("date", "min"),
            end=("date", "max"),
            missing_close=("close", lambda s: int(s.isna().sum())),
        )
        .assign(days_behind=lambda x: (prices["date"].max() - x["end"]).dt.days)
    )


def quality_summary(prices: pd.DataFrame) -> dict:
    return {
        "duplicate_dates": int(prices.duplicated(["ticker", "date"]).sum()),
        "missing_ohlc_rows": int(
            prices[["open", "high", "low", "close", "adj close"]].isna().any(axis=1).sum()
        ),
        "open_nonpositive": int((prices["open"] <= 0).sum()),
        "close_nonpositive": int((prices["close"] <= 0).sum()),
        "zero_volume": int((prices["volume"].fillna(0) == 0).sum()),
    }


def gap_table(prices: pd.DataFrame) -> pd.DataFrame:
    valid = prices.dropna(subset=["close"]).sort_values(["ticker", "date"]).copy()
    valid["gap_days"] = valid.groupby("ticker")["date"].diff().dt.days
    return valid.groupby("ticker")["gap_days"].agg(["max", "median"])


def extreme_returns(prices: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    logret = prices.groupby("ticker")["close"].transform(lambda s: np.log(s).diff())
    out = prices.assign(logret=logret)
    return (
        out[out["logret"].abs() > threshold]
        .loc[:, ["ticker", "date", "close", "logret"]]
        .sort_values("logret")
    )


def adjusted_close_jumps(prices: pd.DataFrame) -> pd.DataFrame:
    adj = prices.assign(ratio=prices["adj close"] / prices["close"])
    rows = []
    for ticker, group in adj.dropna(subset=["ratio"]).sort_values("date").groupby("ticker"):
        diff = group["ratio"].diff()
        if diff.notna().sum() == 0:
            continue
        idx = diff.abs().idxmax()
        rows.append(
            {"ticker": ticker, "date": group.loc[idx, "date"], "ratio_jump": diff.loc[idx]}
        )
    return pd.DataFrame(rows).sort_values("ratio_jump")
