from __future__ import annotations

import os

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PRICE_COLUMNS = ["open", "high", "low", "close", "adj close", "volume"]


def project_root(start: Path | None = None) -> Path:
    root = Path.cwd() if start is None else Path(start)
    while not (root / "setting" / "config.yaml").exists() and root != root.parent:
        root = root.parent
    return root


def _apply_dataset_paths(config: dict) -> dict:
    project = config.setdefault("project", {})
    tag = str(project.get("dataset_id") or len(config.get("stock_universe", [])))
    data = config.setdefault("data", {})
    retrieval = config.setdefault("retrieval", {})
    data.setdefault("prices_dir", f"data/processed/prices_checked_{tag}")
    data.setdefault("output_dir", f"data/features_{tag}")
    data.setdefault("report", f"data/processed/universe_{tag}_report.json")
    data.setdefault("manifest", f"data/processed/dataset_{tag}_manifest.json")
    retrieval.setdefault("news_filtered", f"data/processed/news_filtered_{tag}.csv")
    retrieval.setdefault("news_daily", f"data/processed/news_daily_{tag}.csv")
    retrieval.setdefault("news_daily_et", f"data/processed/news_daily_et_{tag}.csv")
    retrieval.setdefault("index_dir", f"data/index_{tag}")
    retrieval.setdefault("results_dir", f"data/results_{tag}")
    return config


def load_config(path: str | Path | None = None) -> tuple[Path, dict]:
    if path is None:
        path = os.environ.get("RA_DT_CONFIG")
    config_path = Path(path) if path else project_root() / "setting" / "config.yaml"
    return project_root(config_path.parent), _apply_dataset_paths(yaml.safe_load(config_path.read_text()))


def resolve(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_prices(path: Path, ticker: str, repairs: dict) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    missing = [col for col in PRICE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for col in PRICE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["volume"] = df["volume"].astype(float)
    df = df.sort_values("date").reset_index(drop=True)

    bad = repairs.get("bad_rows", {}).get(ticker, [])
    if bad:
        df = df[~df["date"].isin(pd.to_datetime(bad))].reset_index(drop=True)

    adjust = repairs.get("split_adjust", {})
    factor = adjust.get("factors", {}).get(ticker)
    if factor:
        break_date = pd.Timestamp(adjust["date"])
        before = df[df["date"] < break_date]
        after = df[df["date"] >= break_date]
        if not before.empty and not after.empty:
            jump = before.iloc[-1]["close"] / after.iloc[0]["close"]
            if jump > 1.5 or jump < 1 / 1.5:
                mask = df["date"] < break_date
                for col in PRICE_COLUMNS[:-1]:
                    df.loc[mask, col] = df.loc[mask, col] / factor
                df.loc[mask, "volume"] = df.loc[mask, "volume"] * factor
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    close = df["close"]

    df["logret"] = np.log(close).diff()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    df["rsi"] = 100 - 100 / (1 + avg_gain / avg_loss)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = (ema12 - ema26) / close

    df["sma10_ratio"] = close / close.rolling(10).mean() - 1
    df["sma20_ratio"] = close / close.rolling(20).mean() - 1
    df["vol20"] = df["logret"].rolling(20).std()
    df["vol_change"] = np.log(df["volume"].replace(0, np.nan)).diff()
    df["volume_z20"] = (
        (df["volume"] - df["volume"].rolling(20).mean())
        / df["volume"].rolling(20).std()
    )

    df["target_ret"] = np.log(close.shift(-1) / close)
    df["target_dir"] = (df["target_ret"] > 0).astype(int)
    return df.replace([np.inf, -np.inf], np.nan)


def make_window_split(split_cfg: dict):
    train_start = pd.Timestamp(split_cfg["train_start"])
    train_end = pd.Timestamp(split_cfg["train_end"])
    val_end = pd.Timestamp(split_cfg["val_end"])

    def split_name(date) -> str:
        if date < train_start:
            return "pre"
        if date < train_end:
            return "train"
        if date < val_end:
            return "val"
        return "test"

    return split_name


def make_windows(
    df: pd.DataFrame,
    features: list[str],
    window: int,
    first_prediction: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = df.sort_values("date").reset_index(drop=True)
    arr = df[features].to_numpy(dtype=np.float32)
    targets = df["target_ret"].to_numpy(dtype=np.float32)
    dates = df["date"].to_numpy()
    next_dates = df["date"].shift(-1).to_numpy()
    X, yret, ydate, ynext = [], [], [], []
    for i in range(window - 1, len(df)):
        if np.isnan(arr[i - window + 1 : i + 1]).any():
            continue
        if np.isnan(targets[i]):
            continue
        if dates[i] < np.datetime64(first_prediction):
            continue
        X.append(arr[i - window + 1 : i + 1])
        yret.append(targets[i])
        ydate.append(dates[i])
        ynext.append(next_dates[i])
    if not X:
        return (
            np.empty((0, window, len(features)), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype="datetime64[ns]"),
            np.empty(0, dtype="datetime64[ns]"),
        )
    return (
        np.array(X, dtype=np.float32),
        np.array(yret, dtype=np.float32),
        np.array(ydate),
        np.array(ynext),
    )


def build_dataset(config: dict, root: Path, out_dir: str | Path | None = None) -> dict:
    cfg = config["data"]
    features = list(cfg["features"])
    window = int(cfg["window"])
    if not features:
        raise ValueError("data.features must not be empty")
    if window < 1:
        raise ValueError(f"data.window must be >= 1 (got {window})")
    first_prediction = pd.Timestamp(cfg["first_prediction"])
    prices_dir = resolve(cfg["prices_dir"], root)
    out_dir = resolve(out_dir if out_dir is not None else cfg["output_dir"], root)
    tickers = [entry["ticker"] for entry in config["stock_universe"]]
    split_name = make_window_split(cfg["split"])

    frames = []
    for ticker in tickers:
        path = prices_dir / f"{ticker}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing price file: {path}")
        df = add_features(load_prices(path, ticker, cfg.get("repairs", {})))
        df["ticker"] = ticker
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
    unknown = [feature for feature in features if feature not in panel.columns]
    if unknown:
        raise ValueError(f"unknown data.features: {unknown}")
    panel["split"] = panel["date"].map(split_name)

    train_rows = panel[panel["split"] == "train"].dropna(subset=features)
    if train_rows.empty:
        raise ValueError("no training rows with complete features")
    means = train_rows[features].mean()
    stds = train_rows[features].std().replace(0, np.nan)
    panel[features] = (panel[features] - means) / stds

    X_all, yr_all, date_all, next_all, tick_all = [], [], [], [], []
    for ticker in tickers:
        df = panel[panel["ticker"] == ticker]
        X, yr, dates, next_dates = make_windows(df, features, window, first_prediction)
        X_all.append(X)
        yr_all.append(yr)
        date_all.append(dates)
        next_all.append(next_dates)
        tick_all.extend([ticker] * len(yr))

    X_all = np.concatenate(X_all)
    yr_all = np.concatenate(yr_all)
    date_all = np.concatenate(date_all)
    next_all = np.concatenate(next_all)
    tick_all = np.array(tick_all)

    split_all = np.array([split_name(pd.Timestamp(d)) for d in date_all])
    split_next = np.array([split_name(pd.Timestamp(d)) for d in next_all])
    keep = split_all == split_next
    X_all, yr_all, date_all, tick_all, split_all = (
        X_all[keep],
        yr_all[keep],
        date_all[keep],
        tick_all[keep],
        split_all[keep],
    )
    yd_all = (yr_all > 0).astype(np.int64)

    out_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_dir / "price_features.csv", index=False)
    np.savez_compressed(
        out_dir / "price_windows.npz",
        X_train=X_all[split_all == "train"],
        yret_train=yr_all[split_all == "train"],
        ydir_train=yd_all[split_all == "train"],
        dates_train=date_all[split_all == "train"],
        X_val=X_all[split_all == "val"],
        yret_val=yr_all[split_all == "val"],
        ydir_val=yd_all[split_all == "val"],
        dates_val=date_all[split_all == "val"],
        X_test=X_all[split_all == "test"],
        yret_test=yr_all[split_all == "test"],
        ydir_test=yd_all[split_all == "test"],
        dates_test=date_all[split_all == "test"],
        tickers=tick_all,
        tickers_train=tick_all[split_all == "train"],
        tickers_val=tick_all[split_all == "val"],
        tickers_test=tick_all[split_all == "test"],
        features=np.array(features),
    )
    (out_dir / "scaler.json").write_text(
        json.dumps(
            {
                "features": features,
                "mean": {k: float(v) for k, v in means.items()},
                "std": {k: float(v) for k, v in stds.items()},
                "window": window,
            },
            indent=2,
        )
    )

    split_manifest = {}
    for name in ("train", "val", "test"):
        dates = panel.loc[panel["split"] == name, "date"]
        split_manifest[name] = {
            "start": None if dates.empty else str(dates.min().date()),
            "end": None if dates.empty else str(dates.max().date()),
            "windows": int((split_all == name).sum()),
        }
    (out_dir / "splits.json").write_text(
        json.dumps(
            {
                "window": window,
                "first_prediction": str(first_prediction.date()),
                "features": features,
                "split": split_manifest,
                "dropped_boundary_windows": int((~keep).sum()),
            },
            indent=2,
        )
    )

    return {
        "out_dir": str(out_dir),
        "rows": int(len(panel)),
        "windows": int(len(X_all)),
        "dropped_boundary_windows": int((~keep).sum()),
        "split": split_manifest,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build price features and training windows")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    root, config = load_config(args.config)
    summary = build_dataset(config, root, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
