from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.pipeline import load_config, resolve
from src.training.seeds import pick_device


def load_finbert(model_dir: str | Path, device: torch.device | None = None):
    device = pick_device() if device is None else device
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True
    ).to(device).eval()
    id2label = model.config.id2label
    pos = [i for i, label in id2label.items() if label.lower() == "positive"][0]
    neg = [i for i, label in id2label.items() if label.lower() == "negative"][0]
    return tokenizer, model, pos, neg, device


@torch.no_grad()
def score_titles(
    titles: list[str],
    tokenizer,
    model,
    pos: int,
    neg: int,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 64,
    verbose: bool = False,
) -> np.ndarray:
    scores = []
    for start in range(0, len(titles), batch_size):
        batch = tokenizer(
            titles[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        probs = torch.softmax(model(**batch).logits, dim=-1).cpu().numpy()
        scores.append(probs[:, pos] - probs[:, neg])
        if verbose and start % (batch_size * 20) == 0:
            print(f"scored {start:,} / {len(titles):,}")
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def assign_trading_day(
    dates: pd.Series,
    trading_days,
    market_close: str = "16:00",
    timezone: str = "America/New_York",
) -> pd.Series:
    local = pd.to_datetime(dates, utc=True).dt.tz_convert(timezone)
    local_day = local.dt.normalize()
    hour, minute = (int(part) for part in market_close.split(":"))
    cutoff = local_day + pd.Timedelta(hours=hour, minutes=minute)
    after_close = local >= cutoff
    candidate = (local_day + pd.to_timedelta(after_close.astype(int), unit="D")).dt.tz_localize(None)
    days = pd.DatetimeIndex(pd.to_datetime(trading_days)).normalize().drop_duplicates().sort_values()
    pos = days.searchsorted(candidate.to_numpy(), side="left")
    available = np.where(pos < len(days), days[np.minimum(pos, len(days) - 1)], pd.NaT)
    return pd.Series(pd.to_datetime(available), index=dates.index)


def aggregate(
    scored: pd.DataFrame, day_col: str, output_col: str = "day"
) -> pd.DataFrame:
    df = scored.dropna(subset=[day_col]).copy()
    df["is_pos"] = (df["sentiment"] > 0).astype(int)
    df["is_neg"] = (df["sentiment"] < 0).astype(int)
    daily = (
        df.groupby(["ticker", day_col])
        .agg(
            sentiment_mean=("sentiment", "mean"),
            sentiment_std=("sentiment", "std"),
            article_count=("sentiment", "size"),
            pos_share=("is_pos", "mean"),
            neg_share=("is_neg", "mean"),
        )
        .reset_index()
        .rename(columns={day_col: output_col})
    )
    return daily.sort_values(["ticker", output_col]).reset_index(drop=True)


def build_daily_sentiment(
    news_path: str | Path,
    out_utc: str | Path,
    out_et: str | Path,
    model_dir: str | Path,
    trading_days_path: str | Path,
    batch_size: int = 64,
    max_length: int = 64,
    limit: int | None = None,
    market_close: str = "16:00",
    timezone: str = "America/New_York",
    verbose: bool = True,
) -> dict:
    news = pd.read_csv(news_path, parse_dates=["date"])
    if limit:
        news = news.head(limit).copy()
    tokenizer, model, pos, neg, device = load_finbert(model_dir)
    news["sentiment"] = score_titles(
        news["title"].fillna("").astype(str).tolist(),
        tokenizer, model, pos, neg, device, batch_size, max_length, verbose,
    )
    utc_day = news["date"].dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    news["_utc_day"] = utc_day
    daily_utc = aggregate(news, "_utc_day", "day")
    daily_utc.to_csv(out_utc, index=False)

    panel = pd.read_csv(trading_days_path, usecols=["date"], parse_dates=["date"])
    news["_et_day"] = assign_trading_day(
        news["date"], panel["date"].drop_duplicates(), market_close, timezone
    )
    daily_et = aggregate(news, "_et_day", "day")
    daily_et.to_csv(out_et, index=False)
    return {
        "articles": int(len(news)),
        "tickers": int(news["ticker"].nunique()),
        "utc_days": int(len(daily_utc)),
        "et_days": int(len(daily_et)),
        "out_utc": str(out_utc),
        "out_et": str(out_et),
    }


def main(argv: list[str] | None = None) -> None:
    root, config = load_config()
    parser = argparse.ArgumentParser(description="FinBERT daily sentiment for the configured universe")
    parser.add_argument("--news", default=str(resolve(config["retrieval"]["news_filtered"], root)))
    parser.add_argument("--out-utc", default=str(resolve(config["retrieval"]["news_daily"], root)))
    parser.add_argument("--out-et", default=str(resolve(config["retrieval"]["news_daily_et"], root)))
    parser.add_argument("--model-dir", default=str(resolve(config["retrieval"]["model_dir"], root)))
    parser.add_argument("--trading-days-from", default=str(resolve(config["data"]["output_dir"], root) / "price_features.csv"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(build_daily_sentiment(
        args.news, args.out_utc, args.out_et, args.model_dir, args.trading_days_from,
        args.batch_size, args.max_length, args.limit,
        config["project"].get("market_close_time", "16:00"),
        config["project"].get("timezone", "America/New_York"),
        not args.quiet,
    ), indent=2))


if __name__ == "__main__":
    main()
