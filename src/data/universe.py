from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.pipeline import load_config, resolve

PRICE_COLUMNS = ["date", "open", "high", "low", "close", "adj close", "volume"]


def _zip_members(zip_path: str | Path) -> dict[str, str]:
    with zipfile.ZipFile(zip_path) as archive:
        return {
            Path(name).stem.upper(): name
            for name in archive.namelist()
            if name.startswith("full_history/")
            and name.lower().endswith(".csv")
            and "__MACOSX" not in name
        }


def extract_prices(
    zip_path: str | Path,
    tickers: list[str],
    out_dir: str | Path,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    members = _zip_members(zip_path)
    missing_tickers = [ticker for ticker in tickers if ticker.upper() not in members]
    if missing_tickers:
        raise ValueError(f"missing from archive: {missing_tickers}")
    summary = {}
    with tempfile.TemporaryDirectory(prefix=".prices-", dir=out_dir) as temp_dir:
        temp_dir = Path(temp_dir)
        with zipfile.ZipFile(zip_path) as archive:
            for ticker in tickers:
                member = members[ticker.upper()]
                with archive.open(member) as handle:
                    df = pd.read_csv(handle)
                df.columns = [str(c).strip().lower() for c in df.columns]
                missing = [c for c in PRICE_COLUMNS if c not in df.columns]
                if missing:
                    raise ValueError(f"{ticker}: missing columns {missing}")
                df = df[PRICE_COLUMNS].copy()
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
                duplicates = int(df["date"].duplicated().sum())
                df = df.drop_duplicates("date")
                close = pd.to_numeric(df["close"], errors="coerce")
                logret = np.log(close).diff()
                extreme = df.loc[logret.abs() > 0.5, ["date", "close"]].copy()
                if not extreme.empty:
                    extreme["logret"] = logret[extreme.index].to_numpy()
                df.to_csv(temp_dir / f"{ticker}.csv", index=False)
                summary[ticker] = {
                    "rows": int(len(df)),
                    "start": str(df["date"].min().date()),
                    "end": str(df["date"].max().date()),
                    "duplicates_dropped": duplicates,
                    "extreme_moves": extreme.assign(date=extreme["date"].astype(str)).to_dict("records"),
                }
        for ticker in tickers:
            (temp_dir / f"{ticker}.csv").replace(out_dir / f"{ticker}.csv")
    return summary


def filter_news(
    news_path: str | Path,
    out_path: str | Path,
    tickers: list[str],
    start: str = "2009-01-01",
    end: str = "2024-02-01",
    max_chunks: int | None = None,
    chunk_size: int = 200_000,
    verbose: bool = True,
) -> dict:
    news_path, out_path = Path(news_path), Path(out_path)
    if not news_path.exists():
        raise FileNotFoundError(news_path)
    if news_path.resolve() == out_path.resolve():
        raise ValueError("news output must differ from news input")
    tickers_set = {ticker.upper() for ticker in tickers}
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(out_path.name + ".tmp")
    seen: set[str] = set()
    n_scanned = 0
    n_kept = 0
    per_ticker: dict[str, int] = {}

    try:
        with open(temp_path, "w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["date", "ticker", "title", "article", "publisher", "url"])
            reader = pd.read_csv(
                news_path, chunksize=chunk_size, on_bad_lines="skip", low_memory=False
            )
            for chunk_index, chunk in enumerate(reader):
                if max_chunks and chunk_index >= max_chunks:
                    break
                n_scanned += len(chunk)
                chunk["Stock_symbol"] = chunk["Stock_symbol"].astype(str).str.upper().str.strip()
                chunk = chunk[chunk["Stock_symbol"].isin(tickers_set)]
                if chunk.empty:
                    continue
                chunk = chunk.assign(news_date=pd.to_datetime(chunk["Date"], utc=True, errors="coerce"))
                chunk = chunk.dropna(subset=["news_date"])
                chunk = chunk[(chunk["news_date"] >= start_ts) & (chunk["news_date"] < end_ts)]
                for row in chunk.itertuples(index=False):
                    title = str(getattr(row, "Article_title", "") or "").strip()
                    article = str(getattr(row, "Article", "") or "").strip()
                    url = str(getattr(row, "Url", "") or "").strip()
                    if len(article) < 50 and len(title) < 20:
                        continue
                    key_text = title.lower() if title else url
                    key = hashlib.md5(
                        (row.Stock_symbol + "|" + key_text).encode("utf-8")
                    ).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    writer.writerow(
                        [
                            row.news_date.isoformat(),
                            row.Stock_symbol,
                            title,
                            article,
                            getattr(row, "Publisher", ""),
                            url,
                        ]
                    )
                    n_kept += 1
                    per_ticker[row.Stock_symbol] = per_ticker.get(row.Stock_symbol, 0) + 1
                if verbose:
                    print(f"chunk {chunk_index:02d}: scanned={n_scanned:,} kept={n_kept:,}")
        temp_path.replace(out_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return {
        "scanned": n_scanned,
        "kept": n_kept,
        "keep_rate": n_kept / max(n_scanned, 1),
        "per_ticker": per_ticker,
        "output": str(out_path),
    }


def news_coverage(path: str | Path) -> dict:
    news = pd.read_csv(path, usecols=["date", "ticker"], parse_dates=["date"])
    summary = {}
    for ticker, group in news.groupby("ticker"):
        summary[ticker] = {
            "articles": int(len(group)),
            "start": str(group["date"].min().date()),
            "end": str(group["date"].max().date()),
            "years": int(group["date"].dt.year.nunique()),
        }
    return summary


def build_universe(args) -> dict:
    root, config = load_config(args.config)
    tickers = (
        [t.strip().upper() for t in args.tickers.split(",")]
        if args.tickers
        else [entry["ticker"].upper() for entry in config["stock_universe"]]
    )
    if args.tickers and (
        (not args.skip_prices and not args.prices_out)
        or (not args.skip_news and not args.news_out)
    ):
        raise ValueError("--tickers requires explicit --prices-out and --news-out")
    prices_out = resolve(args.prices_out or config["data"]["prices_dir"], root)
    news_out = resolve(args.news_out or config["retrieval"]["news_filtered"], root)
    report = {"tickers": tickers, "prices": {}, "news": {}}
    if not args.skip_prices:
        report["prices"] = extract_prices(args.prices_zip, tickers, prices_out)
        report["prices_dir"] = str(prices_out)
    if not args.skip_news:
        report["news"] = filter_news(
            args.news_raw,
            news_out,
            tickers,
            start=args.start,
            end=args.end,
            max_chunks=args.max_chunks,
            chunk_size=args.chunk_size,
            verbose=not args.quiet,
        )
        report["news_coverage"] = news_coverage(news_out)
        report["news_path"] = str(news_out)
    report_path = resolve(config["data"]["report"], root)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str))
    report["report"] = str(report_path)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the configured FNSPID universe")
    parser.add_argument("--config", default=None)
    parser.add_argument("--tickers", default=None, help="Comma-separated ticker list")
    parser.add_argument("--prices-zip", default="data/raw/full_history.zip")
    parser.add_argument("--prices-out", default=None)
    parser.add_argument("--news-raw", default="data/raw/nasdaq_exteral_data.csv")
    parser.add_argument("--news-out", default=None)
    parser.add_argument("--start", default="2009-01-01")
    parser.add_argument("--end", default="2024-02-01")
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=200_000)
    parser.add_argument("--skip-prices", action="store_true")
    parser.add_argument("--skip-news", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(build_universe(args), indent=2, default=str))


if __name__ == "__main__":
    main()
