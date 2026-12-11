from __future__ import annotations

from pathlib import Path

import pandas as pd

DOC_COLUMNS = [
    "doc_id",
    "ticker",
    "date_utc",
    "date_et",
    "year",
    "title",
    "text",
    "publisher",
    "url",
]


def normalize_news(
    news: pd.DataFrame,
    tickers: list[str] | None = None,
    max_chars: int = 4000,
    timezone: str = "America/New_York",
) -> pd.DataFrame:
    df = news.copy()
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    if tickers:
        df = df[df["ticker"].isin({t.upper() for t in tickers})]
    df["date_utc"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date_utc", "ticker"])
    df["date_et"] = df["date_utc"].dt.tz_convert(timezone).dt.tz_localize(None)
    df["year"] = df["date_et"].dt.year
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["article"] = df["article"].fillna("").astype(str)
    df["publisher"] = df["publisher"].fillna("").astype(str) if "publisher" in df else ""
    df["url"] = df["url"].fillna("").astype(str) if "url" in df else ""

    key = df["title"].str.lower().str.strip()
    key = key.where(key.str.len() > 0, df["url"])
    df = df.assign(_key=key).drop_duplicates(["ticker", "_key"]).drop(columns="_key")
    df = df.sort_values(["ticker", "date_utc"]).reset_index(drop=True)
    df["doc_id"] = df["ticker"] + "-" + df.groupby("ticker").cumcount().map(lambda i: f"{i:06d}")
    df["text"] = (df["title"] + ". " + df["article"]).str.slice(0, max_chars)
    return df[DOC_COLUMNS]


def save_docs(docs: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        try:
            docs.to_parquet(path, index=False)
            return path
        except Exception:
            path = path.with_suffix(".pkl")
    docs.to_pickle(path)
    return path


def load_docs(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        if path.suffix == ".parquet":
            fallback = path.with_suffix(".pkl")
        elif path.suffix == ".pkl":
            fallback = path.with_suffix(".parquet")
        else:
            raise FileNotFoundError(path)
        if not fallback.exists():
            raise FileNotFoundError(f"{path} (and {fallback})")
        path = fallback
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_pickle(path)


def find_docs(index_dir: str | Path) -> Path:
    index_dir = Path(index_dir)
    for name in ("docs.parquet", "docs.pkl"):
        path = index_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No docs table in {index_dir}")


def build_docs(
    news_path: str | Path,
    out_path: str | Path,
    tickers: list[str] | None = None,
    max_chars: int = 4000,
    limit: int | None = None,
    timezone: str = "America/New_York",
) -> tuple[pd.DataFrame, Path]:
    news = pd.read_csv(news_path)
    if limit:
        news = news.head(limit)
    docs = normalize_news(news, tickers, max_chars, timezone)
    path = save_docs(docs, out_path)
    return docs, path


def summary(docs: pd.DataFrame) -> dict:
    return {
        "documents": int(len(docs)),
        "tickers": int(docs["ticker"].nunique()),
        "start": str(docs["date_et"].min()),
        "end": str(docs["date_et"].max()),
        "per_ticker": docs["ticker"].value_counts().sort_index().to_dict(),
    }
