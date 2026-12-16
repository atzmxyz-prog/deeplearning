from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SPLITS = ("train", "val", "test")


def _align_split(
    dates: np.ndarray,
    tickers: np.ndarray,
    news_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(news_path, allow_pickle=False) as data:
        X_news = data["X_news"]
        news_dates = pd.to_datetime(data["dates"])
        news_tickers = data["tickers"].astype(str)
        mask = (
            data["mask"].astype(bool)
            if "mask" in data.files
            else np.any(X_news != 0, axis=1)
        )
    lookup = {
        (ticker, date): index
        for index, (ticker, date) in enumerate(zip(news_tickers, news_dates))
    }
    dim = X_news.shape[1] if X_news.ndim == 2 else 0
    aligned = np.zeros((len(dates), dim), dtype=np.float32)
    aligned_mask = np.zeros(len(dates), dtype=bool)
    for index, (ticker, date) in enumerate(zip(tickers.astype(str), pd.to_datetime(dates))):
        source = lookup.get((ticker, date))
        if source is not None:
            aligned[index] = X_news[source]
            aligned_mask[index] = bool(mask[source])
    return aligned, aligned_mask


def build_fusion_dataset(
    price_windows: str | Path,
    news_paths: dict[str, str | Path],
    out_path: str | Path,
) -> dict:
    with np.load(price_windows, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    payload = {}
    dims = set()
    for split in SPLITS:
        dates = arrays[f"dates_{split}"]
        tickers = arrays[f"tickers_{split}"]
        X_news, mask = _align_split(dates, tickers, news_paths[split])
        dims.add(X_news.shape[1])
        payload[f"X_news_{split}"] = X_news
        payload[f"mask_{split}"] = mask
        payload[f"dates_{split}"] = dates
        payload[f"tickers_{split}"] = tickers
    if len(dims) != 1:
        raise ValueError(f"news feature dimensions differ between splits: {sorted(dims)}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return {
        "path": str(out_path),
        "news_dim": int(dims.pop()),
        "coverage": {
            split: float(payload[f"mask_{split}"].mean()) for split in SPLITS
        },
    }


def _align_docs(
    dates: np.ndarray,
    tickers: np.ndarray,
    docs_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(docs_path, allow_pickle=False) as data:
        if "X_docs" not in data.files:
            raise ValueError(f"{docs_path} has no X_docs")
        X_docs = data["X_docs"]
        doc_dates = pd.to_datetime(data["dates"])
        doc_tickers = data["tickers"].astype(str)
        doc_mask = (
            data["doc_mask"].astype(bool)
            if "doc_mask" in data.files
            else np.any(X_docs != 0, axis=2)
        )
        mask = (
            data["mask"].astype(bool)
            if "mask" in data.files
            else doc_mask.any(axis=1)
        )
    lookup = {
        (ticker, date): index
        for index, (ticker, date) in enumerate(zip(doc_tickers, doc_dates))
    }
    aligned = np.zeros((len(dates), X_docs.shape[1], X_docs.shape[2]), dtype=np.float32)
    aligned_mask = np.zeros(len(dates), dtype=bool)
    aligned_doc_mask = np.zeros((len(dates), X_docs.shape[1]), dtype=bool)
    for index, (ticker, date) in enumerate(zip(tickers.astype(str), pd.to_datetime(dates))):
        source = lookup.get((ticker, date))
        if source is not None:
            aligned[index] = X_docs[source]
            aligned_mask[index] = bool(mask[source])
            aligned_doc_mask[index] = doc_mask[source]
    return aligned, aligned_mask, aligned_doc_mask


def build_doc_dataset(
    price_windows: str | Path,
    doc_paths: dict[str, str | Path],
    out_path: str | Path,
) -> dict:
    with np.load(price_windows, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    payload = {}
    shapes = set()
    for split in SPLITS:
        dates = arrays[f"dates_{split}"]
        tickers = arrays[f"tickers_{split}"]
        X_docs, mask, doc_mask = _align_docs(dates, tickers, doc_paths[split])
        shapes.add((X_docs.shape[1], X_docs.shape[2]))
        payload[f"X_docs_{split}"] = X_docs
        payload[f"mask_{split}"] = mask
        payload[f"doc_mask_{split}"] = doc_mask
        payload[f"dates_{split}"] = dates
        payload[f"tickers_{split}"] = tickers
    if len(shapes) != 1:
        raise ValueError(f"document shapes differ between splits: {sorted(shapes)}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    k, dim = shapes.pop()
    return {
        "path": str(out_path),
        "k": int(k),
        "dim": int(dim),
        "coverage": {
            split: float(payload[f"mask_{split}"].mean()) for split in SPLITS
        },
    }
