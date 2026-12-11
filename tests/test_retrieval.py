from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from src.retrieval import docs
from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.dense import mean_pool
from src.retrieval.retrieve import rrf_fuse


def test_tokenize():
    assert tokenize("Apple's stock rises, the market falls") == ["apple", "stock", "rises", "market", "falls"]


def test_normalize_news():
    news = pd.DataFrame(
        {
            "date": [
                "2024-01-02T14:00:00+00:00",
                "2024-01-02T15:00:00+00:00",
                "2024-01-03T14:00:00+00:00",
                "2024-01-04T14:00:00+00:00",
            ],
            "ticker": ["AAPL", "AAPL", "MSFT", "NVDA"],
            "title": ["Apple rises", "Apple rises", "Microsoft falls", "Nvidia news"],
            "article": ["good " * 100, "good " * 100, "bad " * 100, "chip " * 100],
            "publisher": ["p"] * 4,
            "url": ["u1", "u2", "u3", "u4"],
        }
    )
    out = docs.normalize_news(news, tickers=["AAPL", "MSFT"], max_chars=50)
    assert len(out) == 2
    assert out["doc_id"].is_unique
    assert set(out["ticker"]) == {"AAPL", "MSFT"}
    assert out["text"].str.len().max() <= 50
    assert str(out["date_et"].dt.tz) == "None"


def test_docs_save_load():
    frame = pd.DataFrame(
        {
            "doc_id": ["A-000000"],
            "ticker": ["A"],
            "date_utc": [pd.Timestamp("2024-01-02", tz="UTC")],
            "date_et": [pd.Timestamp("2024-01-01 19:00")],
            "year": [2024],
            "title": ["t"],
            "text": ["hello"],
            "publisher": ["p"],
            "url": ["u"],
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = docs.save_docs(frame, Path(tmp) / "docs.parquet")
        loaded = docs.load_docs(path)
    assert loaded.equals(frame)


def test_bm25_search_and_cutoff():
    frame = pd.DataFrame(
        {
            "doc_id": ["a", "b", "c"],
            "ticker": ["A"] * 3,
            "date_et": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "text": ["apple stock rises", "banana fruit", "apple earnings fall"],
        }
    )
    index = BM25Index.from_frame(frame)
    results = index.search("apple", k=2)
    assert results[0]["doc_id"] in {"a", "c"}
    filtered = index.search("apple", k=2, cutoff="2024-01-01")
    assert [item["doc_id"] for item in filtered] == ["a"]


def test_bm25_unknown_query_returns_nothing():
    frame = pd.DataFrame(
        {
            "doc_id": ["a", "b"],
            "ticker": ["A", "A"],
            "date_et": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "text": ["apple stock", "banana fruit"],
        }
    )
    index = BM25Index.from_frame(frame)
    assert index.search("zzzz", k=2) == []


def test_rrf_fuse():
    bm25 = [
        {"doc_id": "a", "score": 1.0},
        {"doc_id": "b", "score": 0.9},
    ]
    dense = [
        {"doc_id": "b", "score": 0.8},
        {"doc_id": "c", "score": 0.7},
    ]
    fused = rrf_fuse(bm25, dense, k=2, alpha=0.5)
    assert fused[0]["doc_id"] == "b"
    assert {item["doc_id"] for item in fused} == {"a", "b"}


def test_mean_pool():
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [9.0, 9.0]]])
    mask = torch.tensor([[1, 1, 0]])
    pooled = mean_pool(hidden, mask)
    assert torch.allclose(pooled, torch.tensor([[2.0, 2.0]]))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
