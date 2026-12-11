from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.retrieval.bm25 import BM25Index
from src.retrieval.config import default_query, retrieval_paths, retrieval_settings
from src.retrieval.dense import DenseIndex, encode_query, load_encoder


def parse_cutoff(value: str, market_close: str = "16:00", timezone: str = "America/New_York") -> pd.Timestamp:
    text = str(value)
    timestamp = pd.Timestamp(text)
    if timestamp.tzinfo is not None:
        return timestamp.tz_convert(timezone).tz_localize(None)
    if len(text) <= 10:
        hour, minute = (int(part) for part in market_close.split(":"))
        return timestamp + pd.Timedelta(hours=hour, minutes=minute)
    return timestamp


def rrf_fuse(
    bm25_results: list[dict],
    dense_results: list[dict],
    k: int = 5,
    alpha: float = 0.5,
    offset: int = 60,
) -> list[dict]:
    scores: dict[str, float] = defaultdict(float)
    meta: dict[str, dict] = {}
    for rank, item in enumerate(bm25_results, start=1):
        doc = item["doc_id"]
        scores[doc] += (1 - alpha) / (offset + rank)
        meta.setdefault(doc, item)
    for rank, item in enumerate(dense_results, start=1):
        doc = item["doc_id"]
        scores[doc] += alpha / (offset + rank)
        meta.setdefault(doc, item)
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:k]
    return [
        {"doc_id": doc, "score": float(score), "date_et": meta[doc].get("date_et")}
        for doc, score in ranked
    ]


class Retriever:
    def __init__(self, index_dir: str | Path, model_dir: str | Path | None = None):
        self.index_dir = Path(index_dir)
        self.model_dir = Path(model_dir) if model_dir else None
        self._bm25: dict[str, BM25Index] = {}
        self._dense: dict[str, DenseIndex] = {}
        self._encoder = None
        self._query_cache: dict[str, np.ndarray] = {}

    def bm25(self, ticker: str) -> BM25Index:
        ticker = ticker.upper()
        if ticker not in self._bm25:
            path = self.index_dir / "bm25" / f"{ticker}.pkl"
            if not path.exists():
                raise FileNotFoundError(f"BM25 index missing: {path}")
            self._bm25[ticker] = BM25Index.load(path)
        return self._bm25[ticker]

    def dense(self, ticker: str) -> DenseIndex:
        ticker = ticker.upper()
        if ticker not in self._dense:
            base = self.index_dir / "dense" / ticker
            if not base.with_suffix(".npy").exists():
                raise FileNotFoundError(f"Dense index missing: {base}.npy")
            self._dense[ticker] = DenseIndex.load(base)
        return self._dense[ticker]

    def encoder(self):
        if self._encoder is None:
            if self.model_dir is None:
                raise ValueError("model_dir is required for dense retrieval")
            self._encoder = load_encoder(self.model_dir)
        return self._encoder

    def query_vector(self, query: str) -> np.ndarray:
        if query not in self._query_cache:
            tokenizer, model, device = self.encoder()
            self._query_cache[query] = encode_query(query, tokenizer, model, device)
        return self._query_cache[query]

    def search(
        self,
        ticker: str,
        query: str,
        cutoff,
        method: str = "hybrid",
        k: int = 5,
        alpha: float = 0.5,
        candidate_factor: int = 20,
    ) -> list[dict]:
        cutoff = pd.Timestamp(cutoff)
        method = method.lower()
        candidates = max(k * candidate_factor, 50)
        if method == "bm25":
            return self.bm25(ticker).search(query, k, cutoff)
        if method == "dense":
            return self.dense(ticker).search(self.query_vector(query), k, cutoff)
        if method == "hybrid":
            bm25_results = self.bm25(ticker).search(query, candidates, cutoff)
            dense_results = self.dense(ticker).search(self.query_vector(query), candidates, cutoff)
            return rrf_fuse(bm25_results, dense_results, k, alpha)
        raise ValueError(f"unknown retrieval method: {method}")


def main(argv: list[str] | None = None) -> None:
    root, config, cfg = retrieval_settings()
    paths = retrieval_paths()
    parser = argparse.ArgumentParser(description="Query BM25 / dense / hybrid retrieval")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--query", default=None)
    parser.add_argument("--cutoff", required=True, help="YYYY-MM-DD or ISO timestamp")
    parser.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--k", type=int, default=int(cfg["top_k"]))
    parser.add_argument("--alpha", type=float, default=float(cfg["hybrid_alpha"]))
    parser.add_argument("--index-dir", default=str(paths["index_dir"]))
    parser.add_argument("--model-dir", default=str(paths["model_dir"]))
    args = parser.parse_args(argv)
    query = args.query or default_query(args.ticker, config)
    cutoff = parse_cutoff(
        args.cutoff,
        config["project"].get("market_close_time", "16:00"),
        config["project"].get("timezone", "America/New_York"),
    )
    retriever = Retriever(args.index_dir, args.model_dir)
    results = retriever.search(
        args.ticker, query, cutoff, args.method, args.k, args.alpha,
        int(cfg["candidate_factor"]),
    )
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
