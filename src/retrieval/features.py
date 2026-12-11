from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.pipeline import resolve
from src.retrieval.config import default_query, retrieval_paths, retrieval_settings
from src.retrieval.retrieve import Retriever, parse_cutoff


def build_features(
    method: str = "hybrid",
    split: str = "test",
    k: int = 5,
    alpha: float = 0.5,
    out_path: str | Path | None = None,
    limit: int | None = None,
    index_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    representation: str = "auto",
) -> dict:
    if representation == "auto":
        representation = "scores" if method == "bm25" else "embedding"
    if representation not in {"scores", "embedding"}:
        raise ValueError(f"unknown representation: {representation}")
    if method != "bm25" and representation == "scores":
        raise ValueError("score representation is only available for BM25")
    root, config, cfg = retrieval_settings()
    paths = retrieval_paths()
    index_dir = Path(index_dir) if index_dir else paths["index_dir"]
    model_dir = Path(model_dir) if model_dir else paths["model_dir"]
    data_dir = resolve(config["data"]["output_dir"], root)
    windows = np.load(data_dir / "price_windows.npz", allow_pickle=False)
    dates = pd.to_datetime(windows[f"dates_{split}"])
    tickers = windows.get(f"tickers_{split}", windows["tickers"])
    if len(tickers) != len(dates):
        raise ValueError("price_windows.npz split tickers do not match split dates")
    pairs = pd.DataFrame({"ticker": tickers, "date": dates})
    if limit:
        pairs = pairs.head(limit)

    retriever = Retriever(index_dir, model_dir)
    market_close = config["project"].get("market_close_time", "16:00")
    timezone = config["project"].get("timezone", "America/New_York")
    vectors = []
    mask = []
    nonempty = 0
    for row in pairs.itertuples(index=False):
        ticker = str(row.ticker).upper()
        cutoff = parse_cutoff(str(pd.Timestamp(row.date).date()), market_close, timezone)
        results = retriever.search(
            ticker,
            default_query(ticker, config),
            cutoff,
            method,
            k,
            alpha,
            int(cfg["candidate_factor"]),
        )
        if method == "bm25" and representation == "scores":
            scores = [float(item["score"]) for item in results[:k]]
            vectors.append(np.asarray(scores + [0.0] * (k - len(scores)), dtype=np.float32))
            mask.append(bool(results))
            nonempty += 1 if results else 0
            continue
        dense = retriever.dense(ticker)
        docs = [dense.embedding(item["doc_id"]) for item in results]
        docs = [doc for doc in docs if doc is not None]
        if docs:
            vectors.append(np.mean(np.stack(docs), axis=0))
            mask.append(True)
            nonempty += 1
        else:
            vectors.append(np.zeros(dense.embeddings.shape[1], dtype=np.float32))
            mask.append(False)

    X = np.stack(vectors).astype(np.float32) if vectors else np.empty((0, 0), dtype=np.float32)
    out_path = (
        Path(out_path)
        if out_path
        else index_dir / "features" / f"{method}_{representation}_k{k}_{split}.npz"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X_news=X,
        mask=np.asarray(mask, dtype=bool),
        dates=pairs["date"].to_numpy(),
        tickers=np.asarray(pairs["ticker"], dtype=str),
        method=method,
        representation=representation,
        k=k,
        alpha=alpha,
        coverage=nonempty / max(len(pairs), 1),
    )
    return {
        "path": str(out_path),
        "samples": int(len(pairs)),
        "nonempty": int(nonempty),
        "coverage": float(nonempty / max(len(pairs), 1)),
        "dim": int(X.shape[1]) if X.ndim == 2 else 0,
        "representation": representation,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cache aggregated retrieval features")
    parser.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--index-dir", default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--representation", default="auto", choices=["auto", "scores", "embedding"])
    args = parser.parse_args(argv)
    print(json.dumps(build_features(
        args.method, args.split, args.k, args.alpha, args.out, args.limit,
        args.index_dir, args.model_dir, args.representation,
    ), indent=2))


if __name__ == "__main__":
    main()
