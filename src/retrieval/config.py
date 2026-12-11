from __future__ import annotations

from pathlib import Path

from src.data.pipeline import load_config, resolve

DEFAULTS = {
    "news_filtered": "data/processed/news_filtered.csv",
    "index_dir": "data/index",
    "results_dir": "data/results",
    "model_dir": "models/finbert",
    "max_chars": 4000,
    "bm25": {"k1": 1.5, "b": 0.75},
    "dense": {"batch_size": 32, "max_length": 256, "dtype": "float16"},
    "top_k": 5,
    "candidate_factor": 20,
    "hybrid_alpha": 0.5,
}


def retrieval_settings(path: str | Path | None = None):
    root, config = load_config(path)
    raw = config.get("retrieval", {})
    cfg = {**DEFAULTS, **raw}
    cfg["bm25"] = {**DEFAULTS["bm25"], **raw.get("bm25", {})}
    cfg["dense"] = {**DEFAULTS["dense"], **raw.get("dense", {})}
    return root, config, cfg


def retrieval_paths(path: str | Path | None = None) -> dict[str, Path]:
    root, _, cfg = retrieval_settings(path)
    return {
        "news_filtered": resolve(cfg["news_filtered"], root),
        "index_dir": resolve(cfg["index_dir"], root),
        "results_dir": resolve(cfg["results_dir"], root),
        "model_dir": resolve(cfg["model_dir"], root),
    }


def config_tickers(config: dict) -> list[str]:
    return [str(entry["ticker"]).upper() for entry in config["stock_universe"]]


def company_name(ticker: str, config: dict) -> str:
    for entry in config["stock_universe"]:
        if str(entry["ticker"]).upper() == ticker.upper():
            return str(entry.get("company", ticker))
    return ticker


def default_query(ticker: str, config: dict) -> str:
    return f"{ticker} {company_name(ticker, config)} stock news"
