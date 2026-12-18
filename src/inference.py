from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.models.attention import AttentionBiLSTM
from src.models.bilstm import BiLSTMForecaster
from src.models.fusion import ConcatFusion
from src.models.lstm import LSTMForecaster
from src.models.ra_dt_lstm import RADTLSTM

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "logret",
    "rsi",
    "macd",
    "sma10_ratio",
    "sma20_ratio",
    "vol20",
    "vol_change",
    "volume_z20",
]


@dataclass(frozen=True)
class ModelInfo:
    label: str
    family: str
    window: int
    features: tuple[str, ...]
    news_variant: str | None = None


@lru_cache(maxsize=64)
def model_info(label: str) -> ModelInfo | None:
    path = ROOT / "experiments" / label / "experiment.yaml"
    if not path.exists():
        return None
    meta = yaml.safe_load(path.read_text())
    experiment_id = str(meta.get("experiment_id", ""))
    variant = meta.get("variant")
    cfg = meta.get("model") or {}
    window = int(cfg.get("window", 60))
    if experiment_id == "E04_lstm":
        return ModelInfo(label, "lstm", window, tuple(FEATURES))
    if experiment_id == "E05_bilstm":
        return ModelInfo(label, "bilstm", window, tuple(FEATURES))
    if experiment_id == "E05_feature_ablation":
        dropped = variant.removeprefix("no_") if variant and variant.startswith("no_") else None
        features = tuple(f for f in FEATURES if f != dropped)
        return ModelInfo(label, "bilstm", window, features)
    if experiment_id.startswith("E06_attention_bilstm"):
        return ModelInfo(label, "attention", window, tuple(FEATURES))
    if experiment_id == "E07_retrieval_concat":
        return ModelInfo(label, "concat", window, tuple(FEATURES), variant)
    if experiment_id == "E08_ra_dt_lstm":
        return ModelInfo(label, "radtlstm", window, tuple(FEATURES), variant)
    return None


def build_model(label: str):
    info = model_info(label)
    if info is None:
        raise ValueError(f"{label} is not a neural checkpoint model")
    meta = yaml.safe_load((ROOT / "experiments" / label / "experiment.yaml").read_text())
    cfg = meta["model"]
    n_features = len(info.features)
    if info.family == "lstm":
        return LSTMForecaster(
            n_features,
            hidden=int(cfg["hidden"]),
            layers=int(cfg["layers"]),
            dropout=float(cfg["dropout"]),
            bidirectional=bool(cfg.get("bidirectional", False)),
        )
    if info.family == "bilstm":
        return BiLSTMForecaster(
            n_features,
            hidden=int(cfg["hidden"]),
            layers=int(cfg["layers"]),
            dropout=float(cfg["dropout"]),
        )
    if info.family == "attention":
        return AttentionBiLSTM(
            n_features,
            hidden=int(cfg["hidden"]),
            layers=int(cfg["layers"]),
            dropout=float(cfg["dropout"]),
        )
    if info.family == "concat":
        price = cfg["price"]
        return ConcatFusion(
            n_features,
            news_dim=int(cfg["news_dim"]),
            hidden=int(price["hidden"]),
            layers=int(price["layers"]),
            dropout=float(price["dropout"]),
        )
    price = cfg["price"]
    return RADTLSTM(
        n_features,
        news_dim=int(cfg["news_dim"]),
        hidden=int(price["hidden"]),
        layers=int(price["layers"]),
        dropout=float(price["dropout"]),
        cross_heads=int(price.get("cross_heads", 4)),
        fusion=str(cfg.get("fusion", "cross_attn_gated")),
    )


@lru_cache(maxsize=64)
def load_checkpoint(label: str, seed: str):
    model = build_model(label)
    state = torch.load(
        ROOT / "experiments" / label / "seeds" / f"seed_{seed}" / "checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()
    return model


def load_scaler() -> dict:
    return json.loads((ROOT / "data" / "features_30" / "scaler.json").read_text())


def make_input_window(
    prices: pd.DataFrame,
    features: tuple[str, ...] | list[str],
    window: int,
    scaler: dict,
    end_date: pd.Timestamp | None = None,
) -> np.ndarray:
    rows = prices if end_date is None else prices[prices["date"] <= pd.Timestamp(end_date)]
    rows = rows.sort_values("date").tail(int(window))
    if len(rows) < int(window):
        raise ValueError(f"Need {window} daily bars, got {len(rows)}")
    if rows[list(features)].isna().any().any():
        raise ValueError(
            f"Not enough valid bars for a {window}-day window after feature warm-up; "
            "use full history (premium key) or a shorter-window model"
        )
    mean = np.array([scaler["mean"][f] for f in features], dtype=np.float32)
    std = np.array([scaler["std"][f] for f in features], dtype=np.float32)
    values = rows[list(features)].to_numpy(dtype=np.float32)
    return ((values - mean) / std)[None, :, :]


@lru_cache(maxsize=4)
def ret_stats(window: int) -> tuple[float, float]:
    if int(window) == 60:
        with np.load(ROOT / "data" / "features_30" / "price_windows.npz") as data:
            y = data["yret_train"]
        return float(y.mean()), float(y.std())
    from src.data.pipeline import load_config, make_window_split, make_windows

    _, config = load_config(ROOT / "setting" / "config.yaml")
    panel = pd.read_csv(
        ROOT / "data" / "features_30" / "price_features.csv",
        parse_dates=["date"],
        usecols=["date", "ticker", "target_ret", *FEATURES],
    )
    first = pd.Timestamp(config["data"]["first_prediction"])
    split_name = make_window_split(config["data"]["split"])
    values = []
    for _, group in panel.groupby("ticker", sort=False):
        _, y, dates, next_dates = make_windows(group, FEATURES, int(window), first)
        if not len(y):
            continue
        current = np.array([split_name(pd.Timestamp(d)) for d in dates])
        following = np.array([split_name(pd.Timestamp(d)) for d in next_dates])
        keep = (current == following) & (current == "train")
        values.append(y[keep])
    y = np.concatenate(values)
    return float(y.mean()), float(y.std())


@lru_cache(maxsize=2)
def _load_test_news(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return (
            data["dates_test"].astype("datetime64[ns]"),
            data["tickers_test"],
            data["X_news_test"],
        )


@lru_cache(maxsize=2)
def _load_test_docs(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return (
            data["dates_test"].astype("datetime64[ns]"),
            data["tickers_test"],
            data["X_docs_test"],
            data["doc_mask_test"],
        )


def _row_index(dates: np.ndarray, tickers: np.ndarray, ticker: str, date: pd.Timestamp) -> int:
    matches = np.where((dates == np.datetime64(pd.Timestamp(date))) & (tickers == ticker))[0]
    if not len(matches):
        raise ValueError(f"No stored news/retrieval row for {ticker} on {pd.Timestamp(date).date()}")
    return int(matches[0])


def news_context(label: str, ticker: str, date: pd.Timestamp) -> dict:
    info = model_info(label)
    if info is None or info.news_variant is None:
        return {}
    if info.family == "concat":
        path = str(ROOT / "data" / "features_30" / f"e07_{info.news_variant}_news.npz")
        dates, tickers, news = _load_test_news(path)
        index = _row_index(dates, tickers, ticker, date)
        return {"news": news[index]}
    if info.family == "radtlstm":
        path = str(ROOT / "data" / "features_30" / f"e08_{info.news_variant}_docs.npz")
        dates, tickers, docs, doc_mask = _load_test_docs(path)
        index = _row_index(dates, tickers, ticker, date)
        return {"docs": docs[index], "doc_mask": doc_mask[index]}
    return {}


def predict_fresh(
    label: str,
    seed: str,
    window: np.ndarray,
    ret_mean: float,
    ret_std: float,
    **context,
) -> tuple[float, float]:
    info = model_info(label)
    if info is None:
        raise ValueError(f"{label} is not a neural checkpoint model")
    model = load_checkpoint(label, seed)
    x = torch.tensor(window, dtype=torch.float32)
    with torch.no_grad():
        if info.family == "concat":
            news = torch.tensor(context["news"], dtype=torch.float32).unsqueeze(0)
            pred, logit = model(x, news)
        elif info.family == "radtlstm":
            docs = torch.tensor(context["docs"], dtype=torch.float32).unsqueeze(0)
            mask = torch.tensor(context["doc_mask"], dtype=torch.bool).unsqueeze(0)
            pred, logit = model(x, docs, mask)
        else:
            pred, logit = model(x)
    return float(pred.item()) * ret_std + ret_mean, float(torch.sigmoid(logit).item())


def parse_alpha_vantage_daily(payload: dict) -> pd.DataFrame:
    series = payload.get("Time Series (Daily)")
    if not isinstance(series, dict) or not series:
        message = (
            payload.get("Information")
            or payload.get("Note")
            or payload.get("Error Message")
            or "no daily time series in response"
        )
        raise ValueError(str(message).strip())
    rows = []
    for day, values in series.items():
        row = {"date": pd.Timestamp(day)}
        for name in ("open", "high", "low", "close", "volume"):
            row[name] = float(next(v for k, v in values.items() if k.endswith(name)))
        row["adj close"] = row["close"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def fetch_alpha_vantage_daily(ticker: str, api_key: str, full: bool = False) -> pd.DataFrame:
    params = urllib.parse.urlencode(
        {
            "function": "TIME_SERIES_DAILY",
            "symbol": ticker,
            "outputsize": "full" if full else "compact",
            "datatype": "json",
            "apikey": api_key,
        }
    )
    url = f"https://www.alphavantage.co/query?{params}"
    request = urllib.request.Request(url, headers={"User-Agent": "ra-dt-lstm-demo/1.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        payload = json.load(response)
    return parse_alpha_vantage_daily(payload)


def parse_yahoo_rss(xml_text: str) -> pd.DataFrame:
    import xml.etree.ElementTree as ET
    from datetime import timezone as dt_timezone
    from email.utils import parsedate_to_datetime

    root = ET.fromstring(xml_text)
    rows = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        description = (item.findtext("description") or "").strip()
        link = (item.findtext("link") or "").strip()
        published_text = (item.findtext("pubDate") or "").strip()
        if not published_text:
            continue
        try:
            published = parsedate_to_datetime(published_text)
        except (TypeError, ValueError):
            continue
        if published.tzinfo is None:
            published = published.replace(tzinfo=dt_timezone.utc)
        utc = pd.Timestamp(published).tz_convert("UTC")
        rows.append(
            {
                "date_utc": utc,
                "date_et": utc.tz_convert("America/New_York").tz_localize(None),
                "title": title,
                "description": description,
                "url": link,
            }
        )
    columns = ["date_utc", "date_et", "title", "description", "url"]
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows, columns=columns)
    df = df.drop_duplicates(["title", "url"]).sort_values("date_utc").reset_index(drop=True)
    return df


def fetch_yahoo_news(ticker: str) -> pd.DataFrame:
    url = f"https://finance.yahoo.com/rss/headline?s={urllib.parse.quote(ticker)}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read().decode("utf-8", "ignore")
    except Exception as exc:
        raise RuntimeError(f"Yahoo Finance RSS fetch failed: {exc}") from exc
    df = parse_yahoo_rss(raw)
    df.insert(0, "ticker", ticker.upper())
    return df


def live_cutoff(last_bar_date) -> pd.Timestamp:
    from src.data.pipeline import load_config
    from src.retrieval.retrieve import parse_cutoff

    _, config = load_config(ROOT / "setting" / "config.yaml")
    project = config.get("project", {})
    return parse_cutoff(
        str(pd.Timestamp(last_bar_date).date()),
        project.get("market_close_time", "16:00"),
        project.get("timezone", "America/New_York"),
    )


@lru_cache(maxsize=1)
def _live_news_encoder():
    from src.retrieval.dense import load_encoder

    return load_encoder(ROOT / "models" / "finbert")


@lru_cache(maxsize=64)
def _live_query_vector(query: str) -> np.ndarray:
    from src.retrieval.dense import encode_query

    tokenizer, model, device = _live_news_encoder()
    return encode_query(query, tokenizer, model, device)


@lru_cache(maxsize=32)
def _encode_live_texts(texts: tuple[str, ...]) -> np.ndarray:
    from src.retrieval.dense import encode_texts

    if not texts:
        return np.empty((0, 768), dtype=np.float32)
    tokenizer, model, device = _live_news_encoder()
    return encode_texts(list(texts), tokenizer, model, device, batch_size=16, max_length=256)


def _bm25_scores_for_texts(index, query: str, texts: tuple[str, ...]) -> np.ndarray:
    import math
    from collections import Counter
    from src.retrieval.bm25 import tokenize

    terms = tokenize(query)
    scores = []
    for text in texts:
        freqs = Counter(tokenize(text))
        length = sum(freqs.values())
        score = 0.0
        for term in terms:
            freq = freqs.get(term, 0)
            if not freq:
                continue
            idf = index.idf.get(term, math.log(1 + (index.n_docs + 0.5) / 0.5))
            denom = freq + index.k1 * (1 - index.b + index.b * length / max(index.avgdl, 1e-9))
            score += idf * freq * (index.k1 + 1) / denom
        scores.append(score)
    return np.asarray(scores, dtype=float)


def live_news_context(
    label: str,
    ticker: str,
    last_bar_date,
    news: pd.DataFrame,
    include_history: bool = True,
) -> tuple[dict, pd.DataFrame]:
    info = model_info(label)
    if info is None or info.news_variant is None:
        return {}, pd.DataFrame()

    from src.data.pipeline import load_config
    from src.retrieval.bm25 import BM25Index
    from src.retrieval.config import default_query, retrieval_paths
    from src.retrieval.dense import DenseIndex
    from src.retrieval.retrieve import rrf_fuse

    _, config = load_config(ROOT / "setting" / "config.yaml")
    paths = retrieval_paths(ROOT / "setting" / "config.yaml")
    retrieval_cfg = config.get("retrieval", {})
    ticker = ticker.upper()
    method = info.news_variant or "hybrid"
    k = int(retrieval_cfg.get("top_k", 5))
    candidates = max(k * int(retrieval_cfg.get("candidate_factor", 20)), 50)
    alpha = float(retrieval_cfg.get("hybrid_alpha", 0.5))
    max_chars = int(retrieval_cfg.get("max_chars", 4000))
    cutoff = live_cutoff(last_bar_date)

    used = news[news["date_et"] <= cutoff].reset_index(drop=True) if len(news) else news.copy()
    if len(used) and not pd.api.types.is_datetime64_any_dtype(used["date_et"]):
        used["date_et"] = pd.to_datetime(used["date_et"])
    texts = tuple(
        (
            used["title"].fillna("") + ". " + used["description"].fillna("")
        ).str.slice(0, max_chars).tolist()
    ) if len(used) else tuple()
    new_embeddings = _encode_live_texts(texts) if texts else np.empty((0, 768), dtype=np.float32)
    new_ids = [f"{ticker}-Y{i:06d}" for i in range(len(used))]
    new_dates = (
        used["date_et"].to_numpy(dtype="datetime64[ns]")
        if len(used)
        else np.empty(0, dtype="datetime64[ns]")
    )
    new_titles = dict(zip(new_ids, used["title"].tolist())) if len(used) else {}

    if include_history:
        dense = DenseIndex.load(paths["index_dir"] / "dense" / ticker)
        old_embeddings = dense.embeddings
        old_ids = list(dense.doc_ids)
        old_dates = dense.dates.astype("datetime64[ns]")
        dense_dim = old_embeddings.shape[1]
    else:
        old_embeddings = np.empty((0, 768), dtype=np.float32)
        old_ids = []
        old_dates = np.empty(0, dtype="datetime64[ns]")
        dense_dim = new_embeddings.shape[1] if len(new_embeddings) else 768

    all_ids = old_ids + new_ids
    all_embeddings = (
        np.vstack([old_embeddings, new_embeddings]) if len(new_embeddings) else old_embeddings
    )
    all_dates = np.concatenate([old_dates, new_dates])
    query = default_query(ticker, config)
    query_vector = _live_query_vector(query)
    dense_scores = all_embeddings @ query_vector
    dense_scores = np.where(all_dates <= np.datetime64(cutoff), dense_scores, -np.inf)
    dense_results = []
    for index in np.argsort(-dense_scores):
        if not np.isfinite(dense_scores[index]):
            break
        dense_results.append(
            {
                "doc_id": all_ids[index],
                "score": float(dense_scores[index]),
                "date_et": pd.Timestamp(all_dates[index]),
            }
        )
        if len(dense_results) >= candidates:
            break

    bm25_results = []
    if method in {"bm25", "hybrid"}:
        if include_history:
            bm25 = BM25Index.load(paths["index_dir"] / "bm25" / f"{ticker}.pkl")
            old_scores = bm25.scores(query)
            old_scores = np.where(
                bm25.dates.astype("datetime64[ns]") <= np.datetime64(cutoff), old_scores, -np.inf
            )
            new_scores = _bm25_scores_for_texts(bm25, query, texts) if texts else np.empty(0)
            all_scores = np.concatenate([old_scores, new_scores])
            bm25_dates = np.concatenate([bm25.dates.astype("datetime64[ns]"), new_dates])
            bm25_ids = list(bm25.doc_ids) + new_ids
            for index in np.argsort(-all_scores):
                if not np.isfinite(all_scores[index]) or all_scores[index] <= 0:
                    break
                bm25_results.append(
                    {
                        "doc_id": bm25_ids[index],
                        "score": float(all_scores[index]),
                        "date_et": pd.Timestamp(bm25_dates[index]),
                    }
                )
                if len(bm25_results) >= candidates:
                    break
        elif texts:
            live_docs = pd.DataFrame(
                {
                    "doc_id": new_ids,
                    "date_et": pd.to_datetime(new_dates),
                    "text": list(texts),
                }
            )
            bm25_results = [
                {
                    "doc_id": item["doc_id"],
                    "score": float(item["score"]),
                    "date_et": pd.Timestamp(item["date_et"]),
                }
                for item in BM25Index.from_frame(live_docs).search(query, k=candidates, cutoff=cutoff)
            ]

    if method == "bm25":
        ranked = bm25_results[:k]
    elif method == "dense":
        ranked = dense_results[:k]
    elif method == "hybrid":
        ranked = rrf_fuse(bm25_results, dense_results, k, alpha)
    else:
        raise ValueError(f"unknown retrieval method: {method}")

    id_to_index = {doc_id: index for index, doc_id in enumerate(all_ids)}
    retrieved_rows = []
    embeddings = []
    for item in ranked:
        index = id_to_index.get(item["doc_id"])
        if index is None:
            continue
        embeddings.append(all_embeddings[index])
        retrieved_rows.append(
            {
                "doc_id": item["doc_id"],
                "date_et": item["date_et"],
                "score": item["score"],
                "source": "Yahoo Finance" if item["doc_id"] in new_titles else "historical FNSPID",
                "title": new_titles.get(item["doc_id"], ""),
            }
        )
    retrieved = pd.DataFrame(
        retrieved_rows, columns=["doc_id", "date_et", "score", "source", "title"]
    )

    if info.family == "concat":
        news_vector = (
            np.mean(np.stack(embeddings), axis=0).astype(np.float32)
            if embeddings
            else np.zeros(dense_dim, dtype=np.float32)
        )
        return {"news": news_vector}, retrieved

    docs = np.zeros((k, dense_dim), dtype=np.float32)
    doc_mask = np.zeros(k, dtype=bool)
    for position, embedding in enumerate(embeddings[:k]):
        docs[position] = embedding
        doc_mask[position] = True
    return {"docs": docs, "doc_mask": doc_mask}, retrieved
