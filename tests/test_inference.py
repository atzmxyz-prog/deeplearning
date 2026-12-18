from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.inference import (
    FEATURES,
    ROOT,
    make_input_window,
    model_info,
    parse_alpha_vantage_daily,
    predict_fresh,
    ret_stats,
)


def test_parse_alpha_vantage_daily():
    payload = {
        "Time Series (Daily)": {
            "2024-01-02": {
                "1. open": "10.0",
                "2. high": "11.0",
                "3. low": "9.0",
                "4. close": "10.5",
                "5. volume": "1000",
            }
        }
    }
    df = parse_alpha_vantage_daily(payload)
    assert len(df) == 1
    assert df.iloc[0]["close"] == 10.5
    assert df.iloc[0]["adj close"] == 10.5
    assert df.iloc[0]["volume"] == 1000.0


def test_parse_alpha_vantage_error():
    with pytest.raises(ValueError, match="rate limit"):
        parse_alpha_vantage_daily({"Note": "rate limit reached"})


def test_make_input_window_normalizes_last_rows():
    dates = pd.date_range("2024-01-01", periods=3)
    df = pd.DataFrame({"date": dates, **{f: np.arange(3) + i for i, f in enumerate(FEATURES)}})
    scaler = {
        "mean": {f: 1.0 for f in FEATURES},
        "std": {f: 2.0 for f in FEATURES},
    }
    window = make_input_window(df, FEATURES[:2], 2, scaler)
    assert window.shape == (1, 2, 2)
    assert np.allclose(window[0], [[0.0, 0.5], [0.5, 1.0]])
    with pytest.raises(ValueError):
        make_input_window(df, FEATURES[:2], 5, scaler)


def test_fresh_inference_matches_saved_prediction():
    checkpoint = ROOT / "experiments" / "E06_attention_bilstm" / "seeds" / "seed_7" / "checkpoint.pt"
    predictions_path = checkpoint.parent / "predictions.csv"
    prices_path = ROOT / "data" / "processed" / "prices_checked_30" / "NVDA.csv"
    if not (checkpoint.exists() and predictions_path.exists() and prices_path.exists()):
        pytest.skip("local dataset/checkpoint artifacts not present")

    from src.data.pipeline import add_features, load_config, load_prices
    from src.inference import load_scaler

    root, config = load_config(ROOT / "setting" / "config.yaml")
    prices = add_features(load_prices(prices_path, "NVDA", config["data"].get("repairs", {})))
    date = pd.Timestamp("2023-12-27")
    info = model_info("E06_attention_bilstm")
    assert info is not None
    window = make_input_window(prices, info.features, info.window, load_scaler(), date)
    ret_mean, ret_std = ret_stats(info.window)
    pred_ret, prob_up = predict_fresh("E06_attention_bilstm", "7", window, ret_mean, ret_std)
    saved = pd.read_csv(predictions_path)
    row = saved[(saved["ticker"] == "NVDA") & (saved["date"] == "2023-12-27")].iloc[0]
    assert abs(pred_ret - row["yret_pred"]) < 1e-6
    assert abs(prob_up - row["prob_up"]) < 1e-6
    assert root == ROOT


def test_parse_yahoo_rss():
    xml = """<?xml version="1.0"?><rss><channel><item>
    <title>Nvidia headline</title>
    <description>Some summary</description>
    <link>https://example.com/a</link>
    <pubDate>Fri, 18 Dec 2026 13:04:25 +0000</pubDate>
    </item></channel></rss>"""
    from src.inference import parse_yahoo_rss

    df = parse_yahoo_rss(xml)
    assert len(df) == 1
    assert df.iloc[0]["title"] == "Nvidia headline"
    assert df.iloc[0]["date_et"] == pd.Timestamp("2026-12-18 08:04:25")


def test_live_news_retrieval_matches_local_artifacts():
    required = [
        ROOT / "models" / "finbert" / "config.json",
        ROOT / "data" / "index_30" / "dense" / "NVDA.npy",
        ROOT / "data" / "features_30" / "e08_hybrid_docs.npz",
        ROOT / "data" / "features_30" / "price_windows.npz",
    ]
    if not all(path.exists() for path in required):
        pytest.skip("local retrieval/FinBERT artifacts not present")
    from src.inference import live_news_context

    empty = pd.DataFrame(columns=["date_utc", "date_et", "title", "description", "url"])
    context, retrieved = live_news_context("E08_ra_dt_lstm/hybrid", "NVDA", "2023-12-27", empty)
    with np.load(ROOT / "data" / "features_30" / "price_windows.npz") as windows:
        dates = pd.to_datetime(windows["dates_test"])
        tickers = windows["tickers_test"]
    index = np.where((tickers == "NVDA") & (dates == pd.Timestamp("2023-12-27")))[0][0]
    with np.load(ROOT / "data" / "features_30" / "e08_hybrid_docs.npz") as docs:
        stored_docs = docs["X_docs_test"][index]
        stored_mask = docs["doc_mask_test"][index]
    assert len(retrieved) == 5
    assert np.allclose(context["docs"], stored_docs)
    assert np.array_equal(context["doc_mask"], stored_mask)
