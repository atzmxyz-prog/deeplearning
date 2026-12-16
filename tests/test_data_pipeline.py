from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.pipeline import build_dataset, load_config, load_prices


def _write_prices(path, dates, close, volume):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "adj close": close,
            "volume": volume,
        }
    )
    df.to_csv(path, index=False)


def test_build_dataset():
    tmp_path = Path(tempfile.mkdtemp())
    dates = pd.bdate_range("2020-01-01", periods=90)
    rng = np.random.default_rng(0)
    for ticker in ["AAA", "BBB"]:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        volume = rng.integers(1_000_000, 2_000_000, len(dates)).astype(float)
        _write_prices(tmp_path / "prices" / f"{ticker}.csv", dates, close, volume)

    config = {
        "stock_universe": [{"ticker": "AAA"}, {"ticker": "BBB"}],
        "data": {
            "prices_dir": "prices",
            "output_dir": "features",
            "window": 10,
            "first_prediction": "2020-01-01",
            "features": ["logret", "sma10_ratio", "volume_z20"],
            "split": {
                "train_start": "2020-01-01",
                "train_end": "2020-02-15",
                "val_end": "2020-03-15",
            },
            "repairs": {},
        },
    }
    summary = build_dataset(config, tmp_path)
    out = tmp_path / "features"
    assert (out / "price_features.csv").exists()
    assert (out / "scaler.json").exists()
    assert (out / "splits.json").exists()

    data = np.load(out / "price_windows.npz", allow_pickle=False)
    assert data["X_train"].ndim == 3
    assert data["X_train"].shape[1:] == (10, 3)
    assert not np.isnan(data["X_train"]).any()
    assert len(data["X_train"]) == summary["split"]["train"]["windows"] > 0
    assert len(data["X_val"]) == summary["split"]["val"]["windows"] > 0
    assert len(data["X_test"]) == summary["split"]["test"]["windows"] > 0
    assert pd.to_datetime(data["dates_train"]).max() < pd.Timestamp("2020-02-15")
    assert pd.to_datetime(data["dates_test"]).min() >= pd.Timestamp("2020-03-15")


def test_load_prices_repairs():
    tmp_path = Path(tempfile.mkdtemp())
    dates = pd.bdate_range("2020-01-01", periods=30)
    close = np.r_[np.full(15, 200.0), np.full(15, 100.0)]
    path = tmp_path / "AAA.csv"
    _write_prices(path, dates, close, np.ones(30))
    repairs = {
        "bad_rows": {"AAA": [str(dates[3].date())]},
        "split_adjust": {"date": str(dates[15].date()), "factors": {"AAA": 2.0}},
    }
    df = load_prices(path, "AAA", repairs)
    assert len(df) == 29
    assert pd.Timestamp(dates[3]) not in set(df["date"])
    assert abs(df.iloc[0]["close"] - 100.0) < 1e-9
    assert abs(df.iloc[-1]["close"] - 100.0) < 1e-9


def test_ticker_without_windows():
    tmp_path = Path(tempfile.mkdtemp())
    dates = pd.bdate_range("2020-01-01", periods=90)
    rng = np.random.default_rng(0)
    for ticker in ["SHORT", "LONG"]:
        n = 5 if ticker == "SHORT" else len(dates)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        volume = rng.integers(1_000_000, 2_000_000, n).astype(float)
        _write_prices(tmp_path / "prices" / f"{ticker}.csv", dates[:n], close, volume)

    config = {
        "stock_universe": [{"ticker": "SHORT"}, {"ticker": "LONG"}],
        "data": {
            "prices_dir": "prices",
            "output_dir": "features",
            "window": 10,
            "first_prediction": "2020-01-01",
            "features": ["logret", "sma10_ratio", "volume_z20"],
            "split": {
                "train_start": "2020-01-01",
                "train_end": "2020-02-15",
                "val_end": "2020-03-15",
            },
            "repairs": {},
        },
    }
    summary = build_dataset(config, tmp_path)
    assert summary["windows"] > 0
    data = np.load(tmp_path / "features" / "price_windows.npz", allow_pickle=False)
    assert data["dates_train"].dtype.kind == "M"
    assert set(data["tickers"]) == {"LONG"}


def test_config_paths_follow_dataset_id():
    tmp_path = Path(tempfile.mkdtemp())
    (tmp_path / "setting").mkdir()
    (tmp_path / "setting" / "config.yaml").write_text(
        """
project:
  dataset_id: "7"
stock_universe:
  - { ticker: AAA }
"""
    )
    root, config = load_config(tmp_path / "setting" / "config.yaml")
    assert root == tmp_path
    assert config["data"]["prices_dir"] == "data/processed/prices_checked_7"
    assert config["data"]["output_dir"] == "data/features_7"
    assert config["retrieval"]["news_filtered"] == "data/processed/news_filtered_7.csv"
    assert config["retrieval"]["news_daily_et"] == "data/processed/news_daily_et_7.csv"
    assert config["retrieval"]["index_dir"] == "data/index_7"


def test_build_fusion_dataset_aligns_and_fills_missing():
    from src.data.fusion import build_fusion_dataset

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        price_path = root / "price_windows.npz"
        arrays = {}
        for split in ("train", "val", "test"):
            arrays[f"dates_{split}"] = pd.to_datetime(
                ["2024-01-01", "2024-01-02"]
            ).to_numpy()
            arrays[f"tickers_{split}"] = np.array(["AAA", "AAA"])
        np.savez_compressed(price_path, **arrays)

        news_paths = {}
        for split in ("train", "val", "test"):
            news_path = root / f"news_{split}.npz"
            np.savez_compressed(
                news_path,
                X_news=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                mask=np.array([True, True]),
                dates=pd.to_datetime(["2024-01-01", "2024-01-02"]).to_numpy(),
                tickers=np.array(["AAA", "AAA"]),
            )
            news_paths[split] = news_path

        result = build_fusion_dataset(price_path, news_paths, root / "e07.npz")
        loaded = np.load(root / "e07.npz", allow_pickle=False)
        assert result["news_dim"] == 2
        assert loaded["X_news_test"].shape == (2, 2)
        assert loaded["mask_test"].tolist() == [True, True]
        assert loaded["dates_train"].shape == (2,)


def test_build_doc_dataset_aligns_tokens():
    from src.data.fusion import build_doc_dataset

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        price_path = root / "price_windows.npz"
        arrays = {}
        for split in ("train", "val", "test"):
            arrays[f"dates_{split}"] = pd.to_datetime(["2024-01-01", "2024-01-02"]).to_numpy()
            arrays[f"tickers_{split}"] = np.array(["AAA", "AAA"])
        np.savez_compressed(price_path, **arrays)
        doc_paths = {}
        for split in ("train", "val", "test"):
            doc_path = root / f"docs_{split}.npz"
            np.savez_compressed(
                doc_path,
                X_docs=np.ones((2, 2, 3), dtype=np.float32),
                mask=np.array([True, True]),
                doc_mask=np.array([[True, True], [True, False]]),
                dates=pd.to_datetime(["2024-01-01", "2024-01-02"]).to_numpy(),
                tickers=np.array(["AAA", "AAA"]),
            )
            doc_paths[split] = doc_path
        result = build_doc_dataset(price_path, doc_paths, root / "e08.npz")
        loaded = np.load(root / "e08.npz", allow_pickle=False)
        assert result["k"] == 2
        assert result["dim"] == 3
        assert loaded["X_docs_test"].shape == (2, 2, 3)
        assert loaded["doc_mask_test"].tolist() == [[True, True], [True, False]]
        assert loaded["mask_test"].tolist() == [True, True]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
