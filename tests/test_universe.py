from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.pipeline import load_prices
from src.data.universe import extract_prices, filter_news
from src.data.select_universe import select_universe


def _write_prices(path, dates, close, volume):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "adj close": close,
            "volume": volume,
        }
    ).to_csv(path, index=False)


def test_reverse_split_repair():
    tmp_path = Path(tempfile.mkdtemp())
    dates = pd.bdate_range("2020-01-01", periods=30)
    close = np.r_[np.full(15, 6.82), np.full(15, 43.7)]
    path = tmp_path / "AAA.csv"
    _write_prices(path, dates, close, np.ones(30))
    repairs = {
        "split_adjust": {"date": str(dates[15].date()), "factors": {"AAA": 0.156}},
    }
    df = load_prices(path, "AAA", repairs)
    assert abs(df.iloc[0]["close"] - 43.7) < 0.1
    assert abs(df.iloc[-1]["close"] - 43.7) < 1e-9


def test_assign_trading_day_cutoff():
    from src.data.sentiment import assign_trading_day

    days = pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    )
    dates = pd.Series(
        pd.to_datetime(
            [
                "2024-01-03 14:00:00+00:00",
                "2024-01-03 22:00:00+00:00",
                "2024-01-05 22:00:00+00:00",
                "2024-01-06 15:00:00+00:00",
            ]
        )
    )
    out = assign_trading_day(dates, days)
    assert str(out.iloc[0].date()) == "2024-01-03"
    assert str(out.iloc[1].date()) == "2024-01-04"
    assert str(out.iloc[2].date()) == "2024-01-08"
    assert str(out.iloc[3].date()) == "2024-01-08"


def test_price_audit_tables():
    from src.data import audit

    frame = pd.DataFrame(
        {
            "ticker": ["A", "A", "B"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02"]),
            "open": [1.0, 1.0, 1.0],
            "high": [1.0, 1.0, 1.0],
            "low": [1.0, 1.0, 1.0],
            "close": [1.0, 1.05, 1.0],
            "adj close": [1.0, 1.05, 1.0],
            "volume": [10, 10, 10],
        }
    )
    assert len(audit.coverage_table(frame)) == 2
    assert audit.quality_summary(frame)["duplicate_dates"] == 0
    assert audit.extreme_returns(frame).empty
    assert len(audit.adjusted_close_jumps(frame)) == 1


def test_extract_prices_preserves_unrelated_files():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prices = root / "prices"
        prices.mkdir()
        unrelated = prices / "OLD.csv"
        unrelated.write_text("keep")
        archive = root / "full_history.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr(
                "full_history/AAA.csv",
                "date,open,high,low,close,adj close,volume\n"
                "2024-01-02,1,1,1,1,1,10\n",
            )
        extract_prices(archive, ["AAA"], prices)
        assert (prices / "AAA.csv").exists()
        assert unrelated.read_text() == "keep"


def test_extract_prices_missing_ticker_keeps_existing_files():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prices = root / "prices"
        prices.mkdir()
        existing = prices / "AAA.csv"
        existing.write_text("old")
        archive = root / "full_history.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr(
                "full_history/BBB.csv",
                "date,open,high,low,close,adj close,volume\n"
                "2024-01-02,1,1,1,1,1,10\n",
            )
        try:
            extract_prices(archive, ["AAA"], prices)
        except ValueError:
            pass
        else:
            raise AssertionError("missing ticker was accepted")
        assert existing.read_text() == "old"


def test_filter_news_failure_preserves_existing_output():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "news.csv"
        out.write_text("old")
        try:
            filter_news(root / "missing.csv", out, ["AAA"], verbose=False)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing news file was accepted")
        assert out.read_text() == "old"


def test_filter_news_keeps_title_only_articles():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "news.csv"
        out = root / "out.csv"
        pd.DataFrame(
            [
                {
                    "Date": "2015-01-02T12:00:00Z",
                    "Stock_symbol": "AAA",
                    "Article_title": "Company reports a material event with no body",
                    "Article": "",
                    "Publisher": "p",
                    "Url": "u1",
                },
                {
                    "Date": "2015-01-03T12:00:00Z",
                    "Stock_symbol": "AAA",
                    "Article_title": "",
                    "Article": "",
                    "Publisher": "p",
                    "Url": "u2",
                },
            ]
        ).to_csv(src, index=False)
        result = filter_news(src, out, ["AAA"], start="2015-01-01", end="2015-02-01", verbose=False)
        kept = pd.read_csv(out)
        assert result["kept"] == 1
        assert kept["title"].tolist() == ["Company reports a material event with no body"]


def test_select_universe_top_then_coverage():
    stats = pd.DataFrame(
        [
            {"ticker": "AAA", "rows": 100, "coverage_ratio": 0.5, "dollar_volume_median": 1.0, "dollar_volume_mean": 1.0, "start": pd.Timestamp("2020-01-01"), "end": pd.Timestamp("2020-06-01")},
            {"ticker": "BBB", "rows": 200, "coverage_ratio": 0.9, "dollar_volume_median": 10.0, "dollar_volume_mean": 10.0, "start": pd.Timestamp("2020-01-01"), "end": pd.Timestamp("2020-06-01")},
            {"ticker": "CCC", "rows": 200, "coverage_ratio": 0.9, "dollar_volume_median": 20.0, "dollar_volume_mean": 20.0, "start": pd.Timestamp("2020-01-01"), "end": pd.Timestamp("2020-06-01")},
            {"ticker": "DDD", "rows": 180, "coverage_ratio": 0.85, "dollar_volume_median": 5.0, "dollar_volume_mean": 5.0, "start": pd.Timestamp("2020-01-01"), "end": pd.Timestamp("2020-06-01")},
        ]
    )
    selected = select_universe(stats, ["AAA"], top_companies=["CCC", "BBB"], n=4, min_coverage=0.8)
    assert selected["ticker"].tolist() == ["AAA", "CCC", "BBB", "DDD"]
    assert selected["reason"].tolist() == ["priority", "top_company", "top_company", "coverage_fill"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
