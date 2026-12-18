from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.pipeline import add_features, load_config, load_prices  # noqa: E402
from src.inference import (  # noqa: E402
    FEATURES,
    fetch_alpha_vantage_daily,
    fetch_yahoo_news,
    live_cutoff,
    live_news_context,
    make_input_window,
    model_info,
    news_context,
    predict_fresh,
    ret_stats,
)

MAIN_ORDER = [
    "E01_random_walk",
    "E02_arima",
    "E03_xgboost",
    "E04_lstm",
    "E05_bilstm",
    "E06_attention_bilstm",
    "E06_attention_bilstm_w120",
    "E07_retrieval_concat/bm25",
    "E07_retrieval_concat/dense",
    "E07_retrieval_concat/hybrid",
    "E08_ra_dt_lstm/hybrid",
]
LOCAL_MODE = "Local dataset (fresh inference)"
LIVE_MODE = "Live via Alpha Vantage (price-only)"


def _label_order(label: str) -> tuple[int, int | str]:
    if label in MAIN_ORDER:
        return (0, MAIN_ORDER.index(label))
    return (1, label)


@st.cache_data
def discover_experiments() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in glob.glob(str(ROOT / "experiments/**/seeds/seed_*/predictions.csv"), recursive=True):
        rel = Path(path).relative_to(ROOT / "experiments")
        label = rel.parts[0] if rel.parts[1] == "seeds" else "/".join(rel.parts[:-3])
        seed = rel.parts[-2].removeprefix("seed_")
        found.setdefault(label, []).append(seed)
    return {
        label: sorted(set(seeds), key=int)
        for label, seeds in sorted(found.items(), key=lambda kv: _label_order(kv[0]))
    }


@st.cache_data
def load_config_root() -> tuple[Path, dict]:
    return load_config(ROOT / "setting" / "config.yaml")


@st.cache_data
def load_scaler() -> dict:
    return json.loads((ROOT / "data" / "features_30" / "scaler.json").read_text())


@st.cache_data
def load_predictions(label: str, seed: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "experiments" / label / "seeds" / f"seed_{seed}" / "predictions.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


@st.cache_data
def load_metrics(label: str, seed: str) -> dict:
    path = ROOT / "experiments" / label / "seeds" / f"seed_{seed}" / "metrics.json"
    return json.loads(path.read_text())


@st.cache_data
def load_summary(label: str) -> pd.DataFrame | None:
    path = ROOT / "experiments" / label / "summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0)


@st.cache_data
def load_ticker_prices(ticker: str) -> pd.DataFrame:
    _, config = load_config_root()
    repairs = config.get("data", {}).get("repairs", {})
    prices_dir = ROOT / "data" / "processed" / "prices_checked_30"
    return add_features(load_prices(prices_dir / f"{ticker}.csv", ticker, repairs))


@st.cache_data
def load_news_daily() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "processed" / "news_daily_30.csv", parse_dates=["day"])


@st.cache_data(show_spinner=False)
def run_local_fresh(label: str, seed: str, ticker: str, date_str: str) -> tuple[float, float]:
    info = model_info(label)
    assert info is not None
    date = pd.Timestamp(date_str)
    prices = load_ticker_prices(ticker)
    window = make_input_window(prices, info.features, info.window, load_scaler(), date)
    context = news_context(label, ticker, date)
    ret_mean, ret_std = ret_stats(info.window)
    return predict_fresh(label, seed, window, ret_mean, ret_std, **context)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_prices(ticker: str, api_key: str, full: bool) -> pd.DataFrame:
    return add_features(fetch_alpha_vantage_daily(ticker, api_key, full=full))


@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_news(ticker: str) -> pd.DataFrame:
    return fetch_yahoo_news(ticker)


def render_model_metrics(label: str, seed: str) -> None:
    st.subheader("Model metrics")
    with st.expander(f"Seed {seed} metrics", expanded=True):
        metrics = load_metrics(label, seed)
        metrics_df = pd.DataFrame(
            {"metric": list(metrics), "value": [metrics[k] for k in metrics]}
        )
        st.dataframe(metrics_df, width="stretch", hide_index=True)
    summary = load_summary(label)
    if summary is not None:
        with st.expander("All-seed summary (mean / std)", expanded=False):
            st.dataframe(summary, width="stretch")


def main() -> None:
    st.set_page_config(page_title="RA-DT-LSTM Demo", layout="wide")
    st.title("RA-DT-LSTM — Prediction Demo")

    experiments = discover_experiments()
    if not experiments:
        st.error("No prediction files found under experiments/.")
        return

    with st.sidebar:
        st.header("Selection")
        mode = st.radio("Mode", [LOCAL_MODE, LIVE_MODE])
        labels = list(experiments)
        if mode == LIVE_MODE:
            labels = [label for label in labels if model_info(label) is not None]
        default_label = "E08_ra_dt_lstm/hybrid" if mode == LOCAL_MODE else "E06_attention_bilstm"
        if default_label not in labels:
            default_label = labels[0]
        label = st.selectbox("Model / experiment", labels, index=labels.index(default_label))
        info = model_info(label)
        live_news_only = False
        if mode == LIVE_MODE and info is not None and info.news_variant is not None:
            live_news_only = st.checkbox(
                "Use only recent Yahoo Finance articles for retrieval",
                value=True,
                help="Off = combine Yahoo articles with the local historical FNSPID index, "
                "matching training retrieval; On = retrieve from Yahoo articles only.",
            )
        seed = st.selectbox("Seed", experiments[label])
        _, config = load_config_root()
        tickers = [entry["ticker"] for entry in config["stock_universe"]]
        ticker = st.selectbox("Ticker", tickers, index=tickers.index("NVDA"))
        if mode == LIVE_MODE:
            api_key = st.text_input("Alpha Vantage API key", type="password")
            use_full = st.checkbox("Use full history (premium key)", value=False)
            st.caption(
                "Free keys return the latest 100 raw daily bars (25 requests/day), enough for "
                "60-day models. News models also pull Yahoo Finance RSS headlines and run "
                "FinBERT retrieval."
            )

    if mode == LIVE_MODE:
        st.caption(
            "Live prediction from Alpha Vantage daily bars; prices are raw (unadjusted) "
            "and may differ from the processed FNSPID series used for training. News models "
            "use Yahoo Finance RSS articles embedded with FinBERT."
        )
        if not api_key.strip():
            st.info("Enter an Alpha Vantage API key in the sidebar to fetch live prices.")
            render_model_metrics(label, seed)
            return
        live_news = None
        retrieved_news = None
        try:
            live_prices = fetch_live_prices(ticker, api_key.strip(), use_full)
            if info.news_variant is not None:
                live_news = fetch_live_news(ticker)
        except Exception as exc:
            st.error(f"Live data fetch failed: {exc}")
            render_model_metrics(label, seed)
            return

        valid_rows = live_prices.dropna(subset=list(info.features))
        if len(valid_rows) < info.window:
            st.error(
                f"Not enough valid live bars for a {info.window}-day window; "
                "use full history (premium key) or a shorter-window model."
            )
            render_model_metrics(label, seed)
            return
        valid_start = valid_rows["date"].iloc[info.window - 1]
        bar_dates = live_prices.loc[live_prices["date"] >= valid_start, "date"]
        candidates = set(bar_dates.dt.strftime("%Y-%m-%d").tolist())
        if info.news_variant is not None and live_news is not None and len(live_news):
            news_dates = live_news.loc[live_news["date_et"] >= valid_start, "date_et"]
            candidates |= set(news_dates.dt.strftime("%Y-%m-%d").tolist())
        date_options = sorted(candidates)
        if not date_options:
            st.error("No selectable prediction dates from the fetched live data.")
            render_model_metrics(label, seed)
            return
        default_date = date_options[-1]
        if info.news_variant is not None and live_news is not None and len(live_news):
            with_news = [
                day
                for day in date_options
                if (live_news["date_et"] <= live_cutoff(day)).any()
            ]
            if with_news:
                default_date = with_news[-1]
        date_label = "Prediction date / news cutoff" if info.news_variant is not None else "Prediction date"
        with st.sidebar:
            date_str = st.selectbox(
                date_label,
                date_options,
                index=date_options.index(default_date),
                help="Prices use bars up to this date; news uses articles published before "
                "16:00 ET on this date. Options include dates from Yahoo Finance news.",
            )
        selected_date = pd.Timestamp(date_str)

        try:
            window = make_input_window(
                live_prices, info.features, info.window, load_scaler(), selected_date
            )
            context = {}
            if info.news_variant is not None:
                context, retrieved_news = live_news_context(
                    label,
                    ticker,
                    selected_date,
                    live_news,
                    include_history=not live_news_only,
                )
            ret_mean, ret_std = ret_stats(info.window)
            pred_ret, prob_up = predict_fresh(label, seed, window, ret_mean, ret_std, **context)
        except Exception as exc:
            st.error(f"Live prediction failed: {exc}")
            render_model_metrics(label, seed)
            return

        bars = live_prices[live_prices["date"] <= selected_date]
        latest = bars.iloc[-1]
        cols = st.columns(4)
        cols[0].metric("Predicted next-day return", f"{pred_ret * 100:+.2f}%")
        cols[1].metric(
            "Predicted direction",
            f"{'UP' if prob_up >= 0.5 else 'DOWN'} ({prob_up * 100:.1f}%)",
        )
        cols[2].metric(f"{ticker} close used", f"{float(latest['close']):.2f}")
        cols[3].metric("Price bar date", latest["date"].strftime("%Y-%m-%d"))
        if latest["date"] < selected_date:
            st.caption(
                f"No price bar on or after {date_str}; using the latest available bar "
                f"from {latest['date'].strftime('%Y-%m-%d')}."
            )
        if info.news_variant is not None:
            st.caption(f"News cutoff: {date_str} 16:00 ET")

        st.subheader(f"{ticker} — daily bars up to {date_str}")
        chart = bars.tail(120).set_index("date")[["close"]].rename(columns={"close": "Close"})
        st.line_chart(chart)

        with st.expander(f"Model input window ({info.window} days)", expanded=False):
            st.dataframe(
                bars.tail(info.window)[["date", *info.features]].reset_index(drop=True),
                width="stretch",
                hide_index=True,
            )

        if info.news_variant is not None:
            cutoff = live_cutoff(selected_date)
            used_news = (
                live_news[live_news["date_et"] <= cutoff].reset_index(drop=True)
                if live_news is not None and len(live_news)
                else pd.DataFrame()
            )
            with st.expander(
                f"News retrieval ({info.news_variant}, {len(used_news)} Yahoo articles before cutoff)",
                expanded=True,
            ):
                if used_news.empty:
                    st.info(
                        f"No Yahoo Finance articles published before the {cutoff} cutoff; "
                        "pick a date with news in the sidebar, or the model receives the "
                        "retrieved local/historical vectors only."
                    )
                else:
                    st.dataframe(
                        used_news[["date_et", "title", "url"]]
                        .sort_values("date_et", ascending=False)
                        .reset_index(drop=True),
                        width="stretch",
                        hide_index=True,
                    )
                if retrieved_news is not None and len(retrieved_news):
                    st.caption("Top-5 retrieved documents (input to the model)")
                    st.dataframe(retrieved_news, width="stretch", hide_index=True)
                st.caption(
                    "Yahoo articles are embedded with models/finbert and retrieved with the same "
                    "query/method as training. 'Yahoo only' is a demo mode that differs from "
                    "training's full historical index."
                )

        render_model_metrics(label, seed)
        return

    st.caption(
        "Historical test split (2021-01-04 to 2023-12-27) from the local FNSPID dataset. "
        "Neural models run a fresh forward pass from checkpoint.pt on the selected date's window."
    )

    predictions = load_predictions(label, seed)
    ticker_pred = predictions[predictions["ticker"] == ticker].copy()
    if ticker_pred.empty:
        st.warning(f"No predictions for {ticker} in {label} / seed {seed}.")
        return

    dates = ticker_pred["date"].dt.strftime("%Y-%m-%d").tolist()
    with st.sidebar:
        date_str = st.selectbox("Prediction date", dates, index=len(dates) - 1)
    selected_date = pd.Timestamp(date_str)
    row = ticker_pred[ticker_pred["date"] == selected_date].iloc[0]

    stored_pred = float(row["yret_pred"])
    stored_prob = float(row["prob_up"]) if "prob_up" in row and pd.notna(row["prob_up"]) else None
    pred_ret = stored_pred
    prob_up = stored_prob
    source_note = "Baseline model: replaying saved predictions.csv (no neural checkpoint)."
    if info is not None:
        try:
            pred_ret, prob_up = run_local_fresh(label, seed, ticker, date_str)
            source_note = (
                "Fresh forward pass from checkpoint.pt. "
                f"Difference vs saved prediction: {abs(pred_ret - stored_pred):.2e}."
            )
        except Exception as exc:
            st.warning(f"Fresh inference failed ({exc}); showing saved prediction instead.")

    true_ret = float(row["yret_true"])
    has_prob = prob_up is not None
    pred_dir = "UP" if (prob_up >= 0.5 if has_prob else pred_ret >= 0) else "DOWN"
    true_dir = "UP" if float(row["ydir_true"]) == 1 else "DOWN"

    cols = st.columns(4)
    cols[0].metric("Predicted next-day return", f"{pred_ret * 100:+.2f}%")
    direction_text = f"{pred_dir} ({prob_up * 100:.1f}%)" if has_prob else pred_dir
    cols[1].metric("Predicted direction", direction_text)
    cols[2].metric("Actual next-day return", f"{true_ret * 100:+.2f}%")
    cols[3].metric("Actual direction / hit", f"{true_dir} / {'Yes' if pred_dir == true_dir else 'No'}")
    st.caption(source_note)

    st.subheader(f"{ticker} around {date_str}")
    prices = load_ticker_prices(ticker)
    price_window = prices[prices["date"] <= selected_date].tail(120)
    price_chart = price_window.set_index("date")[["close"]].rename(columns={"close": "Close"})
    st.line_chart(price_chart)

    pred_window = ticker_pred[ticker_pred["date"] <= selected_date].tail(60)
    returns_chart = pred_window.set_index("date")[["yret_true", "yret_pred"]] * 100
    returns_chart = returns_chart.rename(
        columns={"yret_true": "Actual return (%)", "yret_pred": "Predicted return (%)"}
    )
    st.caption("Last 60 test predictions for this ticker")
    st.line_chart(returns_chart)

    features = info.features if info is not None else tuple(FEATURES)
    with st.expander(f"Feature window ({info.window if info else 60} trading days)", expanded=False):
        feature_window = prices[prices["date"] <= selected_date].tail(info.window if info else 60)
        st.dataframe(
            feature_window[["date", *features]].reset_index(drop=True),
            width="stretch",
            hide_index=True,
        )
        st.caption(f"Model input shape: ({info.window if info else 60}, {len(features)})")

    with st.expander("News sentiment around prediction date", expanded=False):
        news = load_news_daily()
        news_window = news[
            (news["ticker"] == ticker)
            & (news["day"] >= selected_date - pd.Timedelta(days=7))
            & (news["day"] <= selected_date + pd.Timedelta(days=7))
        ]
        if news_window.empty:
            st.info("No news sentiment rows for this ticker in the selected window.")
        else:
            st.dataframe(
                news_window[
                    ["day", "sentiment_mean", "sentiment_std", "article_count", "pos_share", "neg_share"]
                ].reset_index(drop=True),
                width="stretch",
                hide_index=True,
            )
        st.caption("Daily FinBERT sentiment aggregates from the FNSPID news corpus.")

    render_model_metrics(label, seed)


if __name__ == "__main__":
    main()
