from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from src.data.pipeline import load_config, resolve

ETF_SYMBOLS = {
    "AGG", "ARKK", "BIL", "BND", "DIA", "EEM", "EMB", "GLD", "HYG", "IBB",
    "IWM", "JETS", "JNK", "KRE", "LQD", "QQQ", "QID", "QLD", "SCHD", "SCHX",
    "SGOV", "SLV", "SMH", "SOXX", "SPY", "SPXU", "SQQQ", "TQQQ", "TLT", "TMF",
    "TMV", "UPRO", "USO", "USFR", "UVXY", "VB", "VBR", "VEA", "VIG", "VOO",
    "VTI", "VTV", "VUG", "VWO", "VXX", "VYM", "XBI", "XHB", "XLB", "XLC",
    "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "XME",
    "XOP", "ITB", "ITA", "IVV", "IJH", "IJR", "IWD", "IWF", "IWN", "IWO",
    "VOO", "SCHF", "SCHB", "VO", "VV", "BNDX", "MUB", "SHV", "TFLO",
}


def load_top_symbols(path: str | Path) -> list[str]:
    df = pd.read_csv(path)
    column = "symbol" if "symbol" in df.columns else df.columns[0]
    return [str(value).strip().upper() for value in df[column].dropna()]


def scan_history(zip_path: str | Path, start: str = "2010-01-01", end: str = "2023-12-31") -> pd.DataFrame:
    zip_path = Path(zip_path)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        members = [
            name
            for name in archive.namelist()
            if name.startswith("full_history/")
            and name.lower().endswith(".csv")
            and "__MACOSX" not in name
        ]
        for name in members:
            ticker = Path(name).stem.upper()
            try:
                with archive.open(name) as handle:
                    df = pd.read_csv(handle, usecols=["date", "close", "volume"])
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df.dropna(subset=["date"])
                start_date = df["date"].min()
                end_date = df["date"].max()
                window = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].copy()
                close = pd.to_numeric(window["close"], errors="coerce")
                volume = pd.to_numeric(window["volume"], errors="coerce")
                dollar_volume = (close * volume).replace([float("inf"), float("-inf")], pd.NA).dropna()
                rows.append(
                    {
                        "ticker": ticker,
                        "rows": int(len(window)),
                        "start": start_date,
                        "end": end_date,
                        "dollar_volume_median": float(dollar_volume.median()) if len(dollar_volume) else float("nan"),
                        "dollar_volume_mean": float(dollar_volume.mean()) if len(dollar_volume) else float("nan"),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "ticker": ticker,
                        "rows": 0,
                        "start": pd.NaT,
                        "end": pd.NaT,
                        "dollar_volume_median": float("nan"),
                        "dollar_volume_mean": float("nan"),
                        "error": str(exc),
                    }
                )
    stats = pd.DataFrame(rows)
    max_rows = max(int(stats["rows"].max()), 1)
    stats["coverage_ratio"] = stats["rows"] / max_rows
    return stats.sort_values(["coverage_ratio", "dollar_volume_median"], ascending=False)


def select_universe(
    stats: pd.DataFrame,
    priority: list[str],
    top_companies: list[str] | None = None,
    n: int = 500,
    min_coverage: float = 0.8,
) -> pd.DataFrame:
    stats = stats.copy()
    stats["ticker"] = stats["ticker"].astype(str).str.upper()
    selected: list[dict] = []
    chosen: set[str] = set()
    by_ticker = stats.set_index("ticker")

    for ticker in priority:
        ticker = ticker.upper()
        if ticker in by_ticker.index and ticker not in chosen:
            row = by_ticker.loc[ticker].to_dict()
            row["ticker"] = ticker
            row["reason"] = "priority"
            selected.append(row)
            chosen.add(ticker)

    top_set = set(top_companies or [])
    matched_top = set()
    for symbol in top_set:
        for candidate in (symbol, symbol.replace(".", "-")):
            if candidate in by_ticker.index:
                matched_top.add(candidate)
                break

    top_stats = stats[
        stats["ticker"].isin(matched_top)
        & ~stats["ticker"].isin(chosen)
        & (stats["coverage_ratio"] >= min_coverage)
    ].sort_values(
        ["dollar_volume_median", "dollar_volume_mean", "coverage_ratio"],
        ascending=False,
        na_position="last",
    )
    for row in top_stats.to_dict("records"):
        if len(selected) >= n:
            break
        ticker = row["ticker"]
        if ticker in chosen:
            continue
        row["reason"] = "top_company"
        selected.append(row)
        chosen.add(ticker)

    if len(selected) < n:
        qualified = stats[stats["coverage_ratio"] >= min_coverage]
        remaining = qualified[~qualified["ticker"].isin(chosen) & ~qualified["ticker"].isin(ETF_SYMBOLS)].sort_values(
            ["dollar_volume_median", "coverage_ratio", "rows"],
            ascending=False,
            na_position="last",
        )
        for row in remaining.to_dict("records"):
            if len(selected) >= n:
                break
            row["reason"] = "coverage_fill"
            selected.append(row)
            chosen.add(row["ticker"])

    if len(selected) < n:
        remaining = stats[~stats["ticker"].isin(chosen) & ~stats["ticker"].isin(ETF_SYMBOLS)].sort_values(
            ["coverage_ratio", "rows", "dollar_volume_median"],
            ascending=False,
            na_position="last",
        )
        for row in remaining.to_dict("records"):
            if len(selected) >= n:
                break
            row["reason"] = "coverage_fill"
            selected.append(row)
            chosen.add(row["ticker"])

    result = pd.DataFrame(selected).head(n).reset_index(drop=True)
    result.insert(0, "rank", range(1, len(result) + 1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-config", default="setting/config_500.yaml")
    parser.add_argument("--out-csv", default="data/processed/universe_500_selection.csv")
    parser.add_argument("--top-symbols", default="setting/company_symbols.csv")
    args = parser.parse_args()

    root, config = load_config(args.config)
    weights_zip = resolve("data/raw/full_history.zip", root)
    stats = scan_history(weights_zip)
    priority = [entry["ticker"].upper() for entry in config["stock_universe"]]
    top_companies = load_top_symbols(resolve(args.top_symbols, root)) if args.top_symbols else []
    selected = select_universe(
        stats, priority, top_companies=top_companies, n=args.n, min_coverage=args.min_coverage
    )

    out_csv = resolve(args.out_csv, root)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out_csv, index=False)
    report = {
        "n": int(len(selected)),
        "min_coverage": args.min_coverage,
        "reason_counts": selected["reason"].value_counts().to_dict(),
        "coverage_min": float(selected["coverage_ratio"].min()),
        "coverage_max": float(selected["coverage_ratio"].max()),
        "source_zip": str(weights_zip),
    }
    report_path = out_csv.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, default=str))

    existing = {entry["ticker"].upper(): entry for entry in config["stock_universe"]}
    universe = []
    for row in selected.itertuples(index=False):
        ticker = str(row.ticker).upper()
        old = existing.get(ticker, {})
        universe.append(
            {
                "sector": old.get("sector", "Unknown"),
                "ticker": ticker,
                "company": old.get("company", ticker),
            }
        )
    config["project"]["dataset_id"] = str(args.n)
    config["stock_universe"] = universe
    for key in ("prices_dir", "output_dir", "report", "manifest"):
        config.get("data", {}).pop(key, None)
    for key in ("news_filtered", "news_daily", "news_daily_et", "index_dir", "results_dir"):
        config.get("retrieval", {}).pop(key, None)
    out_config = resolve(args.out_config, root)
    out_config.parent.mkdir(parents=True, exist_ok=True)
    out_config.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    print(json.dumps(report, indent=2, default=str))
    print("wrote", out_csv)
    print("wrote", out_config)


if __name__ == "__main__":
    main()
