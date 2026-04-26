"""
01_data_construction.py
========================
Build the daily panel for the AI Bubble → Gold transmission analysis.

Sample: 4 Jan 2015 – 19 Apr 2026  (2,816 trading days)
Output: data/panel_daily.parquet

Variables constructed:
    - AI sub-index returns (custom basket: NVDA, MSFT, GOOG, META, AMZN, AAPL, AVGO, TSM)
    - Gold returns (GLD)
    - Dollar returns (DXY)
    - VIX, TIP, SPY, BEI, GPR controls
    - Fama-French 5 factors (downloaded separately)
    - XLK technology sector ETF (used in orthogonalization step)

Usage:
    python code/01_data_construction.py
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import yfinance as yf
from pandas_datareader import data as pdr

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
START_DATE = "2015-01-01"
END_DATE   = "2026-04-19"
OUT_DIR    = Path(__file__).resolve().parent.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# AI basket — large-cap names that dominate AI capex / valuation narrative
AI_BASKET = ["NVDA", "MSFT", "GOOG", "META", "AMZN", "AAPL", "AVGO", "TSM"]

# Macro / market controls
TICKERS = {
    "GLD": "Gold ETF",
    "DXY": "US Dollar Index",
    "^VIX": "VIX",
    "TIP": "Inflation-protected Treasuries",
    "SPY": "S&P 500",
    "XLK": "Technology Sector ETF",
}

FRED_SERIES = {
    "BEI":  "T10YIE",          # 10-year breakeven inflation
    "GPR":  "GPR",             # Geopolitical Risk Index (Caldara-Iacoviello)
    "DXY_FRED": "DTWEXBGS",    # Trade-weighted dollar (alt source)
}


# ---------------------------------------------------------------------------
# DATA FETCH
# ---------------------------------------------------------------------------
def fetch_yahoo(ticker_list, start, end):
    """Pull adjusted-close prices from Yahoo Finance."""
    print(f"[YH] Fetching {len(ticker_list)} tickers from Yahoo …")
    df = yf.download(ticker_list, start=start, end=end,
                     auto_adjust=True, progress=False)["Close"]
    return df.dropna(how="all")


def fetch_fred(series_dict, start, end):
    """Pull macro series from FRED."""
    print(f"[FRED] Fetching {len(series_dict)} series …")
    out = {}
    for name, code in series_dict.items():
        try:
            s = pdr.DataReader(code, "fred", start, end)
            out[name] = s.iloc[:, 0]
        except Exception as e:
            print(f"  [warn] {code}: {e}")
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# AI SUB-INDEX (equal-weighted basket)
# ---------------------------------------------------------------------------
def build_ai_index(prices: pd.DataFrame) -> pd.Series:
    """Equal-weighted return of the AI basket — value-neutral but covers capex story."""
    available = [t for t in AI_BASKET if t in prices.columns]
    if len(available) < 4:
        raise ValueError("Too few AI basket tickers retrieved.")
    rets = np.log(prices[available]).diff()
    return rets.mean(axis=1).rename("AI_RET")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    # 1. Yahoo prices
    yahoo_tickers = list(TICKERS.keys()) + AI_BASKET
    prices = fetch_yahoo(yahoo_tickers, START_DATE, END_DATE)

    # 2. AI basket return
    ai_ret = build_ai_index(prices)

    # 3. Macro / market controls (returns or levels as appropriate)
    market_rets = np.log(prices[["GLD", "DXY", "SPY", "TIP", "XLK"]]).diff()
    market_rets.columns = ["Gold_Return", "Dollar_Return", "SPY_Return",
                           "TIP_Return", "XLK_Return"]
    vix_chg = prices["^VIX"].diff().rename("VIX_Change")

    # 4. FRED macro
    fred = fetch_fred(FRED_SERIES, START_DATE, END_DATE)

    # 5. Combine on trading-day calendar
    panel = pd.concat([ai_ret, market_rets, vix_chg, fred], axis=1).sort_index()
    panel = panel.dropna(subset=["AI_RET", "Gold_Return", "Dollar_Return"])

    # 6. Winsorize at 1%/99% — financial-market data has heavy tails
    for col in panel.select_dtypes(include=np.number).columns:
        lo, hi = panel[col].quantile([0.01, 0.99])
        panel[col] = panel[col].clip(lo, hi)

    # 7. Save
    out_path = OUT_DIR / "panel_daily.parquet"
    panel.to_parquet(out_path)
    print(f"\n[OK] Wrote {len(panel):,} rows × {panel.shape[1]} cols → {out_path}")
    print(f"     Date range: {panel.index.min().date()} → {panel.index.max().date()}")


if __name__ == "__main__":
    main()
