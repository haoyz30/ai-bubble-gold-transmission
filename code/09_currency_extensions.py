"""
09_currency_extensions.py
==========================
Replicate the override mechanism across six bilateral currency pairs to test
whether dollar-channel suppression is USD-specific (it is) or universal.

Currencies: EUR, GBP, JPY, CNY, CHF, AUD (all vs. USD)

Output: results/tables/currency_robustness.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.api as sm
import yfinance as yf

DATA_DIR    = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Yahoo FX tickers (USD per unit of base, so a rise = USD weakness vs base)
FX_TICKERS = {
    "EUR": "EURUSD=X",
    "GBP": "GBPUSD=X",
    "JPY": "JPYUSD=X",
    "CNY": "CNYUSD=X",
    "CHF": "CHFUSD=X",
    "AUD": "AUDUSD=X",
}


def main():
    panel = pd.read_parquet(DATA_DIR / "panel_daily.parquet")
    abi   = pd.read_parquet(DATA_DIR / "abi_series.parquet")

    fx = yf.download(list(FX_TICKERS.values()),
                     start=panel.index.min(), end=panel.index.max(),
                     auto_adjust=True, progress=False)["Close"]
    fx_ret = np.log(fx).diff()
    fx_ret.columns = list(FX_TICKERS.keys())

    df = panel.join(abi, how="inner").join(fx_ret, how="left").dropna()
    df["ABI"] = df["eta_AI"]

    rows = []
    for ccy in FX_TICKERS:
        # Build "FX-strong" indicator (this currency strong means USD weak)
        sigma = df[ccy].std()
        df[f"{ccy}_strong"]   = (df[ccy] > sigma).astype(int)
        df[f"ABI_x_{ccy}str"] = df["ABI"] * df[f"{ccy}_strong"]

        X = sm.add_constant(df[["ABI", f"{ccy}_strong", f"ABI_x_{ccy}str",
                                "VIX_Change", "TIP_Return", "SPY_Return"]])
        fit = sm.OLS(df["Gold_Return"], X).fit(cov_type="HC1")
        rows.append({
            "ccy":          ccy,
            "ABI_main":     fit.params["ABI"],
            "interaction":  fit.params[f"ABI_x_{ccy}str"],
            "interaction_p": fit.pvalues[f"ABI_x_{ccy}str"],
            "n":            int(fit.nobs),
            "r2":           fit.rsquared,
        })
        print(f"{ccy}: interaction = {fit.params[f'ABI_x_{ccy}str']:+.4f} "
              f"(p = {fit.pvalues[f'ABI_x_{ccy}str']:.3f})")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "currency_robustness.csv", index=False)
    print(f"\n[OK] {RESULTS_DIR / 'currency_robustness.csv'}")


if __name__ == "__main__":
    main()
