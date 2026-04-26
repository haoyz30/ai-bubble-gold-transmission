"""
08_override_interaction.py
===========================
Test the "override" hypothesis: when the dollar strengthens sharply, the
ABI → Gold primary channel is suppressed.

Specification
-------------
    Gold_t  =  α + β1·ABI_t + β2·USD_strong_t + β3·(ABI_t × USD_strong_t)
                + γ·controls + ε_t

USD_strong_t = 1 if ΔDXY_t > +1 standard deviation (dollar-strength shock)

H_override:  β3 < 0  (interaction suppresses the primary channel)
"""

from pathlib import Path
import pandas as pd
import statsmodels.api as sm
import numpy as np

DATA_DIR    = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    panel = pd.read_parquet(DATA_DIR / "panel_daily.parquet")
    abi   = pd.read_parquet(DATA_DIR / "abi_series.parquet")
    df = panel.join(abi, how="inner").dropna()
    df["ABI"] = df["eta_AI"]

    sigma = df["Dollar_Return"].std()
    df["USD_strong"] = (df["Dollar_Return"] > sigma).astype(int)
    df["ABI_x_USDstrong"] = df["ABI"] * df["USD_strong"]

    controls = ["VIX_Change", "TIP_Return", "SPY_Return", "BEI", "GPR"]
    df = df.dropna(subset=["Gold_Return", "ABI"] + controls)

    X = sm.add_constant(df[["ABI", "USD_strong", "ABI_x_USDstrong"] + controls])
    fit = sm.OLS(df["Gold_Return"], X).fit(cov_type="HC1")
    print(fit.summary())

    out = {
        "ABI_main":              fit.params["ABI"],
        "USD_strong":            fit.params["USD_strong"],
        "ABI_x_USDstrong":       fit.params["ABI_x_USDstrong"],
        "ABI_x_USDstrong_pval":  fit.pvalues["ABI_x_USDstrong"],
        "n":                     int(fit.nobs),
        "r2":                    fit.rsquared,
    }
    pd.Series(out).to_csv(RESULTS_DIR / "override_interaction.csv")
    print(f"[OK] {RESULTS_DIR / 'override_interaction.csv'}")


if __name__ == "__main__":
    main()
