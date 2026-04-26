"""
02_abi_construction.py
=======================
Construct the AI Bubble Index (ABI) following the residual-orthogonalization
approach of Phillips, Shi & Yu (2015), adapted for AI-equity markets.

Pipeline:
    1. Load AI basket returns from panel_daily.parquet
    2. Orthogonalize against Fama-French 5 factors + XLK (tech sector)
    3. Cumulate residuals into a price-level series IC_t
    4. Save IC_t for downstream GSADF testing

Why orthogonalize?
    - We want to isolate the "AI-specific" component of returns
    - FF5 strips standard risk-factor variation (market, size, value, profitability, investment)
    - XLK strips aggregate technology-sector co-movement
    - The residual η_t reflects AI-specific narrative / sentiment shocks
    - Cumulating to IC_t = Σ η_s yields a price-level series suitable for
      explosive-root testing (Phillips et al. require I(1) or higher)

Output: data/abi_series.parquet
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# LOAD INPUTS
# ---------------------------------------------------------------------------
def load_panel():
    return pd.read_parquet(DATA_DIR / "panel_daily.parquet")


def load_ff5(path=DATA_DIR / "ff5_daily.csv"):
    """Fama-French 5 factors + RF, daily, downloaded from Kenneth French Library."""
    ff = pd.read_csv(path, index_col=0, parse_dates=True)
    # Standardize column names
    rename = {"Mkt-RF": "MKT", "SMB": "SMB", "HML": "HML",
              "RMW": "RMW", "CMA": "CMA", "RF": "RF"}
    ff = ff.rename(columns=rename) / 100.0   # KFL reports in percent
    return ff


# ---------------------------------------------------------------------------
# ORTHOGONALIZATION
# ---------------------------------------------------------------------------
def orthogonalize(ai_ret, ff5, xlk_ret):
    """Run AI_excess_t = α + β·MKT + β·SMB + β·HML + β·RMW + β·CMA + β·XLK_excess + η_t

    Returns:
        residual η_t — the "pure" AI-specific component
    """
    df = pd.concat([ai_ret, ff5, xlk_ret], axis=1).dropna()
    df = df.rename(columns={ai_ret.name: "AI", xlk_ret.name: "XLK"})

    # Excess returns over RF
    df["AI_ex"]  = df["AI"]  - df["RF"]
    df["XLK_ex"] = df["XLK"] - df["RF"]

    X = sm.add_constant(df[["MKT", "SMB", "HML", "RMW", "CMA", "XLK_ex"]])
    model = sm.OLS(df["AI_ex"], X).fit(cov_type="HC1")

    print("\n=== Orthogonalization regression ===")
    print(model.summary().tables[1])
    print(f"R² = {model.rsquared:.4f}, n = {int(model.nobs):,}")

    eta = model.resid.rename("eta_AI")
    return eta, model


# ---------------------------------------------------------------------------
# CUMULATIVE RESIDUAL → "Price-level" series
# ---------------------------------------------------------------------------
def cumulate(eta):
    """Cumulative sum makes the series I(1)+, suitable for explosive-root tests."""
    ic = eta.cumsum().rename("IC_AI")
    return ic


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    panel = load_panel()
    ff5 = load_ff5()

    eta, model = orthogonalize(
        ai_ret  = panel["AI_RET"],
        ff5     = ff5[["MKT", "SMB", "HML", "RMW", "CMA", "RF"]],
        xlk_ret = panel["XLK_Return"],
    )

    ic = cumulate(eta)

    # Save
    out = pd.concat([eta, ic], axis=1)
    out_path = DATA_DIR / "abi_series.parquet"
    out.to_parquet(out_path)
    print(f"\n[OK] Wrote {len(out):,} rows → {out_path}")

    # Also save the orthogonalization regression coefficients for the appendix
    coef_path = DATA_DIR / "orthogonalization_coefs.csv"
    pd.DataFrame({"coef": model.params, "se": model.bse,
                  "t": model.tvalues, "p": model.pvalues}).to_csv(coef_path)
    print(f"[OK] Coefficients → {coef_path}")


if __name__ == "__main__":
    main()
