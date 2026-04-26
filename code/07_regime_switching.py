"""
07_regime_switching.py
=======================
Markov regime-switching estimation of the ABI → Gold transmission coefficient
across two latent states (interpreted ex-post as bubble vs. non-bubble).

Specification (Hamilton 1989; Krolzig 1997)
-------------------------------------------
    Gold_t  =  α(s_t) + β(s_t) · ABI_t  +  γ · controls_t  +  σ(s_t) · ε_t
    s_t ∈ {0, 1}  with transition matrix  P = [[p00, p01], [p10, p11]]

We allow regime-switching of the intercept, slope on ABI, and residual
variance, but NOT of the control coefficients (parsimony).

Triangulation: Smoothed regime-1 probabilities are compared with GSADF
bubble episodes from script 03 (Pearson correlation reported).

Output: results/tables/regime_switching.csv  +  smoothed probabilities
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR    = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    panel = pd.read_parquet(DATA_DIR / "panel_daily.parquet")
    abi   = pd.read_parquet(DATA_DIR / "abi_series.parquet")
    bsadf = pd.read_parquet(DATA_DIR / "bsadf_series.parquet")

    df = panel.join(abi, how="inner").join(bsadf, how="left")
    df["ABI"] = df["eta_AI"]
    df["bubble_flag_gsadf"] = (df["BSADF"] > df["CV_95"]).astype(int)

    controls = ["Dollar_Return", "VIX_Change", "TIP_Return", "SPY_Return"]
    df = df.dropna(subset=["Gold_Return", "ABI"] + controls)
    print(f"[INFO] N = {len(df):,}")

    # ---- Markov regime switching: switching intercept + slope on ABI ----
    exog_switching = sm.add_constant(df[["ABI"]])     # intercept + ABI slope switch
    exog_static    = df[controls]                      # controls fixed across regimes

    # statsmodels MarkovRegression (single endogenous variable)
    # Combine into one design matrix: switching first, then static
    full_exog = pd.concat([exog_switching, exog_static], axis=1)

    msr = sm.tsa.MarkovRegression(
        endog       = df["Gold_Return"],
        k_regimes   = 2,
        exog        = full_exog,
        switching_variance = True,
        # Switch the first 2 columns (const, ABI), keep the rest fixed
        switching_exog = [True, True] + [False] * len(controls),
    ).fit(em_iter=20, maxiter=200)

    print(msr.summary())

    # Smoothed regime probabilities
    smoothed = msr.smoothed_marginal_probabilities
    df["P_regime1"] = smoothed[1].values

    # Triangulation with GSADF
    corr = df[["P_regime1", "bubble_flag_gsadf"]].corr().iloc[0, 1]
    print(f"\nCorrelation(P_regime1, GSADF bubble flag) = {corr:.3f}")

    # Save
    df[["ABI", "Gold_Return", "P_regime1", "bubble_flag_gsadf"]].to_parquet(
        DATA_DIR / "regime_probabilities.parquet")

    out = {
        "params":        msr.params.to_dict(),
        "transition_matrix": msr.regime_transition.tolist(),
        "loglik":        msr.llf,
        "n":             int(msr.nobs),
        "corr_with_GSADF": corr,
    }
    pd.Series({**out["params"], "loglik": out["loglik"], "n": out["n"],
               "corr_with_GSADF": out["corr_with_GSADF"]}
              ).to_csv(RESULTS_DIR / "regime_switching.csv")
    print(f"[OK] {RESULTS_DIR / 'regime_switching.csv'}")


if __name__ == "__main__":
    main()
