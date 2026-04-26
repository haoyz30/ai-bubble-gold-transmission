"""
05_mediation_imai.py
=====================
Causal mediation analysis (Imai, Keele & Yamamoto 2010) for the channel:

    ABI  ──→  Δ Dollar  ──→  Gold Return
              (mediator)

We decompose the total effect of ABI on Gold into:
    ACME — Average Causal Mediation Effect (transmitted through the dollar)
    ADE  — Average Direct Effect          (residual direct channel)
    Total = ACME + ADE

Sensitivity analysis (Imai et al. 2010, §6) bounds ρ*: the smallest
correlation between mediator and outcome residuals at which the mediation
effect would be overturned.

Implementation note
-------------------
We use a parametric two-equation system (linear mediator, linear outcome)
with non-parametric bootstrap (1,000 reps) for confidence intervals.
For sensitivity bounds we follow the closed-form formulas of Imai et al.
(2010), eq. (12)–(14).

Output: results/tables/mediation_results.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from tqdm import tqdm

DATA_DIR    = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NBOOT = 1000


# ---------------------------------------------------------------------------
# CORE MEDIATION ESTIMATION
# ---------------------------------------------------------------------------
def fit_mediation(df, treat, mediator, outcome, controls):
    """Two-equation linear mediation."""
    Xm = sm.add_constant(df[[treat] + controls])
    fit_m = sm.OLS(df[mediator], Xm).fit(cov_type="HC1")
    a = fit_m.params[treat]                # treatment → mediator

    Xy = sm.add_constant(df[[treat, mediator] + controls])
    fit_y = sm.OLS(df[outcome], Xy).fit(cov_type="HC1")
    b = fit_y.params[mediator]             # mediator  → outcome (control treat)
    c_dir = fit_y.params[treat]            # direct effect

    acme  = a * b
    ade   = c_dir
    total = acme + ade
    prop_med = acme / total if total != 0 else np.nan

    return dict(a=a, b=b, ACME=acme, ADE=ade, Total=total,
                Prop_Mediated=prop_med,
                fit_m=fit_m, fit_y=fit_y)


# ---------------------------------------------------------------------------
# NON-PARAMETRIC BOOTSTRAP CIs
# ---------------------------------------------------------------------------
def bootstrap_mediation(df, treat, mediator, outcome, controls, nboot=NBOOT):
    rng = np.random.default_rng(42)
    n = len(df)

    def one_boot(seed):
        idx = rng.integers(0, n, size=n) if seed is None else \
              np.random.default_rng(seed).integers(0, n, size=n)
        sub = df.iloc[idx]
        try:
            r = fit_mediation(sub, treat, mediator, outcome, controls)
            return r["ACME"], r["ADE"], r["Total"], r["Prop_Mediated"]
        except Exception:
            return np.nan, np.nan, np.nan, np.nan

    boots = Parallel(n_jobs=-1)(
        delayed(one_boot)(b) for b in tqdm(range(nboot), desc="Bootstrap"))
    arr = np.array(boots)
    cis = {
        "ACME_CI95":  np.nanpercentile(arr[:, 0], [2.5, 97.5]).tolist(),
        "ADE_CI95":   np.nanpercentile(arr[:, 1], [2.5, 97.5]).tolist(),
        "Total_CI95": np.nanpercentile(arr[:, 2], [2.5, 97.5]).tolist(),
        "Prop_Med_CI95": np.nanpercentile(arr[:, 3], [2.5, 97.5]).tolist(),
    }
    return cis


# ---------------------------------------------------------------------------
# IMAI SENSITIVITY (closed-form rho*)
# ---------------------------------------------------------------------------
def imai_sensitivity(med_result):
    """Closed-form sensitivity bound for parametric mediation.

    rho* is the correlation between the mediator and outcome residuals
    at which the ACME would be exactly zero.
    """
    fit_m = med_result["fit_m"]
    fit_y = med_result["fit_y"]
    sigma_m = np.sqrt(fit_m.mse_resid)
    sigma_y = np.sqrt(fit_y.mse_resid)
    a = med_result["a"]
    b = med_result["b"]
    # rho* solves a * (b + rho * sigma_y / sigma_m) = 0  ==>  rho* = -b * sigma_m / sigma_y
    rho_star = -b * sigma_m / sigma_y
    return float(rho_star)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    panel = pd.read_parquet(DATA_DIR / "panel_daily.parquet")
    abi   = pd.read_parquet(DATA_DIR / "abi_series.parquet")
    df = panel.join(abi, how="inner").dropna()
    df["ABI"] = df["eta_AI"]

    treat   = "ABI"
    mediator = "Dollar_Return"
    outcome  = "Gold_Return"
    controls = ["VIX_Change", "TIP_Return", "SPY_Return", "BEI", "GPR"]

    # Drop rows missing any controls
    df = df.dropna(subset=[treat, mediator, outcome] + controls)
    print(f"[INFO] N = {len(df):,}")

    # 1. Point estimate
    med = fit_mediation(df, treat, mediator, outcome, controls)
    print(f"\nACME  = {med['ACME']:+.4f}")
    print(f"ADE   = {med['ADE']:+.4f}")
    print(f"Total = {med['Total']:+.4f}")
    print(f"Prop. mediated = {med['Prop_Mediated']:.1%}")

    # 2. Bootstrap CIs
    cis = bootstrap_mediation(df, treat, mediator, outcome, controls)
    for k, v in cis.items():
        print(f"{k}: [{v[0]:+.4f}, {v[1]:+.4f}]")

    # 3. Sensitivity bound
    rho_star = imai_sensitivity(med)
    print(f"\nImai sensitivity ρ* = {rho_star:.3f}")

    # Save
    out = {
        "ACME":          med["ACME"],
        "ADE":           med["ADE"],
        "Total":         med["Total"],
        "Prop_Mediated": med["Prop_Mediated"],
        "rho_star":      rho_star,
        **cis,
    }
    pd.Series(out).to_csv(RESULTS_DIR / "mediation_results.csv")
    print(f"[OK] {RESULTS_DIR / 'mediation_results.csv'}")


if __name__ == "__main__":
    main()
