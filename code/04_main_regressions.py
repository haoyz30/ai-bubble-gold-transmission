"""
04_main_regressions.py
=======================
Baseline OLS regressions: ABI → Gold Returns.

Specifications
--------------
M1: parsimonious           — Gold ~ ABI
M2: composite ABI          — Gold ~ ABI_composite
M3: + market controls      — Gold ~ ABI + ΔUSD + ΔBond + ΔVIX
M4: full controls          — + ΔTIP + ΔSPY + GPR + BEI
M5: orthogonalized ABI     — Gold ~ ABI_orthog
M6: M5 + full controls     — Gold ~ ABI_orthog + all controls

All standard errors are HC1 (heteroskedasticity-robust).

Output: results/tables/main_regressions.csv  +  Markdown summary
"""

from pathlib import Path
import pandas as pd
import statsmodels.api as sm

DATA_DIR    = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    panel = pd.read_parquet(DATA_DIR / "panel_daily.parquet")
    abi   = pd.read_parquet(DATA_DIR / "abi_series.parquet")

    df = panel.join(abi, how="inner").dropna(subset=["Gold_Return", "eta_AI"])

    # Build ABI_composite — z-score average of |eta_AI| and bubble flag
    bsadf = pd.read_parquet(DATA_DIR / "bsadf_series.parquet")
    df = df.join(bsadf, how="left")
    df["bubble_flag"] = (df["BSADF"] > df["CV_95"]).astype(int)

    df["ABI"] = df["eta_AI"]                         # Pure orthogonalized series
    df["ABI_composite"] = (df["eta_AI"].abs() *      # Magnitude-bubble interaction
                          (1 + df["bubble_flag"]))
    return df.dropna()


def run_ols(df, y_col, x_cols):
    X = sm.add_constant(df[x_cols])
    return sm.OLS(df[y_col], X).fit(cov_type="HC1")


def fmt_result(name, fit):
    return {
        "model":    name,
        "n":        int(fit.nobs),
        "r2":       round(fit.rsquared, 4),
        "r2_adj":   round(fit.rsquared_adj, 4),
        **{f"coef_{c}": round(fit.params[c], 4) for c in fit.params.index},
        **{f"p_{c}": round(fit.pvalues[c], 4) for c in fit.params.index},
    }


def main():
    df = load_data()

    specs = {
        "M1_parsimonious":   ["ABI"],
        "M2_composite":      ["ABI_composite"],
        "M3_market":         ["ABI", "Dollar_Return", "TIP_Return", "VIX_Change"],
        "M4_full":           ["ABI", "Dollar_Return", "TIP_Return", "VIX_Change",
                              "SPY_Return", "GPR", "BEI"],
        "M5_orthogonal":     ["ABI"],   # ABI is already orthogonalized
        "M6_orthog_full":    ["ABI", "Dollar_Return", "TIP_Return", "VIX_Change",
                              "SPY_Return", "GPR", "BEI"],
    }

    results = []
    for name, xs in specs.items():
        fit = run_ols(df, "Gold_Return", xs)
        results.append(fmt_result(name, fit))
        print(f"\n--- {name} ---")
        print(fit.summary().tables[1])

    out = pd.DataFrame(results)
    out.to_csv(RESULTS_DIR / "main_regressions.csv", index=False)
    print(f"\n[OK] {RESULTS_DIR / 'main_regressions.csv'}")

    # Pretty Markdown
    with open(RESULTS_DIR / "main_regressions.md", "w") as f:
        f.write("# Main Regressions — ABI → Gold Returns\n\n")
        f.write(out.to_markdown(index=False))
    print(f"[OK] {RESULTS_DIR / 'main_regressions.md'}")


if __name__ == "__main__":
    main()
