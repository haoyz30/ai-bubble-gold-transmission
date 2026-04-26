"""
03_gsadf_bubble_detection.py
=============================
Generalized Supremum ADF (Phillips, Shi & Yu 2015) right-tailed unit-root test
for explosive bubble detection in the AI Bubble Index series.

Algorithm
---------
For window endpoint r2 ∈ [r0, 1] and start point r1 ∈ [0, r2 - r0]:

    BSADF_r2 = sup_{r1 ∈ [0, r2-r0]} ADF_{r1, r2}
    GSADF    = sup_{r2 ∈ [r0, 1]}    BSADF_r2

Critical values are obtained by wild-bootstrap (Harvey, Leybourne & Sollis 2016)
under H_0: y_t is a unit-root process.

Bubble episodes are continuous spans where BSADF_t > CV_{95%, t} for at least
δ·log(T) trading days (default δ = 1).

Output
------
    data/bsadf_series.parquet   — per-day BSADF statistic + critical value
    data/bubble_episodes.csv    — start / end / duration / peak BSADF of each episode
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
R0_FRAC      = 0.01      # minimum window size as fraction of T
NBOOT        = 1000      # wild-bootstrap replications
LAG_MAX      = 5         # max lag for ADF lag-augmentation, BIC-selected
MIN_DURATION = "log_T"   # minimum bubble length: δ·log(T) days, δ=1
SIG_LEVEL    = 0.95
N_JOBS       = -1


# ---------------------------------------------------------------------------
# ADF with BIC lag selection
# ---------------------------------------------------------------------------
def adf_t_stat(y, lag_max=LAG_MAX):
    """Augmented Dickey-Fuller t-statistic on rho.

    Right-tailed test:  H_0: rho = 0 (unit root) vs H_1: rho > 0 (explosive)
    Regression:  Δy_t = α + ρ·y_{t-1} + Σ φ_k Δy_{t-k} + ε_t
    """
    y = np.asarray(y)
    T = len(y)
    if T < 20:
        return np.nan

    dy = np.diff(y)
    # Build design matrix with BIC lag selection
    best_bic = np.inf
    best_t = np.nan
    for k in range(0, lag_max + 1):
        if T - k - 2 < 10:
            continue
        Y = dy[k:]
        X = np.column_stack([
            np.ones(len(Y)),
            y[k:-1],
            *[dy[k - j - 1:-j - 1] if j else dy[k - 1:-1] for j in range(k)],
        ]) if k > 0 else np.column_stack([np.ones(len(Y)), y[k:-1]])

        try:
            res = sm.OLS(Y, X).fit()
            if res.bic < best_bic:
                best_bic = res.bic
                best_t = res.tvalues[1]   # coefficient on y_{t-1}
        except Exception:
            continue
    return best_t


# ---------------------------------------------------------------------------
# BSADF for one endpoint
# ---------------------------------------------------------------------------
def bsadf_at(r2_idx, y, r0):
    """BSADF_{r2} = sup_{r1 ∈ [0, r2-r0]} ADF(y[r1:r2])."""
    T = len(y)
    r0_obs = max(int(r0 * T), 10)
    sup = -np.inf
    # Sweep start point
    for r1 in range(0, r2_idx - r0_obs + 1):
        sub = y[r1:r2_idx + 1]
        if len(sub) < r0_obs:
            continue
        t = adf_t_stat(sub)
        if not np.isnan(t) and t > sup:
            sup = t
    return sup


def gsadf_series(y, r0=R0_FRAC, n_jobs=N_JOBS):
    """Compute the BSADF time series."""
    T = len(y)
    r0_obs = max(int(r0 * T), 10)
    print(f"[GSADF] T = {T:,}, r0 = {r0_obs}, sweeping {T - r0_obs} endpoints …")

    bsadf_vals = Parallel(n_jobs=n_jobs)(
        delayed(bsadf_at)(idx, y, r0)
        for idx in tqdm(range(r0_obs, T), desc="BSADF")
    )
    bsadf = np.full(T, np.nan)
    bsadf[r0_obs:] = bsadf_vals
    return bsadf


# ---------------------------------------------------------------------------
# Wild-bootstrap critical values
# ---------------------------------------------------------------------------
def wild_bootstrap_cvs(y, n_boot=NBOOT, r0=R0_FRAC, sig=SIG_LEVEL, n_jobs=N_JOBS):
    """Wild-bootstrap critical values under H_0: unit root."""
    T = len(y)
    dy = np.diff(y)

    def one_boot(seed):
        rng = np.random.default_rng(seed)
        # Rademacher multipliers
        w = rng.choice([-1.0, 1.0], size=len(dy))
        dy_b = dy * w
        y_b = np.concatenate([[y[0]], y[0] + np.cumsum(dy_b)])
        return gsadf_series(y_b, r0=r0, n_jobs=1)

    print(f"[BOOT] Running {n_boot} wild-bootstrap replications …")
    boot_paths = Parallel(n_jobs=n_jobs)(
        delayed(one_boot)(b) for b in tqdm(range(n_boot), desc="Bootstrap")
    )
    boot_arr = np.vstack(boot_paths)            # (n_boot, T)
    cv_path = np.nanpercentile(boot_arr, sig * 100, axis=0)
    return cv_path


# ---------------------------------------------------------------------------
# Episode classification
# ---------------------------------------------------------------------------
def classify_episodes(bsadf, cv, dates, min_duration):
    """Continuous spans where BSADF > CV for at least min_duration days."""
    flag = (bsadf > cv).astype(int)
    flag = pd.Series(flag, index=dates).fillna(0)

    episodes = []
    in_ep, start = False, None
    for d, f in flag.items():
        if f == 1 and not in_ep:
            in_ep, start = True, d
        elif f == 0 and in_ep:
            end = prev
            duration = (end - start).days
            if duration >= min_duration:
                peak_t = bsadf[(dates >= start) & (dates <= end)].max()
                episodes.append({"start": start, "end": end,
                                 "duration_days": duration, "peak_BSADF": peak_t})
            in_ep = False
        prev = d
    return pd.DataFrame(episodes)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    abi = pd.read_parquet(DATA_DIR / "abi_series.parquet")
    y = abi["IC_AI"].dropna().values
    dates = abi["IC_AI"].dropna().index

    bsadf = gsadf_series(y, r0=R0_FRAC)
    cv = wild_bootstrap_cvs(y, n_boot=NBOOT, r0=R0_FRAC, sig=SIG_LEVEL)

    # Save BSADF + CV
    out = pd.DataFrame({"BSADF": bsadf, "CV_95": cv}, index=dates)
    out.to_parquet(DATA_DIR / "bsadf_series.parquet")
    print(f"[OK] BSADF series → {DATA_DIR / 'bsadf_series.parquet'}")

    # Classify episodes
    min_dur = max(int(np.log(len(y))), 5)
    episodes = classify_episodes(bsadf, cv, dates, min_duration=min_dur)
    episodes.to_csv(DATA_DIR / "bubble_episodes.csv", index=False)
    print(f"[OK] {len(episodes)} bubble episode(s) → {DATA_DIR / 'bubble_episodes.csv'}")
    if len(episodes):
        print(episodes.to_string(index=False))


if __name__ == "__main__":
    main()
