# AI Market Activity and Gold Returns: A Dual-Channel Transmission Framework via the Dollar

**Author:** Haoyang Zhang (haoyz30@uci.edu)
**Affiliation:** Merage School of Business, University of California, Irvine
**Status:** Working paper — last updated April 2026

---

## Research Question

Does AI market activity causally transmit to gold returns? If so, **through what channel**, and **under what conditions** does the transmission strengthen or break down?

This paper documents an AI-era reversal of the historical tech-equity / gold relationship and identifies the US dollar as the primary mediating channel. It introduces a measurable **AI Bubble Index (ABI)**, applies causal mediation analysis with sensitivity bounds, and validates identification using NVIDIA post-ChatGPT earnings as an instrumental variable.

---

## Headline Results (2,816 trading days, Jan 2015 – Apr 2026)

| Finding | Estimate | Method |
|---------|----------|--------|
| ABI predicts gold returns | β = 0.204 (p < 0.01) | OLS with HC1 SE |
| Share mediated by USD weakness | 79.5% | Imai et al. (2010) causal mediation |
| Sensitivity bound for mediation | ρ\* = 0.54 | Imai sensitivity analysis |
| Override mechanism (USD-strength interaction) | β = −0.41 (p < 0.01) | Interaction OLS |
| IV identification with NVIDIA EPS surprise | First-stage F = 16.55 | Post-ChatGPT instrument |
| AI-era vs. dotcom-era directional reversal | −0.106 → +0.204 | Sub-sample comparison |
| Bubble-state amplification | ~2× larger transmission | Markov regime-switching + GSADF state classification |

The relationship survives **12 robustness tests** including six currency-pair extensions, alternative bubble identification, structural-break controls around the November 2022 ChatGPT release, lead-lag tests, and double machine learning.

---

## Methodology

### 1. Constructing the AI Bubble Index (ABI)

Following Phillips, Shi, and Yu (2015) and adapting their **right-tailed recursive ADF (SADF / GSADF)** unit-root tests to the AI-stock context:

1. **Orthogonalize AI sub-index returns** against Fama-French 5 factors plus XLK (technology sector ETF) to strip out aggregate-tech and standard risk-factor variation.
2. **Cumulate the residuals** into a price-level series IC<sub>t</sub> = Σ η<sub>s</sub>.
3. **Apply GSADF** with wild-bootstrap critical values (1,000 simulations, BIC lag selection).
4. **Classify bubble episodes** as continuous spans where BSADF<sub>t</sub> > CV<sub>95%, t</sub> for at least δ·log(T) trading days.

### 2. Causal Mediation Analysis (Imai, Keele, Yamamoto 2010)

Decompose the total effect of ABI on gold returns into:
- **ACME** (Average Causal Mediation Effect): the share transmitted through ΔUSD
- **ADE** (Average Direct Effect): the residual direct channel

Sensitivity analysis bounds ρ\* quantifies how strong an unobserved confounder would need to be to overturn the mediation result.

### 3. Instrumental Variable Identification

**NVIDIA post-ChatGPT earnings surprises** as IV for ABI:
- Quarterly EPS surprises (actual − consensus, scaled) interacted with a post-Nov 2022 indicator.
- First-stage F = 16.55 satisfies the weak-instrument threshold (Stock & Yogo 2005).
- Exclusion restriction supported by event-study evidence that NVIDIA earnings move AI sentiment but not contemporaneous USD/gold fundamentals.

### 4. Regime-Dependent Amplification

A **Markov regime-switching model** allows the ABI → gold coefficient to differ between identified bubble vs. non-bubble states. Smoothed regime probabilities are mapped to GSADF-detected bubble episodes for triangulation.

### 5. Override Mechanism

Interaction term `ABI × ΔUSD_strength_dummy` captures the suppression of the primary channel during dollar-strength episodes (e.g., monetary tightening surprises), confirmed across six currency pairs (EUR, GBP, JPY, CNY, CHF, AUD).

---

## Repository Structure

```
ai-bubble-gold-transmission/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── .gitignore
├── code/
│   ├── 01_data_construction.py      # Build daily panel from Yahoo / FRED / Kenneth French
│   ├── 02_abi_construction.py       # FF5+XLK orthogonalization → cumulative residuals
│   ├── 03_gsadf_bubble_detection.py # SADF/GSADF with wild-bootstrap CVs
│   ├── 04_main_regressions.py       # Baseline OLS + control sets
│   ├── 05_mediation_imai.py         # Causal mediation + sensitivity bounds
│   ├── 06_iv_nvidia.py              # NVIDIA EPS surprise as IV
│   ├── 07_regime_switching.py       # Markov regime-switching estimation
│   ├── 08_override_interaction.py   # Dollar-strength override term
│   ├── 09_currency_extensions.py    # Six currency-pair robustness
│   └── 10_robustness_battery.py     # 12 robustness tests
├── data/
│   └── README.md                    # Data sources and access notes
├── results/
│   ├── tables/                      # Regression outputs
│   └── figures/                     # GSADF plots, regime probabilities, etc.
└── paper/
    └── working_paper.pdf            # Manuscript (available on request)
```

---

## Data Sources

All data are publicly available or licensed through standard academic providers:

| Variable | Source | Frequency |
|----------|--------|-----------|
| AI sub-index, NVDA, gold (GLD), DXY | Yahoo Finance / Bloomberg | Daily |
| Fama-French 5 factors + RF | Kenneth French Data Library | Daily |
| XLK (technology sector ETF) | Yahoo Finance | Daily |
| TIP (inflation breakeven), VIX | FRED | Daily |
| Geopolitical Risk Index (GPR) | Caldara & Iacoviello (FRB) | Daily |
| NVIDIA EPS surprises | EODHD Fundamentals | Quarterly |
| Currency pairs (EUR/GBP/JPY/CNY/CHF/AUD) | FRED | Daily |
| CFTC Commitment of Traders | CFTC | Weekly (robustness) |

Sample: **2,816 trading days, 4 January 2015 – 19 April 2026.** Historical comparison sub-sample: **2000–2014** (3,520 trading days).

---

## Reproducibility

```bash
# Clone
git clone https://github.com/<username>/ai-bubble-gold-transmission.git
cd ai-bubble-gold-transmission

# Environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run end-to-end
python code/01_data_construction.py
python code/02_abi_construction.py
python code/03_gsadf_bubble_detection.py
python code/04_main_regressions.py
# ... etc.
```

Estimated runtime end-to-end: ~45 minutes on a standard laptop. The GSADF wild-bootstrap step (≈30 minutes for 1,000 simulations) dominates.

---

## Key References

- Phillips, P. C. B., Shi, S., & Yu, J. (2015). Testing for multiple bubbles: Historical episodes of exuberance and collapse in the S&P 500. *International Economic Review*, 56(4), 1043–1078.
- Imai, K., Keele, L., & Yamamoto, T. (2010). Identification, inference, and sensitivity analysis for causal mediation effects. *Statistical Science*, 25(1), 51–71.
- Chernozhukov, V., et al. (2018). Double/debiased machine learning for treatment and structural parameters. *Econometrics Journal*, 21(1), C1–C68.
- Erb, C. B., & Harvey, C. R. (2013). The golden dilemma. *Financial Analysts Journal*, 69(4), 10–42.
- Greenwood, R., Shleifer, A., & You, Y. (2019). Bubbles for Fama. *Journal of Financial Economics*, 131(1), 20–43.

---

## Contact

For data, full code, or paper draft, please email **haoyz30@uci.edu**.

---

## License

Code released under the MIT License. Data are obtained from third-party providers under their respective terms.
