# Data Sources

All data are publicly available or licensed via standard academic providers.

## Daily market series (Yahoo Finance, FRED)

| Variable           | Source           | Code                |
|--------------------|------------------|---------------------|
| AI basket          | Yahoo Finance    | NVDA, MSFT, GOOG, META, AMZN, AAPL, AVGO, TSM |
| Gold ETF           | Yahoo            | GLD                 |
| US Dollar Index    | Yahoo            | DXY                 |
| Tech sector ETF    | Yahoo            | XLK                 |
| VIX                | Yahoo            | ^VIX                |
| TIP, SPY           | Yahoo            | TIP, SPY            |
| Breakeven inflation| FRED             | T10YIE              |
| GPR (geopolitical) | FRED             | GPR                 |

## Fama-French 5 factors

Download `F-F_Research_Data_5_Factors_2x3_daily.zip` from
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
and save the unzipped CSV as `ff5_daily.csv` in this directory.

## NVIDIA quarterly EPS surprises (for IV)

Source: EODHD Fundamentals API (or hand-collected from NVDA 10-Q press releases).
Save as `nvda_earnings.csv` with columns:
`report_date, actual_eps, consensus_eps`

## Currency pairs (script 09)

Yahoo tickers `EURUSD=X, GBPUSD=X, JPYUSD=X, CNYUSD=X, CHFUSD=X, AUDUSD=X` —
pulled at runtime by `09_currency_extensions.py`.

## Sample period

4 January 2015 – 19 April 2026 (2,816 trading days).
Historical comparison sub-sample: 2000–2014.
