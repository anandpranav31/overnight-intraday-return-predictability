
# The Tug-of-War Anomaly Revisited

### Return Predictability, Trading Frictions, and Portfolio Implementation in U.S. Equities, 2005–2025

**Author:** Pranav Anand  
**December 2026**

## Research Overview

This project presents an adapted empirical replication and extension of Lou, Polk, and Skouras (2019), examining the persistence of overnight and intraday return predictability in the U.S. equity market.

The study investigates whether these established return relationships remain observable in contemporary markets and whether statistical predictability translates into economic profitability after transaction costs.

## Research Questions

- Do the four Tug-of-War return relationships remain present in U.S. equities?
- How does return predictability differ between equal-weighted and value-weighted portfolios?
- How sensitive is strategy profitability to transaction costs?
- Can lower-turnover monthly implementations preserve economically meaningful return predictability?

## Data

- Historical S&P 500 constituent membership
- CRSP daily stock prices and returns
- Historical bid-ask quotes
- Fama–French risk factors and momentum
- SPY benchmark returns

| Sample characteristic | Value |
|---|---:|
| Research period | 2005–2025 |
| Historical securities | 983 |
| Daily stock observations | 3,802,804 |
| Backtest trading days | 5,283 |
| Average monthly eligible universe | 501 |
| Valid return decomposition coverage | 99.78% |

Historical constituent membership is reconstructed to mitigate survivorship bias.

## Key Findings

1. All four Tug-of-War return relationships are individually statistically significant over the full sample.
2. Three of the four relationships remain individually significant under value weighting during 2022–2025.
3. Historical quote-based transaction-cost estimates substantially erode the profitability of daily trading strategies.
4. Lower-turnover monthly portfolios substantially reduce estimated transaction costs and exhibit promising recent-market performance.
5. Monthly net alpha does not survive multiple-testing corrections.

The findings highlight the distinction between statistical return predictability and economic exploitability.

## Methodology

- Overnight and intraday return decomposition
- Monthly cross-sectional decile formation
- Equal-weighted and value-weighted portfolio construction
- Newey–West statistical inference
- Subperiod and persistence analysis
- Historical quote-based transaction-cost estimation
- Break-even transaction-cost analysis
- Fama–French and momentum factor regressions
- Lower-turnover portfolio implementation
- Multiple hypothesis testing corrections

## Repository Structure

- `01_download_data.py` — WRDS data extraction and validation
- `02_tug_of_war_research.py` — Empirical replication, portfolio construction, and transaction-cost analysis
- `03_monthly_strategy_validation.py` — Monthly portfolio performance and statistical validation
- `paper/` — Research paper
- `figures/` — Selected research visualizations
- `requirements.txt` — Python dependencies

## Reproducing the Analysis

A valid WRDS subscription with access to the required databases is necessary.

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Run the scripts sequentially:

```bash
python 01_download_data.py
python 02_tug_of_war_research.py
python 03_monthly_strategy_validation.py
```

Raw proprietary CRSP and WRDS datasets are not distributed through this repository.

## Research Paper

[Read the complete replication study (PDF)](paper/Tug_of_War_US_Replication.pdf)

## Research Status and Limitations

This study is an adapted replication and exploratory empirical extension, rather than a claim of a newly discovered asset-pricing anomaly.

Transaction costs are estimated using historical quote-based proxies rather than observed brokerage executions. Portfolio performance remains subject to the accounting and methodological limitations documented in the accompanying paper.

Recent-market results are retrospective and do not constitute an untouched out-of-sample test.

## Acknowledgements

This independent extension builds upon a collaborative academic project undertaken during the MS Finance program at the University of Illinois Urbana-Champaign.

AI-assisted tools were used in code development, literature identification, and research documentation.

## Original Reference

Lou, D., Polk, C., & Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. *Journal of Financial Economics, 134*(1), 192–213.

https://doi.org/10.1016/j.jfineco.2019.03.011

## Author

**Pranav Anand**

MS Finance | University of Illinois Urbana-Champaign

Research interests: Empirical asset pricing, institutional investing, long-horizon investment strategies, and asset-liability management.
