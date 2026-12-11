
"""
TUG OF WAR — US EQUITY RESEARCH
02_tug_of_war_research.py

Adapted replication and extension of:
Lou, Polk and Skouras (2019), Journal of Financial Economics.

Research period: January 2005 – December 2025

Research objectives:
1. Replicate the overnight/intraday tug-of-war effect.
2. Compare equal-weighted and value-weighted portfolios.
3. Examine post-publication persistence.
4. Evaluate gross and cost-adjusted trading performance.
5. Test retail-investable long-only strategies.
6. Estimate risk-adjusted returns.
7. Examine lower-turnover alternatives.

Run:
    python -u 02_tug_of_war_research.py
"""

from pathlib import Path
import gc
import json
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA = BASE_DIR / "data"
OUT = BASE_DIR / "results_research"

OUT.mkdir(parents=True, exist_ok=True)

START = pd.Timestamp("2005-01-01")
END = pd.Timestamp("2025-12-31")

DATA_START = pd.Timestamp("2004-11-01")

N_DECILES = 10
TRADING_DAYS = 252
MONTHLY_HAC_LAGS = 12
DAILY_HAC_LAGS = 5

MIN_SIGNAL_COVERAGE = 1.0
MIN_HOLDING_COVERAGE = 0.90

# One-way transaction cost assumptions, in basis points.
COST_GRID = [
    0, 0.25, 0.5, 0.75, 1,
    1.25, 1.5, 2, 2.5, 3,
    4, 5, 10, 20
]

# Annualized short-borrow fee assumptions.
BORROW_GRID = [
    0, 0.0025, 0.01, 0.03
]

# Opening quotes are unavailable in daily CRSP.
# Use lagged closing half-spreads as a proxy,
# with these sensitivity multipliers.
OPEN_MULTIPLIERS = [1.0, 1.5, 2.0, 3.0]

SLIPPAGE_GRID = [0, 0.5, 1, 2]

# Maximum acceptable full quoted spread.
MAX_FULL_SPREAD = 0.20

# Used only when no individual or date-level
# historical closing quote is available.
FALLBACK_HALF_SPREAD = 5 / 10000

WEIGHTINGS = ["EW", "VW"]

PERIODS = {
    "Full Sample": (
        "2005-01-01", "2025-12-31"
    ),
    "Original Sample Overlap": (
        "2005-01-01", "2013-12-31"
    ),
    "Pre-Publication OOS": (
        "2014-01-01", "2019-09-30"
    ),
    "Post-Publication": (
        "2019-10-01", "2025-12-31"
    ),
    "Pandemic": (
        "2020-01-01", "2021-12-31"
    ),
    "Recent Market": (
        "2022-01-01", "2025-12-31"
    ),
    "Pre-Zero-Commission Era": (
        "2005-01-01", "2019-09-30"
    ),
    "Modern Commission-Free Scenario": (
        "2019-10-01", "2025-12-31"
    )
}

plt.style.use("seaborn-v0_8-whitegrid")

COLORS = {
    "EW": "#174A7E",
    "VW": "#D98236",
    "SPY": "#555555"
}

# ============================================================
# 2. HELPERS
# ============================================================

def log(message):

    print("\n" + "=" * 70, flush=True)
    print(message, flush=True)
    print("=" * 70, flush=True)


def save(frame, filename, index=True):

    path = OUT / filename
    frame.to_csv(path, index=index)


def flag(series):

    return series.fillna(False).astype(bool)


def compound(r):

    return (1 + r).prod(min_count=1) - 1


def select_period(frame, start, end):

    if isinstance(frame.index, pd.PeriodIndex):

        start = pd.Timestamp(start).to_period("M")
        end = pd.Timestamp(end).to_period("M")

    else:

        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

    return frame.loc[
        (frame.index >= start) &
        (frame.index <= end)
    ]


def hac_stats(r, lags=12):

    r = pd.Series(r).astype(float)

    r = r.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    n = len(r)

    result = {
        "N": n,
        "Mean (%)": r.mean() * 100,
        "NW t-stat": np.nan,
        "NW p-value": np.nan,
        "CI lower (%)": np.nan,
        "CI upper (%)": np.nan
    }

    if n < 3 or r.std() == 0:
        return result

    model = sm.OLS(
        r.to_numpy(),
        np.ones((n, 1))
    ).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": min(lags, n - 1)
        },
        use_t=True
    )

    ci = model.conf_int()[0]

    result.update({
        "NW t-stat": model.tvalues[0],
        "NW p-value": model.pvalues[0],
        "CI lower (%)": ci[0] * 100,
        "CI upper (%)": ci[1] * 100
    })

    return result


def performance(r, frequency=252):

    r = pd.Series(r).dropna().astype(float)

    n = len(r)

    if n < 2:
        return {
            "N": n,
            "CAGR (%)": np.nan,
            "Volatility (%)": np.nan,
            "Sharpe": np.nan,
            "Maximum Drawdown (%)": np.nan,
            "Final Wealth": np.nan
        }

    if not np.isfinite(r).all():

        raise ValueError(
            "Nonfinite strategy returns."
        )

    if (r <= -1).any():

        return {
            "N": n,
            "CAGR (%)": np.nan,
            "Volatility (%)": np.nan,
            "Sharpe": np.nan,
            "Maximum Drawdown (%)": -100,
            "Final Wealth": np.nan
        }

    wealth = (1 + r).cumprod()

    peak = wealth.cummax().clip(lower=1)

    volatility = (
        r.std(ddof=1) * np.sqrt(frequency)
    )

    cagr = (
        np.exp(
            np.log1p(r).mean() * frequency
        ) - 1
    )

    return {
        "N": n,
        "CAGR (%)": cagr * 100,
        "Annualized Mean (%)":
            r.mean() * frequency * 100,
        "Volatility (%)":
            volatility * 100,
        "Sharpe":
            r.mean() * frequency / volatility
            if volatility > 0 else np.nan,
        "Maximum Drawdown (%)":
            (wealth / peak - 1).min() * 100,
        "Final Wealth":
            wealth.iloc[-1] * 100
    }


def weighted_group(frame, keys, columns, weight):

    temp = frame[keys].copy()

    for col in columns:

        temp[col] = (
            frame[col].astype(float) *
            frame[weight].astype(float)
        )

    return temp.groupby(
        keys,
        observed=True,
        sort=True
    )[columns].sum()


# ============================================================
# 3. VALIDATE INPUT FILES
# ============================================================

log("PHASE 1 — Loading and validating research data")

required_files = [
    "sp500_membership_raw.csv",
    "crsp_daily_prices.csv.gz",
    "spy_benchmark.csv",
    "F-F_Research_Data_Factors_daily.csv",
    "F-F_Research_Data_5_Factors_2x3_daily.csv",
    "F-F_Momentum_Factor_daily.csv"
]

for filename in required_files:

    path = DATA / filename

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required input: {path}"
        )

    print(
        f"{filename:55s} "
        f"{path.stat().st_size / 1024**2:8.2f} MB"
    )

# ============================================================
# 4. HISTORICAL MEMBERSHIP
# ============================================================

membership = pd.read_csv(
    DATA / "sp500_membership_raw.csv",
    low_memory=False
)

membership.columns = (
    membership.columns.str.lower().str.strip()
)

membership["indno"] = pd.to_numeric(
    membership["indno"],
    errors="coerce"
)

membership = membership.loc[
    membership["indno"].eq(1000500)
].copy()

membership["permno"] = pd.to_numeric(
    membership["permno"],
    errors="raise"
).astype(int)

membership["mbrstartdt"] = pd.to_datetime(
    membership["mbrstartdt"],
    errors="raise"
)

membership["mbrenddt"] = pd.to_datetime(
    membership["mbrenddt"],
    errors="raise"
)

membership = membership.drop_duplicates(
    [
        "permno",
        "mbrstartdt",
        "mbrenddt"
    ]
)

PERMNOS = membership["permno"].unique()

print(
    "Historical securities:",
    len(PERMNOS)
)

# ============================================================
# 5. LOAD CRSP DAILY DATA
# ============================================================

log("Loading CRSP daily observations")

required_cols = [
    "permno", "dlycaldt",
    "dlyopen", "dlyclose",
    "dlyprc", "dlyret",
    "dlyretx", "dlycap",
    "dlyprevdt", "dlyprcflg",
    "dlyprevprcflg", "dlydelflg",
    "dlyretdurflg",
    "dlybid", "dlyask", "dlyvol"
]

optional_cols = [
    "ticker",
    "dlycumfacpr",
    "dlyorddivamt",
    "dlynonorddivamt"
]

price_path = DATA / "crsp_daily_prices.csv.gz"

available_cols = pd.read_csv(
    price_path,
    nrows=0
).columns.tolist()

missing = set(required_cols) - set(available_cols)

if missing:

    raise ValueError(
        f"Missing CRSP fields: {missing}"
    )

usecols = required_cols + [
    c for c in optional_cols
    if c in available_cols
]

prices = pd.read_csv(
    price_path,
    usecols=usecols,
    low_memory=False,
    float_precision="round_trip"
)

prices["permno"] = (
    prices["permno"].astype(int)
)

prices["dlycaldt"] = pd.to_datetime(
    prices["dlycaldt"]
)

prices["dlyprevdt"] = pd.to_datetime(
    prices["dlyprevdt"],
    errors="coerce"
)

prices = prices.loc[
    prices["permno"].isin(PERMNOS) &
    prices["dlycaldt"].between(
        DATA_START, END
    )
].copy()

prices = prices.rename(columns={
    "dlycaldt": "date",
    "dlyopen": "open",
    "dlyclose": "close",
    "dlyret": "ret_cc",
    "dlyretx": "ret_cc_exdiv",
    "dlycap": "market_cap",
    "dlyvol": "volume",
    "dlybid": "bid",
    "dlyask": "ask"
})

numeric_cols = [
    "open", "close", "dlyprc",
    "ret_cc", "ret_cc_exdiv",
    "market_cap", "volume",
    "bid", "ask"
]

for col in optional_cols:

    if col in prices.columns and col != "ticker":
        numeric_cols.append(col)

for col in numeric_cols:

    prices[col] = pd.to_numeric(
        prices[col],
        errors="coerce"
    )

for col in [
    "ticker",
    "dlyprcflg",
    "dlyprevprcflg",
    "dlydelflg",
    "dlyretdurflg"
]:

    if col in prices.columns:

        prices[col] = (
            prices[col].astype("string")
            .str.strip()
            .astype("category")
        )

prices = prices.sort_values(
    ["permno", "date"]
).reset_index(drop=True)

assert not prices.duplicated(
    ["permno", "date"]
).any()

print("Price observations:", f"{len(prices):,}")
print("Securities:", prices["permno"].nunique())
print("First price date:", prices["date"].min())
print("Last price date:", prices["date"].max())

# ============================================================
# 6. BENCHMARK AND TRADING CALENDAR
# ============================================================

spy = pd.read_csv(
    DATA / "spy_benchmark.csv"
)

spy["Date"] = pd.to_datetime(
    spy["Date"]
)

spy = spy.set_index(
    "Date"
).sort_index()

if not spy.index.is_unique:

    raise ValueError(
        "Duplicate benchmark dates."
    )

if "dlyret" in spy.columns:

    spy_returns = pd.to_numeric(
        spy["dlyret"],
        errors="raise"
    ).rename("SPY")

else:

    spy_returns = (
        spy["Adj Close"]
        .pct_change(fill_method=None)
        .rename("SPY")
    )

calendar = pd.DatetimeIndex(
    spy.index
)

calendar = calendar[
    (calendar >= DATA_START) &
    (calendar <= END)
]

previous_date = pd.Series(
    calendar[:-1],
    index=calendar[1:]
)

next_date = pd.Series(
    calendar[1:],
    index=calendar[:-1]
)

cal = pd.DataFrame({
    "date": calendar
})

cal["month"] = (
    cal["date"].dt.to_period("M")
)

expected_days = (
    cal.groupby("month")["date"]
    .size()
)

month_ends = (
    cal.groupby("month")["date"]
    .max()
)

backtest_cal = cal.loc[
    cal["date"].between(START, END)
].copy()

backtest_cal = backtest_cal.rename(
    columns={"month": "holding_month"}
)

backtest_cal["first_day"] = (
    backtest_cal.groupby("holding_month")
    .cumcount().eq(0)
)

backtest_dates = pd.DatetimeIndex(
    backtest_cal["date"]
)

print("Backtest trading days:", len(backtest_dates))

# ============================================================
# 7. DECOMPOSE OVERNIGHT AND INTRADAY RETURNS
# ============================================================

log("PHASE 2 — Return decomposition")

prices["previous_market_date"] = (
    prices["date"].map(previous_date)
)

prices["month"] = (
    prices["date"].dt.to_period("M")
)

prices["close_available"] = flag(
    prices["close"].gt(0) &
    prices["dlyprcflg"].eq("TR") &
    prices["dlydelflg"].eq("N")
)

valid = flag(
    prices["date"].isin(calendar) &

    prices["dlyprevdt"].eq(
        prices["previous_market_date"]
    ) &

    prices["open"].gt(0) &
    prices["close"].gt(0) &

    prices["ret_cc"].gt(-1) &
    np.isfinite(prices["ret_cc"]) &

    prices["dlyprcflg"].eq("TR") &
    prices["dlyprevprcflg"].eq("TR") &
    prices["dlydelflg"].eq("N") &

    prices["dlyretdurflg"].isin(
        ["D1", "D2", "D3", "D4", "DU"]
    ) &

    np.isclose(
        prices["close"],
        prices["dlyprc"],
        rtol=1e-6,
        atol=1e-6
    )
)

prices["valid_session"] = valid

prices["ret_id"] = np.nan
prices["ret_on"] = np.nan
prices["ret_on_exdiv"] = np.nan

prices.loc[valid, "ret_id"] = (
    prices.loc[valid, "close"] /
    prices.loc[valid, "open"] - 1
)

prices.loc[valid, "ret_on"] = (
    (1 + prices.loc[valid, "ret_cc"]) /
    (1 + prices.loc[valid, "ret_id"]) - 1
)

valid_exdiv = (
    valid &
    prices["ret_cc_exdiv"].gt(-1) &
    np.isfinite(prices["ret_cc_exdiv"])
)

prices.loc[valid_exdiv, "ret_on_exdiv"] = (
    (1 + prices.loc[
        valid_exdiv, "ret_cc_exdiv"
    ]) /
    (1 + prices.loc[
        valid_exdiv, "ret_id"
    ]) - 1
)

reconstruction = (
    (1 + prices.loc[valid, "ret_on"]) *
    (1 + prices.loc[valid, "ret_id"]) - 1
)

errors = (
    reconstruction -
    prices.loc[valid, "ret_cc"]
).abs()

assert len(errors) > 0
assert errors.max() < 1e-9

print("Valid observations:", f"{valid.sum():,}")
print("Valid session coverage:", f"{valid.mean():.2%}")
print("Maximum reconciliation error:", errors.max())

# Independent overnight validation on ordinary days.

audit_cols = [
    "dlycumfacpr",
    "dlyorddivamt",
    "dlynonorddivamt"
]

if all(c in prices.columns for c in audit_cols):

    grouped = prices.groupby("permno")

    prev_close = grouped["close"].shift(1)
    prev_obs = grouped["date"].shift(1)
    prev_factor = grouped["dlycumfacpr"].shift(1)

    ordinary = flag(
        valid &
        prev_close.gt(0) &
        prev_obs.eq(
            prices["previous_market_date"]
        ) &
        prices["dlycumfacpr"].eq(prev_factor) &
        prices["dlyorddivamt"].eq(0) &
        prices["dlynonorddivamt"].eq(0) &
        np.isclose(
            prices["ret_cc"],
            prices["ret_cc_exdiv"],
            atol=1e-8,
            rtol=0
        )
    )

    direct_on = (
        prices.loc[ordinary, "open"] /
        prev_close.loc[ordinary] - 1
    )

    independent_error = (
        direct_on -
        prices.loc[ordinary, "ret_on"]
    ).abs() * 10000

    print(
        "\nIndependent overnight validation (bps):"
    )

    print(independent_error.describe())

    save(
        independent_error.describe(),
        "overnight_validation.csv"
    )

return_summary = prices.loc[
    valid,
    [
        "ret_on",
        "ret_id",
        "ret_cc",
        "ret_on_exdiv"
    ]
].describe().T

save(
    return_summary,
    "daily_return_descriptive_statistics.csv"
)

# ============================================================
# 8. HISTORICAL TRANSACTION COST ESTIMATES
# ============================================================

log("PHASE 3 — Historical bid/ask spreads")

midpoint = (
    prices["bid"] + prices["ask"]
) / 2

full_spread = (
    prices["ask"] - prices["bid"]
) / midpoint

good_quote = flag(
    prices["bid"].gt(0) &
    prices["ask"].ge(prices["bid"]) &
    np.isfinite(full_spread) &
    full_spread.between(0, MAX_FULL_SPREAD)
)

prices["quote_observed"] = good_quote

prices["half_spread"] = (
    full_spread.where(good_quote) / 2
)

# Closing quote imputation:
# same-date cross-sectional median, then
# last available median, then explicit fallback.

daily_median = (
    prices.groupby("date")["half_spread"]
    .median()
    .reindex(calendar)
    .ffill()
)

prices["half_spread"] = (
    prices["half_spread"]
    .fillna(prices["date"].map(daily_median))
    .fillna(FALLBACK_HALF_SPREAD)
)

prices["year"] = prices["date"].dt.year

annual_spreads = (
    prices.groupby("year")
    .agg(
        quote_coverage=(
            "quote_observed", "mean"
        ),
        median_half_spread=(
            "half_spread", "median"
        )
    )
)

annual_spreads["median_full_spread_bps"] = (
    2 * annual_spreads["median_half_spread"] * 10000
)

save(
    annual_spreads,
    "annual_bid_ask_spreads.csv"
)

print(
    "Usable observed quote coverage:",
    f"{good_quote.mean():.2%}"
)

# Shift closing information to the next market day.
# Prevent use of same-day closing quotes when
# estimating opening costs.

previous_info = prices[
    [
        "permno", "date",
        "close_available",
        "half_spread",
        "quote_observed"
    ]
].copy()

previous_info["date"] = (
    previous_info["date"].map(next_date)
)

previous_info = previous_info.dropna(
    subset=["date"]
).rename(columns={
    "close_available": "previous_close_available",
    "half_spread": "previous_half_spread",
    "quote_observed": "previous_quote_observed"
})

# ============================================================
# 9. MONTHLY FORMATION SIGNALS
# ============================================================

log("PHASE 4 — Monthly signal construction")

valid_daily = prices.loc[
    prices["valid_session"],
    [
        "permno", "date", "month",
        "ret_on", "ret_id", "ret_cc"
    ]
].copy()

for col in ["ret_on", "ret_id", "ret_cc"]:

    valid_daily[col] += 1

monthly = (
    valid_daily.groupby(
        ["permno", "month"]
    )
    .agg(
        monthly_on=("ret_on", "prod"),
        monthly_id=("ret_id", "prod"),
        monthly_cc=("ret_cc", "prod"),
        valid_days=("date", "size")
    )
    .reset_index()
)

del valid_daily
gc.collect()

for col in [
    "monthly_on",
    "monthly_id",
    "monthly_cc"
]:

    monthly[col] -= 1

monthly["coverage"] = (
    monthly["valid_days"] /
    monthly["month"].map(expected_days)
)

monthly["formation_date"] = (
    monthly["month"].map(month_ends)
)

monthly["holding_month"] = (
    monthly["month"] + 1
)

cap_at_formation = prices[
    ["permno", "date", "market_cap"]
].rename(columns={
    "date": "formation_date",
    "market_cap": "formation_cap"
})

monthly = monthly.merge(
    cap_at_formation,
    on=["permno", "formation_date"],
    how="left",
    validate="one_to_one"
)

# ============================================================
# 10. POINT-IN-TIME S&P 500 MEMBERSHIP
# ============================================================

log("Constructing historical investment universe")

universe_records = []

for holding_month in (
    backtest_cal["holding_month"].unique()
):

    signal_month = holding_month - 1

    formation_date = month_ends.loc[
        signal_month
    ]

    # Retain the original coursework's exclusive
    # membership end-date convention for comparability.

    eligible = membership.loc[
        membership["mbrstartdt"].le(
            formation_date
        ) &
        (
            membership["mbrenddt"].gt(
                formation_date
            ) |
            membership["mbrenddt"].isna()
        ),
        "permno"
    ].unique()

    universe_records.append(
        pd.DataFrame({
            "permno": eligible,
            "holding_month": holding_month,
            "formation_date": formation_date
        })
    )

universe = pd.concat(
    universe_records,
    ignore_index=True
)

portfolios = universe.merge(
    monthly[
        [
            "permno",
            "holding_month",
            "monthly_on",
            "monthly_id",
            "monthly_cc",
            "coverage",
            "formation_cap"
        ]
    ],
    on=["permno", "holding_month"],
    how="left",
    validate="one_to_one"
)

portfolios["eligible_signal"] = flag(
    portfolios["coverage"].ge(
        MIN_SIGNAL_COVERAGE
    ) &
    portfolios["formation_cap"].gt(0) &
    np.isfinite(portfolios["formation_cap"]) &
    np.isfinite(portfolios["monthly_on"]) &
    np.isfinite(portfolios["monthly_id"])
)

signal_coverage = (
    portfolios.groupby("holding_month")
    .agg(
        total_stocks=("permno", "size"),
        eligible_stocks=(
            "eligible_signal", "sum"
        )
    )
)

signal_coverage["coverage"] = (
    signal_coverage["eligible_stocks"] /
    signal_coverage["total_stocks"]
)

save(
    signal_coverage,
    "monthly_universe_coverage.csv"
)

portfolios = portfolios.loc[
    portfolios["eligible_signal"]
].sort_values(
    ["holding_month", "permno"]
).copy()

monthly_counts = (
    portfolios.groupby("holding_month")
    .size()
)

assert len(monthly_counts) == len(
    backtest_cal["holding_month"].unique()
)

assert monthly_counts.min() >= N_DECILES

print("Eligible stock-month observations:", len(portfolios))
print("Average monthly universe:", monthly_counts.mean())
print("Minimum monthly universe:", monthly_counts.min())

# ============================================================
# 11. DECILES AND PORTFOLIO WEIGHTS
# ============================================================

log("Forming EW and VW portfolios")

def assign_deciles(s):

    return (
        pd.qcut(
            s.rank(method="first"),
            q=N_DECILES,
            labels=False
        ) + 1
    )

portfolios["decile_on"] = (
    portfolios.groupby("holding_month")["monthly_on"]
    .transform(assign_deciles)
    .astype(int)
)

portfolios["decile_id"] = (
    portfolios.groupby("holding_month")["monthly_id"]
    .transform(assign_deciles)
    .astype(int)
)

# Same constituent universe for both weighting methods.
# VW is based exclusively on previous month-end cap.
# Daily strategy target weights are fixed for the month.

for sort in ["on", "id"]:

    keys = [
        "holding_month",
        f"decile_{sort}"
    ]

    grouped = portfolios.groupby(keys)

    portfolios[f"EW_{sort}"] = (
        1 /
        grouped["permno"].transform("size")
    )

    portfolios[f"VW_{sort}"] = (
        portfolios["formation_cap"] /
        grouped["formation_cap"].transform("sum")
    )

    for weighting in WEIGHTINGS:

        sums = (
            portfolios.groupby(keys)[
                f"{weighting}_{sort}"
            ].sum()
        )

        np.testing.assert_allclose(
            sums.to_numpy(),
            1.0,
            atol=1e-10
        )

portfolios["EW_market"] = (
    1 /
    portfolios.groupby(
        "holding_month"
    )["permno"].transform("size")
)

portfolios["VW_market"] = (
    portfolios["formation_cap"] /
    portfolios.groupby(
        "holding_month"
    )["formation_cap"].transform("sum")
)

save(
    portfolios,
    "monthly_portfolio_assignments.csv",
    index=False
)

del monthly, cap_at_formation, universe
gc.collect()

# ============================================================
# 12. COMPLETE HOLDING-PERIOD PANEL
# ============================================================

log("PHASE 5 — Creating holding-period panel")

panel = portfolios[
    [
        "permno", "holding_month",
        "formation_cap",
        "decile_on", "decile_id",
        "EW_on", "VW_on",
        "EW_id", "VW_id",
        "EW_market", "VW_market"
    ]
].merge(
    backtest_cal,
    on="holding_month",
    how="inner"
)

panel = panel.merge(
    prices[
        [
            "permno", "date", "open", "close",
            "ret_on", "ret_id", "ret_cc",
            "ret_cc_exdiv", "ret_on_exdiv",
            "valid_session", "close_available",
            "dlyprevdt", "dlydelflg",
            "dlyprcflg", "quote_observed",
            "half_spread", "volume"
        ]
    ],
    on=["permno", "date"],
    how="left",
    validate="one_to_one"
)

panel = panel.merge(
    previous_info,
    on=["permno", "date"],
    how="left",
    validate="one_to_one"
)

del prices, previous_info
gc.collect()

panel["valid_session"] = flag(
    panel["valid_session"]
)

panel["previous_market_date"] = (
    panel["date"].map(previous_date)
)

# Skip first overnight trade of every month.
# The previous month's signal was only completed
# at the formation-date close.

panel["enter_on"] = flag(
    panel["previous_close_available"].eq(True) &
    ~panel["first_day"]
)

panel["enter_id"] = flag(
    panel["open"].gt(0)
)

panel["exit_id"] = flag(
    panel["close"].gt(0) &
    panel["dlyprcflg"].eq("TR")
)

panel["modeled_on"] = (
    panel["ret_on"]
    .where(panel["enter_on"])
)

panel["modeled_id"] = (
    (panel["close"] / panel["open"] - 1)
    .where(
        panel["enter_id"] &
        panel["exit_id"]
    )
)

# Consecutive-date terminal return proxy.

terminal_proxy = flag(
    panel["enter_on"] &
    panel["modeled_on"].isna() &
    panel["dlydelflg"].eq("Y") &
    panel["ret_cc"].ge(-1) &
    np.isfinite(panel["ret_cc"]) &
    panel["dlyprevdt"].eq(
        panel["previous_market_date"]
    )
)

panel.loc[
    terminal_proxy, "modeled_on"
] = panel.loc[
    terminal_proxy, "ret_cc"
]

panel["terminal_proxy"] = terminal_proxy

panel["unresolved_on"] = (
    panel["enter_on"] &
    panel["modeled_on"].isna()
)

panel["unresolved_id"] = (
    panel["enter_id"] &
    panel["modeled_id"].isna()
)

# Zero return for unfilled entries.
# Zero mark for unresolved exits is provisional,
# and explicitly stress-tested later.

panel["modeled_on"] = (
    panel["modeled_on"].fillna(0)
)

panel["modeled_id"] = (
    panel["modeled_id"].fillna(0)
)

panel["calendar_gap"] = (
    panel["date"] -
    panel["previous_market_date"]
).dt.days.fillna(1)

panel["half_spread"] = (
    panel["half_spread"]
    .fillna(panel["date"].map(daily_median))
    .fillna(FALLBACK_HALF_SPREAD)
)

panel["previous_half_spread"] = (
    panel["previous_half_spread"]
    .fillna(
        panel["previous_market_date"]
        .map(daily_median)
    )
    .fillna(FALLBACK_HALF_SPREAD)
)

print("Holding panel:", f"{len(panel):,}")
print("Terminal proxies:", terminal_proxy.sum())
print("Unresolved overnight exits:", panel["unresolved_on"].sum())
print("Unresolved intraday exits:", panel["unresolved_id"].sum())

# ============================================================
# 13. ACADEMIC REPLICATION
# ============================================================

log("PHASE 6 — Academic decile replication")

academic = {}
spreads = {}
decile_rows = []
hypothesis_rows = []
hypothesis_subperiod_rows = []

for weighting in WEIGHTINGS:

    for sort in ["on", "id"]:

        weight = f"{weighting}_{sort}"
        decile = f"decile_{sort}"

        keys = [
            "holding_month",
            "date",
            decile
        ]

        temp = panel[keys].copy()

        observed = panel["valid_session"]

        temp["coverage"] = (
            panel[weight] * observed
        )

        for session in [
            "ret_on", "ret_id", "ret_cc"
        ]:

            temp[session] = (
                panel[weight] *
                panel[session]
                .where(observed, 0)
                .fillna(0)
            )

        daily = (
            temp.groupby(keys, observed=True)
            .sum()
            .reset_index()
        )

        for session in [
            "ret_on", "ret_id", "ret_cc"
        ]:

            daily[session] = (
                daily[session] /
                daily["coverage"]
            ).where(
                daily["coverage"] >=
                MIN_HOLDING_COVERAGE
            )

        monthly_deciles = (
            daily.groupby([
                "holding_month",
                decile
            ])[[
                "ret_on",
                "ret_id",
                "ret_cc"
            ]]
            .agg(
                lambda x: compound(x)
                if x.notna().all()
                else np.nan
            )
            .reset_index()
        )

        academic[(weighting, sort)] = (
            monthly_deciles
        )

        wide = monthly_deciles.pivot(
            index="holding_month",
            columns=decile,
            values=[
                "ret_on",
                "ret_id",
                "ret_cc"
            ]
        )

        spreads[(weighting, sort)] = (
            pd.DataFrame({

                "ON":
                    wide[("ret_on", 10)] -
                    wide[("ret_on", 1)],

                "ID":
                    wide[("ret_id", 10)] -
                    wide[("ret_id", 1)],

                "CC":
                    wide[("ret_cc", 10)] -
                    wide[("ret_cc", 1)]
            })
        )

        for d in range(1, 11):

            group = monthly_deciles.loc[
                monthly_deciles[decile].eq(d)
            ]

            for col in [
                "ret_on",
                "ret_id",
                "ret_cc"
            ]:

                decile_rows.append({
                    "Weighting": weighting,
                    "Sort": sort,
                    "Portfolio": f"D{d}",
                    "Session": col,
                    **hac_stats(group[col])
                })

        for col in ["ON", "ID", "CC"]:

            decile_rows.append({
                "Weighting": weighting,
                "Sort": sort,
                "Portfolio": "D10-D1",
                "Session": col,
                **hac_stats(
                    spreads[(weighting, sort)][col]
                )
            })

        save(
            daily,
            f"daily_deciles_{weighting}_{sort}.csv",
            index=False
        )

        save(
            monthly_deciles,
            f"monthly_deciles_{weighting}_{sort}.csv",
            index=False
        )

        del temp, daily, wide

    # All four hypothesis series are sign-adjusted
    # so positive returns support the hypothesis.

    hypotheses = {

        "Overnight Persistence":
            spreads[(weighting, "on")]["ON"],

        "Intraday Reversal":
            -spreads[(weighting, "on")]["ID"],

        "Overnight Reversal":
            -spreads[(weighting, "id")]["ON"],

        "Intraday Persistence":
            spreads[(weighting, "id")]["ID"]
    }

    for name, r in hypotheses.items():

        hypothesis_rows.append({
            "Weighting": weighting,
            "Hypothesis": name,
            **hac_stats(r)
        })

        for period, dates in PERIODS.items():

            sample = select_period(
                r, *dates
            )

            hypothesis_subperiod_rows.append({
                "Weighting": weighting,
                "Hypothesis": name,
                "Period": period,
                **hac_stats(sample)
            })

hypothesis_table = pd.DataFrame(
    hypothesis_rows
)

save(
    pd.DataFrame(decile_rows),
    "replication_tables.csv",
    index=False
)

save(
    hypothesis_table,
    "four_hypotheses.csv",
    index=False
)

save(
    pd.DataFrame(hypothesis_subperiod_rows),
    "subperiod_hypotheses.csv",
    index=False
)

print(
    hypothesis_table.round(4)
    .to_string(index=False)
)

# ============================================================
# 14. PAIRED EW-VW DIFFERENCE TESTS
# ============================================================

log("Testing EW versus VW differences")

difference_rows = []

for sort in ["on", "id"]:

    for session in ["ON", "ID", "CC"]:

        paired = pd.concat([
            spreads[("EW", sort)][session]
            .rename("EW"),

            spreads[("VW", sort)][session]
            .rename("VW")
        ], axis=1).dropna()

        difference = paired["VW"] - paired["EW"]

        difference_rows.append({
            "Sort": sort,
            "Session": session,

            "EW Mean (%)":
                paired["EW"].mean() * 100,

            "VW Mean (%)":
                paired["VW"].mean() * 100,

            **hac_stats(difference)
        })

save(
    pd.DataFrame(difference_rows),
    "paired_EW_VW_tests.csv",
    index=False
)

# ============================================================
# 15. POST-PUBLICATION PERSISTENCE
# ============================================================

log("Testing post-publication changes")

publication_rows = []

for (weighting, sort), series in spreads.items():

    for session in ["ON", "ID", "CC"]:

        r = series[session].dropna()

        post = pd.Series(
            (
                r.index >= pd.Period("2019-10")
            ).astype(int),
            index=r.index,
            name="Post"
        )

        if post.nunique() < 2:
            continue

        X = sm.add_constant(post)

        model = sm.OLS(r, X).fit(
            cov_type="HAC",
            cov_kwds={
                "maxlags": min(12, len(r) - 1)
            },
            use_t=True
        )

        publication_rows.append({
            "Weighting": weighting,
            "Sort": sort,
            "Session": session,

            "Pre Mean (%)":
                model.params["const"] * 100,

            "Post Mean (%)":
                (
                    model.params["const"] +
                    model.params["Post"]
                ) * 100,

            "Post Change (%)":
                model.params["Post"] * 100,

            "Change t-stat":
                model.tvalues["Post"],

            "Change p-value":
                model.pvalues["Post"],

            "N": int(model.nobs)
        })

save(
    pd.DataFrame(publication_rows),
    "publication_shift_tests.csv",
    index=False
)

# ============================================================
# 16. CONSTRUCT BENCHMARKS
# ============================================================

benchmarks = pd.DataFrame(
    index=backtest_dates
)

benchmarks["SPY"] = (
    spy_returns.reindex(backtest_dates)
)

for weighting in WEIGHTINGS:

    w = f"{weighting}_market"

    temp = pd.DataFrame({
        "date": panel["date"],

        "numerator": (
            panel[w] *
            panel["ret_cc"]
            .where(
                panel["valid_session"], 0
            )
            .fillna(0)
        ),

        "denominator": (
            panel[w] *
            panel["valid_session"]
        )
    })

    grouped = temp.groupby("date").sum()

    benchmarks[f"{weighting}_SP500"] = (
        grouped["numerator"] /
        grouped["denominator"]
    ).where(
        grouped["denominator"] > 0
    )

if benchmarks.isna().any().any():

    raise ValueError(
        "Incomplete benchmark returns."
    )

save(
    benchmarks,
    "benchmark_returns.csv"
)

# ============================================================
# 17. SESSION-SPECIFIC TRADING STRATEGIES
# ============================================================

log("PHASE 7 — Building EW and VW trading strategies")

SIGNALS = {
    "S1_ON_Persistence":
        ("on", "on", 10, 1),

    "S2_ID_Reversal":
        ("on", "id", 1, 10),

    "S3_ON_Reversal":
        ("id", "on", 1, 10),

    "S4_ID_Persistence":
        ("id", "id", 10, 1)
}

LONG_NAMES = {
    "S1_ON_Persistence": "L1_ON_Winners_ON",
    "S2_ID_Reversal": "L2_ON_Losers_ID",
    "S3_ON_Reversal": "L3_ID_Losers_ON",
    "S4_ID_Persistence": "L4_ID_Winners_ID"
}

COMBINATIONS = {

    "LS_ON_Sort": (
        ["S1_ON_Persistence"],
        ["S2_ID_Reversal"]
    ),

    "LS_ID_Sort": (
        ["S3_ON_Reversal"],
        ["S4_ID_Persistence"]
    ),

    "LS_All_Signals": (
        ["S1_ON_Persistence", "S3_ON_Reversal"],
        ["S2_ID_Reversal", "S4_ID_Persistence"]
    ),

    "LO_ON_Sort": (
        ["L1_ON_Winners_ON"],
        ["L2_ON_Losers_ID"]
    ),

    "LO_ID_Sort": (
        ["L3_ID_Losers_ON"],
        ["L4_ID_Winners_ID"]
    ),

    "LO_All_Signals": (
        ["L1_ON_Winners_ON", "L3_ID_Losers_ON"],
        ["L2_ON_Losers_ID", "L4_ID_Winners_ID"]
    )
}


def combine_sessions(individual):

    result = individual.copy()

    for name, (on, intraday) in COMBINATIONS.items():

        overnight_return = (
            individual[on].mean(axis=1)
        )

        intraday_return = (
            individual[intraday].mean(axis=1)
        )

        result[name] = (
            (1 + overnight_return) *
            (1 + intraday_return) - 1
        )

    return result


def combine_exposures(individual):

    result = individual.copy()

    for name, (on, intraday) in COMBINATIONS.items():

        result[name] = (
            individual[on].mean(axis=1) +
            individual[intraday].mean(axis=1)
        )

    return result


def get_leg(
    panel,
    weighting,
    sort,
    session,
    decile
):

    weight = f"{weighting}_{sort}"

    selected = panel.loc[
        panel[f"decile_{sort}"].eq(decile),
        [
            "date",
            weight,
            f"enter_{session}",
            f"modeled_{session}",
            f"unresolved_{session}",
            "calendar_gap",
            "half_spread",
            "previous_half_spread",
            "quote_observed",
            "previous_quote_observed"
        ]
    ].copy()

    entered = selected[
        f"enter_{session}"
    ].astype(float)

    selected["return"] = (
        selected[f"modeled_{session}"]
    )

    selected["entered"] = entered

    # Round-trip turnover is approximated by
    # twice the start-of-session notional.

    selected["turnover"] = 2 * entered

    selected["missing_exit"] = (
        selected[f"unresolved_{session}"]
        .astype(float)
    )

    selected["borrow_days"] = entered * (
        selected["calendar_gap"]
        if session == "on"
        else 1
    )

    # Closing half-spread:
    # overnight entry uses previous close;
    # intraday exit uses current close.

    selected["close_cost"] = entered * (

        selected["previous_half_spread"]
        if session == "on"
        else selected["half_spread"]
    )

    # Both opening entry and opening exit use a
    # lagged closing half-spread proxy.

    selected["open_cost_base"] = (
        entered *
        selected["previous_half_spread"]
    )

    selected["observed_close_quote"] = entered * (

        flag(selected["previous_quote_observed"])
        if session == "on"
        else flag(selected["quote_observed"])
    )

    selected["observed_open_proxy"] = (
        entered *
        flag(selected["previous_quote_observed"])
    )

    metrics = [
        "return",
        "entered",
        "turnover",
        "missing_exit",
        "borrow_days",
        "close_cost",
        "open_cost_base",
        "observed_close_quote",
        "observed_open_proxy"
    ]

    return weighted_group(
        selected,
        ["date"],
        metrics,
        weight
    ).reindex(backtest_dates)


strategy_data = {}

for weighting in WEIGHTINGS:

    print(f"\nConstructing {weighting} strategies")

    state = {
        name: pd.DataFrame(index=backtest_dates)
        for name in [
            "gross",
            "turnover",
            "missing",
            "borrow_days",
            "close_cost",
            "open_cost"
        ]
    }

    for name, config in SIGNALS.items():

        sort, session, long_decile, short_decile = config

        long = get_leg(
            panel,
            weighting,
            sort,
            session,
            long_decile
        )

        short = get_leg(
            panel,
            weighting,
            sort,
            session,
            short_decile
        )

        lo_name = LONG_NAMES[name]

        # Long-short:
        # 50% long, 50% short, 100% gross allocation.

        state["gross"][name] = (
            0.5 * (
                long["return"] - short["return"]
            )
        )

        # Long-only:
        # 100% long allocation.

        state["gross"][lo_name] = (
            long["return"]
        )

        for target, source in [
            ("turnover", "turnover"),
            ("missing", "missing_exit"),
            ("close_cost", "close_cost"),
            ("open_cost", "open_cost_base")
        ]:

            state[target][name] = 0.5 * (
                long[source] + short[source]
            )

            state[target][lo_name] = (
                long[source]
            )

        state["borrow_days"][name] = (
            0.5 * short["borrow_days"]
        )

        state["borrow_days"][lo_name] = 0.0

    for name, frame in state.items():

        if frame.isna().any().any():

            raise ValueError(
                f"{weighting}: incomplete {name} data."
            )

    assert state["turnover"].ge(0).all().all()

    assert state["turnover"].le(
        2 + 1e-10
    ).all().all()

    strategy_data[weighting] = state

# ============================================================
# 18. RETURN AND TRANSACTION COST ENGINE
# ============================================================

def calculate_returns(
    weighting,
    cost_bps=0,
    quote_model=False,
    opening_multiplier=1.0,
    extra_slippage_bps=0,
    annual_borrow_rate=0,
    missing_exit_stress=0
):

    state = strategy_data[weighting]

    net = state["gross"].copy()

    fixed_cost = (
        cost_bps + extra_slippage_bps
    ) / 10000

    net -= (
        fixed_cost * state["turnover"]
    )

    if quote_model:

        net -= (
            state["close_cost"] +
            opening_multiplier * state["open_cost"]
        )

    net -= (
        annual_borrow_rate / 365 *
        state["borrow_days"]
    )

    net -= (
        missing_exit_stress *
        state["missing"]
    )

    return combine_sessions(net)


for weighting in WEIGHTINGS:

    gross = calculate_returns(weighting)

    np.testing.assert_allclose(
        gross.to_numpy(),

        combine_sessions(
            strategy_data[weighting]["gross"]
        ).to_numpy()
    )

    save(
        gross,
        f"gross_strategy_returns_{weighting}.csv"
    )

# ============================================================
# 19. FIXED AND EMPIRICAL TRADING COST ANALYSIS
# ============================================================

log("PHASE 8 — Net performance and transaction costs")

fixed_rows = []
quote_rows = []
borrow_rows = []
missing_rows = []
subperiod_rows = []
turnover_rows = []
cost_diagnostics = []

for weighting in WEIGHTINGS:

    for c in COST_GRID:

        returns = calculate_returns(
            weighting,
            cost_bps=c
        )

        for name in returns.columns:

            fixed_rows.append({
                "Weighting": weighting,
                "Strategy": name,
                "Cost One-Way (bps)": c,
                **performance(returns[name])
            })

    # Empirical quote-based model.

    for multiplier in OPEN_MULTIPLIERS:

        for slippage in SLIPPAGE_GRID:

            returns = calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=multiplier,
                extra_slippage_bps=slippage
            )

            for name in returns.columns:

                quote_rows.append({
                    "Weighting": weighting,
                    "Strategy": name,

                    "Opening Spread Multiplier":
                        multiplier,

                    "Extra One-Way Slippage (bps)":
                        slippage,

                    **performance(returns[name])
                })

    # Primary quote-proxy specification.

    primary_quote = calculate_returns(
        weighting,
        quote_model=True,
        opening_multiplier=2
    )

    save(
        primary_quote,
        f"quote_proxy_net_returns_{weighting}.csv"
    )

    # Borrow sensitivity at assumed 1bp one-way cost.

    for fee in BORROW_GRID:

        returns = calculate_returns(
            weighting,
            cost_bps=1,
            annual_borrow_rate=fee
        )

        for name in returns.columns:

            if name.startswith(("S", "LS_")):

                borrow_rows.append({
                    "Weighting": weighting,
                    "Strategy": name,
                    "Cost One-Way (bps)": 1,
                    "Borrow Fee Annual (%)": fee * 100,
                    **performance(returns[name])
                })

    # Missing exit stress tests.

    for shock in [0, 0.10, 0.25, 1.0]:

        returns = calculate_returns(
            weighting,
            missing_exit_stress=shock
        )

        for name in returns.columns:

            missing_rows.append({
                "Weighting": weighting,
                "Strategy": name,
                "Adverse Exit Shock (%)": shock * 100,
                **performance(returns[name])
            })

    # Subperiod performance.

    for period, dates in PERIODS.items():

        models = {

            "Gross":
                calculate_returns(weighting),

            "Fixed 1bp":
                calculate_returns(
                    weighting,
                    cost_bps=1
                ),

            "Fixed 2bp":
                calculate_returns(
                    weighting,
                    cost_bps=2
                ),

            "Quote Proxy":
                primary_quote
        }

        for model_name, returns in models.items():

            returns = returns.join(
                benchmarks[["SPY"]]
            )

            sample = select_period(
                returns,
                *dates
            )

            for name in sample.columns:

                subperiod_rows.append({
                    "Weighting": weighting,
                    "Period": period,
                    "Cost Model": model_name,
                    "Strategy": name,
                    **performance(sample[name])
                })

    # Exposure and cost diagnostics.

    state = strategy_data[weighting]

    turnover = combine_exposures(
        state["turnover"]
    )

    quote_drag = combine_exposures(
        state["close_cost"] +
        2 * state["open_cost"]
    )

    for name in turnover.columns:

        turnover_rows.append({
            "Weighting": weighting,
            "Strategy": name,

            "Mean Daily Traded Notional":
                turnover[name].mean(),

            "Annual Traded Notional":
                turnover[name].mean() * 252
        })

        total_turnover = turnover[name].sum()

        effective_bps = (
            quote_drag[name].sum() /
            total_turnover * 10000
            if total_turnover > 0
            else np.nan
        )

        cost_diagnostics.append({
            "Weighting": weighting,
            "Strategy": name,

            "Effective One-Way Quote Cost (bps)":
                effective_bps,

            "Mean Daily Quote Drag (bps)":
                quote_drag[name].mean() * 10000,

            "Annualized Arithmetic Quote Drag (%)":
                quote_drag[name].mean() * 252 * 100
        })

fixed_table = pd.DataFrame(fixed_rows)

quote_table = pd.DataFrame(quote_rows)

subperiod_table = pd.DataFrame(subperiod_rows)

save(
    fixed_table,
    "transaction_cost_sensitivity.csv",
    index=False
)

save(
    quote_table,
    "empirical_quote_cost_sensitivity.csv",
    index=False
)

save(
    pd.DataFrame(borrow_rows),
    "borrow_cost_sensitivity.csv",
    index=False
)

save(
    pd.DataFrame(missing_rows),
    "missing_exit_sensitivity.csv",
    index=False
)

save(
    subperiod_table,
    "subperiod_performance.csv",
    index=False
)

save(
    pd.DataFrame(turnover_rows),
    "turnover_summary.csv",
    index=False
)

save(
    pd.DataFrame(cost_diagnostics),
    "empirical_cost_diagnostics.csv",
    index=False
)

# ============================================================
# 20. BREAK-EVEN TRANSACTION COSTS
# ============================================================

log("Calculating break-even trading costs")

def break_even(
    weighting,
    strategy,
    benchmark,
    max_bps=50
):

    benchmark_growth = (
        np.log1p(benchmark).mean()
    )

    def objective(bps):

        r = calculate_returns(
            weighting,
            cost_bps=bps
        )[strategy]

        if (r <= -1).any():
            return -np.inf

        return (
            np.log1p(r).mean() -
            benchmark_growth
        )

    if objective(0) < 0:

        return np.nan, "Gross below target"

    if objective(max_bps) >= 0:

        return max_bps, "Above upper bound"

    lo, hi = 0.0, max_bps

    for _ in range(35):

        mid = (lo + hi) / 2

        if objective(mid) > 0:
            lo = mid

        else:
            hi = mid

    return (
        (lo + hi) / 2,
        "Estimated"
    )


break_even_rows = []

for weighting in WEIGHTINGS:

    for name in calculate_returns(weighting).columns:

        targets = {

            "Zero Nominal Return":

                pd.Series(
                    0.0,
                    index=backtest_dates
                ),

            "SPY Buy-and-Hold":

                benchmarks["SPY"]
        }

        for target, benchmark in targets.items():

            bps, status = break_even(
                weighting,
                name,
                benchmark
            )

            break_even_rows.append({
                "Weighting": weighting,
                "Strategy": name,
                "Target": target,
                "Break-Even One-Way (bps)": bps,
                "Status": status
            })

save(
    pd.DataFrame(break_even_rows),
    "break_even_costs.csv",
    index=False
)

# ============================================================
# 21. LOWER-TURNOVER MONTHLY STRATEGIES
# ============================================================

log("PHASE 9 — Lower-turnover monthly strategies")

extreme = panel.loc[
    panel["decile_on"].isin([1, 10]) |
    panel["decile_id"].isin([1, 10]),

    [
        "permno", "holding_month", "date",
        "first_day", "close_available",
        "ret_cc", "ret_cc_exdiv",
        "dlyprevdt", "dlydelflg",
        "calendar_gap", "half_spread",
        "decile_on", "decile_id",
        "EW_on", "VW_on",
        "EW_id", "VW_id"
    ]
].copy()

keys = ["permno", "holding_month"]

extreme = extreme.sort_values(
    keys + ["date"]
)

extreme["entry_ok"] = flag(
    extreme["first_day"] &
    extreme["close_available"].eq(True)
)

extreme["entered"] = (
    extreme.groupby(keys)["entry_ok"]
    .transform("max")
)

extreme["entry_date"] = (
    extreme.groupby(keys)["date"]
    .transform("min")
)

extreme["terminal"] = flag(
    extreme["dlydelflg"].eq("Y")
)

terminal_count = (
    extreme.groupby(keys)["terminal"]
    .cumsum()
)

extreme["after_terminal"] = (
    terminal_count -
    extreme["terminal"].astype(int)
).gt(0)

active = (
    extreme["entered"] &
    ~extreme["first_day"] &
    ~extreme["after_terminal"]
)

valid_hold = flag(
    active &
    extreme["ret_cc"].ge(-1) &
    np.isfinite(extreme["ret_cc"]) &
    extreme["dlyprevdt"].ge(
        extreme["entry_date"]
    )
)

extreme["hold_growth"] = (
    1 +
    extreme["ret_cc"]
    .where(valid_hold, 0)
    .fillna(0)
)

extreme["hold_price_growth"] = (
    1 +
    extreme["ret_cc_exdiv"]
    .where(
        valid_hold &
        extreme["ret_cc_exdiv"].ge(-1),
        0
    )
    .fillna(0)
)

extreme["missing_mark"] = (
    active & ~valid_hold
)

extreme["resolved_terminal"] = (
    extreme["terminal"] & valid_hold
)

extreme["holding_days"] = (
    active.astype(float) *
    extreme["calendar_gap"]
)

monthly_stock = (
    extreme.groupby(keys)
    .agg(
        growth=("hold_growth", "prod"),

        price_growth=(
            "hold_price_growth", "prod"
        ),

        entered=("entered", "first"),

        missing_marks=(
            "missing_mark", "sum"
        ),

        terminal=(
            "resolved_terminal", "max"
        ),

        holding_days=(
            "holding_days", "sum"
        ),

        decile_on=("decile_on", "first"),
        decile_id=("decile_id", "first"),

        EW_on=("EW_on", "first"),
        VW_on=("VW_on", "first"),

        EW_id=("EW_id", "first"),
        VW_id=("VW_id", "first")
    )
    .reset_index()
)

monthly_stock["hold_return"] = (
    monthly_stock["growth"] - 1
)

first = extreme.groupby(keys).head(1)

last = extreme.groupby(keys).tail(1)

entry_cost = first[
    keys + ["half_spread"]
].rename(columns={
    "half_spread": "entry_spread"
})

exit_cost = last[
    keys + ["half_spread", "close_available"]
].rename(columns={
    "half_spread": "exit_spread",
    "close_available": "exit_available"
})

monthly_stock = monthly_stock.merge(
    entry_cost,
    on=keys,
    how="left",
    validate="one_to_one"
).merge(
    exit_cost,
    on=keys,
    how="left",
    validate="one_to_one"
)

monthly_stock["unresolved_exit"] = (
    monthly_stock["entered"] &
    ~monthly_stock["terminal"] &
    ~monthly_stock["exit_available"].eq(True)
)

# Monthly exit notional is adjusted for price growth.
# Delisting payoffs do not incur a modeled exchange sale.

monthly_stock["entry_notional"] = (
    monthly_stock["entered"].astype(float)
)

monthly_stock["exit_notional"] = (
    monthly_stock["entry_notional"] *
    monthly_stock["price_growth"] *
    (~monthly_stock["terminal"]).astype(float)
)

monthly_stock["turnover"] = (
    monthly_stock["entry_notional"] +
    monthly_stock["exit_notional"]
)

monthly_stock["quote_cost"] = (
    monthly_stock["entry_notional"] *
    monthly_stock["entry_spread"] +

    monthly_stock["exit_notional"] *
    monthly_stock["exit_spread"]
)

save(
    monthly_stock,
    "monthly_holding_diagnostics.csv",
    index=False
)

print(
    "Monthly unresolved exits:",
    monthly_stock["unresolved_exit"].sum()
)

monthly_rows = []

monthly_series = {}

for weighting in WEIGHTINGS:

    legs = {}

    for sort in ["on", "id"]:

        selected = monthly_stock.loc[
            monthly_stock[f"decile_{sort}"]
            .isin([1, 10])
        ]

        legs[sort] = weighted_group(
            selected,
            [
                "holding_month",
                f"decile_{sort}"
            ],
            [
                "hold_return",
                "turnover",
                "holding_days",
                "quote_cost",
                "unresolved_exit"
            ],
            f"{weighting}_{sort}"
        ).unstack(f"decile_{sort}")

    specifications = [
        ("Gross", 0, False),
        ("Fixed 1bp", 1, False),
        ("Fixed 2bp", 2, False),
        ("Fixed 5bp", 5, False),
        ("Fixed 10bp", 10, False),
        ("Quote Proxy", 0, True)
    ]

    for model, bps, use_quotes in specifications:

        returns = pd.DataFrame()

        for sort, winner, loser in [
            ("on", 1, 10),
            ("id", 10, 1)
        ]:

            leg = legs[sort]

            if use_quotes:

                long_cost = leg[
                    ("quote_cost", winner)
                ]

                short_cost = leg[
                    ("quote_cost", loser)
                ]

            else:

                long_cost = (
                    bps / 10000 *
                    leg[("turnover", winner)]
                )

                short_cost = (
                    bps / 10000 *
                    leg[("turnover", loser)]
                )

            returns[f"Monthly_LS_{sort}"] = (
                0.5 * (

                    leg[("hold_return", winner)] -
                    leg[("hold_return", loser)] -

                    long_cost -
                    short_cost
                )
            )

            returns[f"Monthly_LO_{sort}"] = (
                leg[("hold_return", winner)] -
                long_cost
            )

        returns["Monthly_LS_Combined"] = (
            returns[
                ["Monthly_LS_on", "Monthly_LS_id"]
            ].mean(axis=1)
        )

        returns["Monthly_LO_Combined"] = (
            returns[
                ["Monthly_LO_on", "Monthly_LO_id"]
            ].mean(axis=1)
        )

        monthly_series[(weighting, model)] = returns

        for name in returns.columns:

            monthly_rows.append({
                "Weighting": weighting,
                "Strategy": name,
                "Cost Model": model,

                **performance(
                    returns[name],
                    frequency=12
                ),

                **hac_stats(returns[name])
            })

        safe_model = model.replace(" ", "_")

        save(
            returns,
            f"monthly_returns_{weighting}_{safe_model}.csv"
        )

save(
    pd.DataFrame(monthly_rows),
    "monthly_strategy_performance.csv",
    index=False
)

del extreme, monthly_stock
gc.collect()

# ============================================================
# 22. FAMA-FRENCH FACTOR LOADING
# ============================================================

log("PHASE 10 — Factor-adjusted performance")

def read_factors(filename, required):

    path = DATA / filename

    with path.open(
        encoding="latin-1"
    ) as file:

        lines = file.readlines()

    header = next(
        i for i, line in enumerate(lines)

        if line.lstrip().startswith(",")
        or line.lower().startswith("date,")
    )

    frame = pd.read_csv(
        path,
        skiprows=header,
        encoding="latin-1"
    )

    frame.columns = (
        frame.columns.str.strip()
    )

    frame = frame.rename(columns={
        frame.columns[0]: "date",
        "Mkt-RF": "Mkt_RF"
    })

    dates = (
        frame["date"].astype(str).str.strip()
    )

    # Accommodate numeric date parsing if a CSV
    # includes blank/footer rows.

    dates = dates.str.replace(
        r"\.0$", "",
        regex=True
    )

    valid_dates = dates.str.fullmatch(
        r"\d{8}"
    )

    frame = frame.loc[valid_dates].copy()

    frame["date"] = pd.to_datetime(
        dates.loc[frame.index],
        format="%Y%m%d"
    )

    frame = frame.set_index("date")[required]

    frame = frame.apply(
        pd.to_numeric,
        errors="coerce"
    )

    frame = frame.replace(
        [-99.99, -999], np.nan
    )

    # Download pipeline exports percentage units.
    # Convert back to decimal returns.

    frame = frame / 100

    frame = frame.sort_index()

    assert frame.index.is_unique

    return frame


ff3 = read_factors(
    "F-F_Research_Data_Factors_daily.csv",
    ["Mkt_RF", "SMB", "HML", "RF"]
)

ff5 = read_factors(
    "F-F_Research_Data_5_Factors_2x3_daily.csv",
    ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "RF"]
)

mom = read_factors(
    "F-F_Momentum_Factor_daily.csv",
    ["Mom"]
)

models = {
    "CAPM": (
        ff3,
        ["Mkt_RF"]
    ),

    "FF3": (
        ff3,
        ["Mkt_RF", "SMB", "HML"]
    ),

    "Carhart4": (
        ff3.join(mom),
        ["Mkt_RF", "SMB", "HML", "Mom"]
    ),

    "FF5": (
        ff5,
        ["Mkt_RF", "SMB", "HML", "RMW", "CMA"]
    ),

    "FF5+Momentum": (
        ff5.join(mom),
        [
            "Mkt_RF", "SMB", "HML",
            "RMW", "CMA", "Mom"
        ]
    )
}

for name, (factor_data, factors) in models.items():

    if factor_data.reindex(
        backtest_dates
    )[factors + ["RF"]].isna().any().any():

        raise ValueError(
            f"Missing factor coverage: {name}"
        )

print(
    "Daily market factor volatility:",
    ff3["Mkt_RF"].std()
)

# ============================================================
# 23. FACTOR REGRESSIONS
# ============================================================

factor_rows = []

factor_subperiod_rows = []

for weighting in WEIGHTINGS:

    strategies = pd.DataFrame(
        index=backtest_dates
    )

    specifications = {

        "Gross":
            calculate_returns(weighting),

        "Fixed_1bp":
            calculate_returns(
                weighting,
                cost_bps=1
            ),

        "Fixed_2bp":
            calculate_returns(
                weighting,
                cost_bps=2
            ),

        "Quote_Proxy":
            calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=2
            ),

        "Quote_Plus_Borrow":
            calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=2,
                annual_borrow_rate=0.01
            )
    }

    for model, returns in specifications.items():

        strategies[f"LS_{model}"] = (
            returns["LS_All_Signals"]
        )

        strategies[f"LO_{model}"] = (
            returns["LO_All_Signals"]
        )

    strategies["SPY"] = benchmarks["SPY"]

    strategies["Universe_Benchmark"] = (
        benchmarks[f"{weighting}_SP500"]
    )

    for model_name, (factor_data, factors) in models.items():

        f = factor_data.reindex(
            backtest_dates
        )

        for name in strategies.columns:

            conventions = [
                "Zero-Interest Equity"
            ]

            if name.startswith("LS_"):

                conventions.append(
                    "Excess-Return Overlay"
                )

            for convention in conventions:

                if convention == "Excess-Return Overlay":

                    y = strategies[name]

                else:

                    y = strategies[name] - f["RF"]

                X = sm.add_constant(
                    f[factors],
                    has_constant="add"
                )

                result = sm.OLS(y, X).fit(
                    cov_type="HAC",
                    cov_kwds={
                        "maxlags": DAILY_HAC_LAGS
                    },
                    use_t=True
                )

                ci = (
                    result.conf_int()
                    .loc["const"] * 252 * 100
                )

                factor_rows.append({
                    "Weighting": weighting,
                    "Strategy": name,
                    "Model": model_name,
                    "Convention": convention,

                    "Annual Alpha (%)":
                        result.params["const"] * 252 * 100,

                    "Alpha t-stat":
                        result.tvalues["const"],

                    "Alpha p-value":
                        result.pvalues["const"],

                    "CI Lower (%)": ci.iloc[0],
                    "CI Upper (%)": ci.iloc[1],

                    "R2": result.rsquared,
                    "N": int(result.nobs),

                    **result.params[
                        factors
                    ].to_dict()
                })

                # Subperiod factor analysis.
                # Restrict to FF5 to avoid unnecessary
                # multiple model comparisons.

                if model_name == "FF5":

                    for period, dates in PERIODS.items():

                        y_sub = select_period(
                            y, *dates
                        )

                        X_sub = X.reindex(
                            y_sub.index
                        )

                        if len(y_sub) < 30:
                            continue

                        fit = sm.OLS(
                            y_sub,
                            X_sub
                        ).fit(
                            cov_type="HAC",
                            cov_kwds={
                                "maxlags": DAILY_HAC_LAGS
                            },
                            use_t=True
                        )

                        factor_subperiod_rows.append({
                            "Weighting": weighting,
                            "Strategy": name,
                            "Period": period,
                            "Convention": convention,

                            "Annual Alpha (%)":
                                fit.params["const"] * 252 * 100,

                            "Alpha t-stat":
                                fit.tvalues["const"],

                            "Alpha p-value":
                                fit.pvalues["const"],

                            "N": int(fit.nobs)
                        })

factor_table = pd.DataFrame(factor_rows)

save(
    factor_table,
    "factor_regressions.csv",
    index=False
)

save(
    pd.DataFrame(factor_subperiod_rows),
    "subperiod_factor_regressions.csv",
    index=False
)

# ============================================================
# 24. RETAIL INVESTABILITY
# ============================================================

log("PHASE 11 — Retail long-only investability")

retail_rows = []

retail_strategies = [
    "L1_ON_Winners_ON",
    "L2_ON_Losers_ID",
    "L3_ID_Losers_ON",
    "L4_ID_Winners_ID",
    "LO_ON_Sort",
    "LO_ID_Sort",
    "LO_All_Signals"
]

# The cash return benchmark uses the daily RF factor.
# Trading strategies themselves retain the original
# zero-interest cash convention.

rf = ff3["RF"].reindex(
    backtest_dates
)

for weighting in WEIGHTINGS:

    models = {

        "Gross":
            calculate_returns(weighting),

        "Fixed 1bp":
            calculate_returns(
                weighting,
                cost_bps=1
            ),

        "Fixed 2bp":
            calculate_returns(
                weighting,
                cost_bps=2
            ),

        "Quote Proxy":
            calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=2
            ),

        "Quote Plus 1bp Slippage":
            calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=2,
                extra_slippage_bps=1
            )
    }

    for model, strategies in models.items():

        for name in retail_strategies:

            for period in [
                "Full Sample",
                "Post-Publication",
                "Recent Market"
            ]:

                dates = PERIODS[period]

                r = select_period(
                    strategies[name],
                    *dates
                )

                market = benchmarks[
                    "SPY"
                ].reindex(r.index)

                cash = rf.reindex(r.index)

                r_stats = performance(r)

                spy_stats = performance(market)

                cash_stats = performance(cash)

                retail_rows.append({
                    "Weighting": weighting,
                    "Strategy": name,
                    "Period": period,
                    "Cost Model": model,

                    **r_stats,

                    "SPY CAGR (%)":
                        spy_stats["CAGR (%)"],

                    "Cash CAGR (%)":
                        cash_stats["CAGR (%)"],

                    "CAGR Advantage vs SPY (%)":
                        r_stats["CAGR (%)"] -
                        spy_stats["CAGR (%)"],

                    "CAGR Advantage vs Cash (%)":
                        r_stats["CAGR (%)"] -
                        cash_stats["CAGR (%)"],

                    **{
                        "SPY-relative " + key: value
                        for key, value in hac_stats(
                            r - market,
                            lags=DAILY_HAC_LAGS
                        ).items()
                    }
                })

save(
    pd.DataFrame(retail_rows),
    "retail_investability.csv",
    index=False
)

# ============================================================
# 25. MAIN WEALTH SERIES
# ============================================================

log("PHASE 12 — Research figures and tables")

all_returns = pd.DataFrame(
    index=backtest_dates
)

for weighting in WEIGHTINGS:

    specs = {

        "Gross":
            calculate_returns(weighting),

        "1bp":
            calculate_returns(
                weighting,
                cost_bps=1
            ),

        "2bp":
            calculate_returns(
                weighting,
                cost_bps=2
            ),

        "Quote":
            calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=2
            )
    }

    for label, returns in specs.items():

        for strategy in [
            "LS_All_Signals",
            "LO_All_Signals"
        ]:

            all_returns[
                f"{weighting}_{strategy}_{label}"
            ] = returns[strategy]

all_returns["SPY"] = benchmarks["SPY"]
all_returns["Risk-Free"] = rf

save(
    all_returns,
    "main_daily_strategy_returns.csv"
)

wealth = 100 * (
    1 + all_returns
).cumprod()

save(
    wealth,
    "cumulative_wealth.csv"
)

drawdowns = (
    wealth /
    wealth.cummax().clip(lower=100) - 1
)

save(
    drawdowns,
    "drawdowns.csv"
)

annual_returns = (
    (1 + all_returns)
    .groupby(all_returns.index.year)
    .prod() - 1
)

save(
    annual_returns,
    "annual_returns.csv"
)

rolling_sharpe = (
    all_returns.rolling(252).mean() /
    all_returns.rolling(252).std() *
    np.sqrt(252)
)

save(
    rolling_sharpe,
    "rolling_sharpe.csv"
)

# ============================================================
# FIGURE 1 — DECILE TUG-OF-WAR PATTERNS
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

for i, weighting in enumerate(WEIGHTINGS):

    for j, sort in enumerate(["on", "id"]):

        ax = axes[i, j]

        data = academic[(weighting, sort)]

        means = (
            data.groupby(
                f"decile_{sort}"
            )[["ret_on", "ret_id"]]
            .mean() * 100
        )

        means.columns = [
            "Overnight",
            "Intraday"
        ]

        means.plot(
            kind="bar",
            ax=ax,
            color=["#174A7E", "#D98236"]
        )

        label = (
            "Overnight"
            if sort == "on"
            else "Intraday"
        )

        ax.set_title(
            f"{weighting}: Sorted by past {label}"
        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.set_ylabel("Mean monthly return (%)")
        ax.set_xlabel("Decile")

fig.tight_layout()

fig.savefig(
    OUT / "01_decile_tug_of_war.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# FIGURE 2 — HISTORICAL QUOTED SPREADS
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 5)
)

annual_spreads.loc[
    2005:2025,
    "median_full_spread_bps"
].plot(
    ax=ax,
    color="#174A7E",
    marker="o"
)

ax.set_title(
    "Historical Median Closing Bid-Ask Spread"
)

ax.set_ylabel("Full quoted spread (bps)")
ax.set_xlabel("Year")

fig.tight_layout()

fig.savefig(
    OUT / "02_historical_spreads.png",
    dpi=200
)

plt.close(fig)

# ============================================================
# FIGURE 3 — GROSS VS NET PERFORMANCE
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for i, weighting in enumerate(WEIGHTINGS):

    for j, strat in enumerate([
        "LS_All_Signals",
        "LO_All_Signals"
    ]):

        ax = axes[i, j]

        cols = [
            f"{weighting}_{strat}_Gross",
            f"{weighting}_{strat}_1bp",
            f"{weighting}_{strat}_Quote",
            "SPY"
        ]

        wealth[cols].plot(ax=ax)

        ax.set_yscale("log")

        ax.set_title(
            f"{weighting}: {strat}"
        )

        ax.set_ylabel(
            "Value of $100 (log scale)"
        )

fig.tight_layout()

fig.savefig(
    OUT / "03_gross_vs_net_wealth.png",
    dpi=200
)

plt.close(fig)

# ============================================================
# FIGURE 4 — COST SENSITIVITY
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

for ax, strat in zip(
    axes,
    ["LS_All_Signals", "LO_All_Signals"]
):

    for weighting in WEIGHTINGS:

        data = fixed_table.loc[
            fixed_table["Weighting"].eq(weighting) &
            fixed_table["Strategy"].eq(strat)
        ]

        ax.plot(
            data["Cost One-Way (bps)"],
            data["CAGR (%)"],
            marker="o",
            label=weighting,
            color=COLORS[weighting]
        )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel("One-way transaction cost (bps)")
    ax.set_ylabel("CAGR (%)")
    ax.set_title(strat)
    ax.legend()

fig.tight_layout()

fig.savefig(
    OUT / "04_cost_sensitivity.png",
    dpi=200
)

plt.close(fig)

# ============================================================
# FIGURE 5 — ROLLING SHARPE
# ============================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

rolling_sharpe[
    [
        "EW_LS_All_Signals_Quote",
        "VW_LS_All_Signals_Quote",
        "EW_LO_All_Signals_Quote",
        "VW_LO_All_Signals_Quote",
        "SPY"
    ]
].plot(ax=ax)

ax.axhline(0, color="black")

ax.set_title(
    "Rolling 252-Day Sharpe Ratio"
)

fig.tight_layout()

fig.savefig(
    OUT / "05_rolling_sharpe.png",
    dpi=200
)

plt.close(fig)

# ============================================================
# FIGURE 6 — DRAWDOWNS
# ============================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

(
    drawdowns[
        [
            "EW_LS_All_Signals_Quote",
            "VW_LS_All_Signals_Quote",
            "EW_LO_All_Signals_Quote",
            "VW_LO_All_Signals_Quote",
            "SPY"
        ]
    ] * 100
).plot(ax=ax)

ax.set_title(
    "Drawdown Comparison: Quote-Based Net Returns"
)

ax.set_ylabel("Drawdown (%)")

fig.tight_layout()

fig.savefig(
    OUT / "06_drawdowns.png",
    dpi=200
)

plt.close(fig)

# ============================================================
# FIGURE 7 — PERSISTENCE ACROSS PERIODS
# ============================================================

sub = pd.DataFrame(
    hypothesis_subperiod_rows
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6),
    sharey=True
)

for ax, weighting in zip(
    axes,
    WEIGHTINGS
):

    data = sub.loc[
        sub["Weighting"].eq(weighting) &

        sub["Period"].isin([
            "Original Sample Overlap",
            "Pre-Publication OOS",
            "Post-Publication"
        ])
    ]

    pivot = data.pivot(
        index="Hypothesis",
        columns="Period",
        values="Mean (%)"
    )

    pivot.plot(
        kind="bar",
        ax=ax
    )

    ax.axhline(
        0,
        color="black"
    )

    ax.set_title(weighting)
    ax.set_ylabel("Sign-adjusted monthly spread (%)")
    ax.tick_params(axis="x", labelrotation=20)

fig.tight_layout()

fig.savefig(
    OUT / "07_post_publication_persistence.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# FIGURE 8 — FACTOR ADJUSTED ALPHA
# ============================================================

alpha_plot = factor_table.loc[

    factor_table["Model"].eq("FF5") &

    factor_table["Convention"].eq(
        "Zero-Interest Equity"
    ) &

    factor_table["Strategy"].isin([
        "LS_Gross",
        "LS_Quote_Proxy",
        "LO_Gross",
        "LO_Quote_Proxy"
    ])
].pivot(
    index="Strategy",
    columns="Weighting",
    values="Annual Alpha (%)"
)

ax = alpha_plot.plot(
    kind="bar",
    figsize=(11, 5),
    color=["#174A7E", "#D98236"]
)

ax.axhline(
    0,
    color="black"
)

ax.set_title(
    "Fama-French Five-Factor Alpha"
)

ax.set_ylabel(
    "Annualized arithmetic alpha (%)"
)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUT / "08_factor_adjusted_alpha.png",
    dpi=200
)

plt.close()

# ============================================================
# 26. FINAL MASTER RESEARCH TABLE
# ============================================================

log("PHASE 13 — Final research summary")

master_rows = []

for weighting in WEIGHTINGS:

    specifications = {

        "Gross":
            calculate_returns(weighting),

        "Fixed 1bp":
            calculate_returns(
                weighting,
                cost_bps=1
            ),

        "Fixed 2bp":
            calculate_returns(
                weighting,
                cost_bps=2
            ),

        "Quote Proxy":
            calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=2
            ),

        "Quote + 1bp Slippage":
            calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=2,
                extra_slippage_bps=1
            ),

        "Quote + 1% Borrow":
            calculate_returns(
                weighting,
                quote_model=True,
                opening_multiplier=2,
                annual_borrow_rate=0.01
            )
    }

    for model, returns in specifications.items():

        for name in [
            "LS_All_Signals",
            "LO_All_Signals"
        ]:

            r = returns[name]

            excess = r - rf

            rf_adjusted_sharpe = (
                excess.mean() /
                excess.std(ddof=1) *
                np.sqrt(252)
            )

            master_rows.append({
                "Weighting": weighting,
                "Strategy": name,
                "Cost Model": model,

                **performance(r),

                "RF-Adjusted Sharpe":
                    rf_adjusted_sharpe
            })

for name in benchmarks.columns:

    r = benchmarks[name]

    excess = r - rf

    master_rows.append({
        "Weighting": "Benchmark",
        "Strategy": name,
        "Cost Model": "Gross",
        **performance(r),

        "RF-Adjusted Sharpe": (
            excess.mean() /
            excess.std(ddof=1) *
            np.sqrt(252)
        )
    })

master = pd.DataFrame(master_rows)

save(
    master,
    "main_research_summary.csv",
    index=False
)

# ============================================================
# 27. RESEARCH METADATA
# ============================================================

metadata = {
    "start": str(START.date()),
    "end": str(END.date()),
    "trading_days": len(backtest_dates),
    "weightings": WEIGHTINGS,
    "deciles": N_DECILES,
    "minimum_signal_coverage": MIN_SIGNAL_COVERAGE,
    "minimum_holding_coverage": MIN_HOLDING_COVERAGE,
    "monthly_hac_lags": MONTHLY_HAC_LAGS,
    "daily_hac_lags": DAILY_HAC_LAGS,
    "fixed_cost_grid": COST_GRID,
    "opening_spread_multipliers": OPEN_MULTIPLIERS,
    "borrow_grid": BORROW_GRID,
    "observed_quote_coverage": float(
        good_quote.mean()
    ),
    "historical_securities": int(len(PERMNOS)),
    "portfolio_stock_months": int(len(portfolios)),
    "membership_convention": "Exclusive end date",
    "cash_interest": "Zero in trading simulations",
    "gross_long_short_exposure": 1.0
}

with (
    OUT / "research_configuration.json"
).open("w") as file:

    json.dump(
        metadata,
        file,
        indent=2
    )

# ============================================================
# 28. FINAL TERMINAL OUTPUT
# ============================================================

print("\nFOUR TUG-OF-WAR HYPOTHESES:\n")

print(
    hypothesis_table.round(4)
    .to_string(index=False)
)

print("\nMAIN PERFORMANCE RESULTS:\n")

print(
    master[
        [
            "Weighting",
            "Strategy",
            "Cost Model",
            "CAGR (%)",
            "Volatility (%)",
            "Sharpe",
            "Maximum Drawdown (%)"
        ]
    ].round(3).to_string(index=False)
)

print("\nEFFECTIVE EMPIRICAL TRADING COSTS:\n")

print(
    pd.DataFrame(cost_diagnostics)
    .round(4)
    .to_string(index=False)
)

log("RESEARCH ANALYSIS COMPLETE")

print(
    "\nOutput directory:",
    OUT
)

print("\nGenerated outputs:")

for file in sorted(OUT.iterdir()):

    if file.is_file():

        print(
            f"{file.name:55s} "
            f"{file.stat().st_size / 1024**2:8.2f} MB"
        )

print("""
IMPORTANT METHODOLOGICAL QUALIFICATIONS

1. This is an adapted replication using CRSP daily
   opening and closing prices, not TAQ VWAP prices.

2. Both weighting methods use the same historical
   constituent universe and formation signals.

3. Value weights use previous month-end market
   capitalization, with fixed daily target allocations
   throughout the holding month.

4. Descriptive replication portfolios renormalize across
   valid observations, subject to minimum coverage.

5. Trading portfolios retain unfilled allocations as cash.
   The first overnight trade of each month is skipped.

6. Closing quoted spreads are historical observations.
   Opening spreads are estimated from lagged closing
   quotes and sensitivity multipliers.

7. The quote-based cost model is an execution-cost proxy,
   not a reconstruction of realized broker fills.

8. Charges are calculated using approximate traded
   notional for session strategies. Combined sleeves
   do not net overlapping orders.

9. Borrow fees are sensitivity assumptions, not observed
   historical security-specific borrowing rates.

10. Unresolved exits are provisionally marked at zero
    and must be examined alongside stress tests.

11. Broker commissions, regulatory fees, market impact,
    taxes, fractional-share restrictions and account
    constraints are not fully modeled.

12. Zero commission over the historical sample is a
    counterfactual modern brokerage scenario.

13. Monthly holding strategies are distinct alternatives,
    not daily session strategies executed less frequently.

14. Post-publication changes are associations, not proof
    of a causal effect of academic publication.

15. No definitive retail profitability claim should be
    made without reviewing the cost and execution
    diagnostics.
""")
