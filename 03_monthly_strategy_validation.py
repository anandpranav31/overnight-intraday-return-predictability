"""
03_monthly_strategy_validation.py

Tug-of-War US Equity Research
Author: Pranav Anand

Purpose:
    1. Validate monthly strategy performance
    2. Construct monthly factor returns
    3. Estimate CAPM, FF3, Carhart4, FF5 and FF6 alpha
    4. Apply Newey-West inference
    5. Correct for multiple hypothesis testing
    6. Examine subperiod performance
    7. Estimate rolling alpha
    8. Produce publication-oriented research tables

Existing returns are validated statistically, not independently
reconstructed at the security or transaction level.
"""

from pathlib import Path
import warnings
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data"
RESULTS = ROOT / "results_research"
OUT = ROOT / "results_monthly_validation"

OUT.mkdir(parents=True, exist_ok=True)

NW_LAGS = 3
ROLLING_WINDOW = 60

PERIODS = {
    "Full Sample": ("2005-01", "2025-12"),
    "Modern Market": ("2019-10", "2025-12"),
    "Recent Market": ("2022-01", "2025-12"),
    "Pandemic": ("2020-01", "2021-12"),
    "Pre-2015": ("2005-01", "2014-12"),
    "2015-2019": ("2015-01", "2019-12"),
}

MODELS = {
    "CAPM": ["Mkt_RF"],
    "FF3": ["Mkt_RF", "SMB3", "HML"],
    "Carhart4": ["Mkt_RF", "SMB3", "HML", "Mom"],
    "FF5": ["Mkt_RF", "SMB5", "HML", "RMW", "CMA"],
    "FF6": ["Mkt_RF", "SMB5", "HML", "RMW", "CMA", "Mom"],
}


def banner(message):
    print("\n" + "=" * 72)
    print(message)
    print("=" * 72)


# ============================================================
# 2. LOAD FAMA-FRENCH DAILY FACTORS
# ============================================================

def load_daily_factors(path):

    if not path.exists():
        raise FileNotFoundError(path)

    header = None
    observations = []

    with open(path, "r", encoding="utf-8-sig",
              errors="replace") as file:

        lines = file.readlines()

    for line in lines:

        fields = [x.strip() for x in line.strip().split(",")]

        if not fields:
            continue

        first = fields[0]

        is_date = bool(
            re.fullmatch(r"\d{8}", first)
            or re.fullmatch(r"\d{4}-\d{2}-\d{2}", first)
        )

        if is_date:

            if header is None:
                raise ValueError(
                    f"No factor header identified in {path.name}"
                )

            if len(fields) == len(header):
                observations.append(fields)

        elif not observations:

            normalized = [
                x.lower().replace("-", "_").replace(" ", "")
                for x in fields
            ]

            if any(
                x in {"mkt_rf", "mktrf", "mom", "umd"}
                for x in normalized
            ):
                header = fields.copy()
                header[0] = "date"

        elif observations:
            break

    if not observations:
        raise ValueError(f"No daily observations: {path.name}")

    df = pd.DataFrame(observations, columns=header)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    rename = {}

    for col in df.columns:

        norm = col.strip().lower().replace(
            "-", "_"
        ).replace(" ", "")

        mapping = {
            "mkt_rf": "Mkt_RF",
            "mktrf": "Mkt_RF",
            "smb": "SMB",
            "hml": "HML",
            "rf": "RF",
            "rmw": "RMW",
            "cma": "CMA",
            "mom": "Mom",
            "umd": "Mom",
        }

        if norm in mapping:
            rename[col] = mapping[norm]

    df = df.rename(columns=rename)
    df = df.dropna(subset=["date"])
    df = df.set_index("date").sort_index()

    for col in df.columns:

        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

        df[col] = df[col].replace(
            [-99.99, -999, -999.0, -999.99],
            np.nan
        )

        # Existing download script writes factors in percentage units.
        df[col] = df[col] / 100.0

    if df.index.duplicated().any():
        raise ValueError(f"Duplicate factor dates: {path.name}")

    print(
        f"{path.name}: {len(df):,} rows, "
        f"{df.index.min().date()} to {df.index.max().date()}"
    )

    return df


def compound_monthly(series):

    return series.groupby(
        series.index.to_period("M")
    ).apply(
        lambda x: (1 + x).prod() - 1
        if x.notna().all() else np.nan
    )


def construct_factors():

    ff3 = load_daily_factors(
        DATA / "F-F_Research_Data_Factors_daily.csv"
    )

    ff5 = load_daily_factors(
        DATA / "F-F_Research_Data_5_Factors_2x3_daily.csv"
    )

    mom = load_daily_factors(
        DATA / "F-F_Momentum_Factor_daily.csv"
    )

    if not {"Mkt_RF", "RF", "SMB", "HML"}.issubset(ff3):
        raise ValueError("FF3 factor columns incomplete.")

    if not {"SMB", "HML", "RMW", "CMA"}.issubset(ff5):
        raise ValueError("FF5 factor columns incomplete.")

    if "Mom" not in mom:
        raise ValueError("Momentum factor missing.")

    rf = compound_monthly(ff3["RF"])

    market_daily = ff3["Mkt_RF"] + ff3["RF"]
    market_monthly = compound_monthly(market_daily)

    # For long-short factors, compounding the daily factor
    # series represents a synthetic daily-rebalanced factor.
    # Official monthly factors should be used in the final paper.

    monthly = pd.DataFrame({
        "RF": rf,
        "Market": market_monthly,
        "Mkt_RF": market_monthly - rf,
        "SMB3": compound_monthly(ff3["SMB"]),
        "SMB5": compound_monthly(ff5["SMB"]),
        "HML": compound_monthly(ff3["HML"]),
        "RMW": compound_monthly(ff5["RMW"]),
        "CMA": compound_monthly(ff5["CMA"]),
        "Mom": compound_monthly(mom["Mom"]),
    })

    monthly = monthly.dropna()

    monthly.to_csv(OUT / "monthly_factors.csv")

    return monthly


# ============================================================
# 3. LOAD MONTHLY STRATEGY RETURNS
# ============================================================

def load_strategies():

    portfolios = {}

    for weighting in ["EW", "VW"]:

        for cost in ["Gross", "Quote_Proxy"]:

            path = RESULTS / (
                f"monthly_returns_{weighting}_{cost}.csv"
            )

            if not path.exists():
                raise FileNotFoundError(path)

            df = pd.read_csv(path)

            df["holding_month"] = pd.PeriodIndex(
                df["holding_month"], freq="M"
            )

            df = df.set_index("holding_month").sort_index()

            if df.index.duplicated().any():
                raise ValueError(f"Duplicate months: {path.name}")

            for col in df.columns:

                returns = pd.to_numeric(
                    df[col], errors="coerce"
                )

                if (returns.dropna() <= -1).any():
                    raise ValueError(
                        f"Return <= -100%: {path.name}, {col}"
                    )

                portfolios[(weighting, cost, col)] = returns

            print(f"{path.name}: {len(df)} monthly observations")

    return portfolios


# ============================================================
# 4. PERFORMANCE METRICS
# ============================================================

def performance(returns, rf):

    df = pd.concat(
        [returns.rename("ret"), rf.rename("rf")],
        axis=1
    ).dropna()

    r = df["ret"]
    excess = r - df["rf"]

    if len(r) < 12:
        return {}

    wealth = (1 + r).cumprod()

    # Include initial wealth of 1 in drawdown calculation.
    initial = pd.Series(
        [1.0],
        index=[r.index[0] - 1]
    )

    wealth_with_initial = pd.concat([initial, wealth])

    peaks = wealth_with_initial.cummax()
    drawdown = wealth_with_initial / peaks - 1

    cagr = wealth.iloc[-1] ** (12 / len(r)) - 1

    vol = r.std(ddof=1) * np.sqrt(12)

    sharpe = (
        excess.mean() / excess.std(ddof=1) * np.sqrt(12)
        if excess.std(ddof=1) > 0 else np.nan
    )

    return {
        "N": len(r),
        "CAGR (%)": 100 * cagr,
        "Annual Mean (%)": 1200 * r.mean(),
        "Annual Volatility (%)": 100 * vol,
        "Sharpe": sharpe,
        "Maximum Drawdown (%)": 100 * drawdown.min(),
        "Final Wealth": wealth.iloc[-1],
        "Positive Months (%)": 100 * (r > 0).mean(),
    }


# ============================================================
# 5. NEWEY-WEST STATISTICAL TEST
# ============================================================

def nw_mean_test(series):

    r = series.dropna()

    if len(r) < 12:
        return {}

    X = np.ones((len(r), 1))

    fit = sm.OLS(r.to_numpy(), X).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": NW_LAGS,
            "use_correction": True,
        },
        use_t=True
    )

    ci = np.asarray(fit.conf_int())[0]

    return {
        "N": len(r),
        "Annualized Mean (%)": 1200 * r.mean(),
        "NW t-stat": float(fit.tvalues[0]),
        "NW p-value": float(fit.pvalues[0]),
        "CI Lower (%)": 1200 * ci[0],
        "CI Upper (%)": 1200 * ci[1],
    }


# ============================================================
# 6. FACTOR REGRESSIONS
# ============================================================

def factor_regression(returns, factors, model,
                      convention="Fully Funded"):

    cols = MODELS[model]

    df = pd.concat(
        [
            returns.rename("Strategy"),
            factors[cols + ["RF"]]
        ],
        axis=1
    ).dropna()

    if len(df) < max(24, 4 * (len(cols) + 1)):
        return {}

    if convention == "Fully Funded":
        y = df["Strategy"] - df["RF"]

    elif convention == "Excess Return Overlay":
        y = df["Strategy"]

    else:
        raise ValueError("Unknown return convention.")

    X = sm.add_constant(
        df[cols], has_constant="add"
    )

    fit = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": NW_LAGS,
            "use_correction": True,
        },
        use_t=True
    )

    ci = fit.conf_int().loc["const"]

    out = {
        "N": len(df),
        "Annual Alpha (%)": 1200 * fit.params["const"],
        "Alpha t-stat": fit.tvalues["const"],
        "Alpha p-value": fit.pvalues["const"],
        "CI Lower (%)": 1200 * ci.iloc[0],
        "CI Upper (%)": 1200 * ci.iloc[1],
        "R2": fit.rsquared,
        "Adjusted R2": fit.rsquared_adj,
    }

    for col in cols:
        out[f"Beta_{col}"] = fit.params[col]

    return out


# ============================================================
# 7. MULTIPLE TESTING
# ============================================================

def adjust_pvalues(df, p_column, groups):

    df = df.copy()

    df["Holm Adjusted p"] = np.nan
    df["BH Adjusted p"] = np.nan

    for _, group in df.groupby(groups, dropna=False):

        idx = group.index
        valid_idx = group[
            group[p_column].notna()
        ].index

        if len(valid_idx) == 0:
            continue

        pvals = df.loc[valid_idx, p_column]

        df.loc[valid_idx, "Holm Adjusted p"] = (
            multipletests(pvals, method="holm")[1]
        )

        df.loc[valid_idx, "BH Adjusted p"] = (
            multipletests(pvals, method="fdr_bh")[1]
        )

    return df


# ============================================================
# 8. SUBPERIOD HELPER
# ============================================================

def slice_period(series, start, end):

    return series.loc[
        (series.index >= pd.Period(start, freq="M"))
        & (series.index <= pd.Period(end, freq="M"))
    ]


# ============================================================
# 9. MAIN EMPIRICAL ANALYSIS
# ============================================================

def analyze(portfolios, factors):

    perf_rows = []
    reg_rows = []
    bench_rows = []

    for (weighting, cost, strategy), returns in portfolios.items():

        is_ls = "_LS_" in strategy

        for period, (start, end) in PERIODS.items():

            r = slice_period(returns, start, end)
            f = slice_period(factors, start, end)

            meta = {
                "Weighting": weighting,
                "Cost Model": cost,
                "Strategy": strategy,
                "Period": period,
            }

            # Base convention:
            # Reported strategy returns treated as funded
            # portfolio returns, subject to accounting audit.

            metrics = performance(r, f["RF"])

            if metrics:
                perf_rows.append({
                    **meta,
                    **metrics
                })

            benchmark_tests = {
                "Cash": f["RF"],
                "Market": f["Market"],
            }

            for benchmark, benchmark_returns in benchmark_tests.items():

                relative = (
                    r - benchmark_returns
                ).dropna()

                result = nw_mean_test(relative)

                if result:
                    bench_rows.append({
                        **meta,
                        "Benchmark": benchmark,
                        **result
                    })

            conventions = ["Fully Funded"]

            if is_ls:
                conventions.append("Excess Return Overlay")

            for convention in conventions:

                for model in MODELS:

                    result = factor_regression(
                        r, f, model, convention
                    )

                    if result:
                        reg_rows.append({
                            **meta,
                            "Model": model,
                            "Convention": convention,
                            **result
                        })

    perf = pd.DataFrame(perf_rows)
    regs = pd.DataFrame(reg_rows)
    bench = pd.DataFrame(bench_rows)

    # Within each period, cost model, factor model and
    # financing convention, correct across all strategies
    # and both weighting methods.

    regs = adjust_pvalues(
        regs,
        "Alpha p-value",
        ["Period", "Cost Model", "Model", "Convention"]
    )

    bench = adjust_pvalues(
        bench,
        "NW p-value",
        ["Period", "Cost Model", "Benchmark"]
    )

    perf.to_csv(
        OUT / "monthly_performance.csv", index=False
    )

    regs.to_csv(
        OUT / "monthly_factor_regressions.csv", index=False
    )

    bench.to_csv(
        OUT / "monthly_benchmark_tests.csv", index=False
    )

    return perf, regs, bench


# ============================================================
# 10. EW-VW PAIRED COMPARISONS
# ============================================================

def compare_weighting(portfolios):

    rows = []

    for (weighting, cost, strategy), ew in portfolios.items():

        if weighting != "EW":
            continue

        vw = portfolios.get(("VW", cost, strategy))

        if vw is None:
            continue

        for period, (start, end) in PERIODS.items():

            difference = slice_period(
                vw - ew, start, end
            )

            result = nw_mean_test(difference)

            if result:
                rows.append({
                    "Cost Model": cost,
                    "Strategy": strategy,
                    "Period": period,
                    **result
                })

    df = pd.DataFrame(rows)

    df = adjust_pvalues(
        df,
        "NW p-value",
        ["Cost Model", "Period"]
    )

    df.to_csv(
        OUT / "monthly_EW_VW_tests.csv",
        index=False
    )

    return df


# ============================================================
# 11. COST VALIDATION
# ============================================================

def validate_costs(portfolios):

    rows = []

    for (weighting, cost, strategy), gross in portfolios.items():

        if cost != "Gross":
            continue

        net = portfolios.get(
            (weighting, "Quote_Proxy", strategy)
        )

        if net is None:
            continue

        drag = (gross - net).dropna()

        rows.append({
            "Weighting": weighting,
            "Strategy": strategy,
            "N": len(drag),
            "Mean Monthly Cost (bps)": 10000 * drag.mean(),
            "Annualized Arithmetic Cost (%)": 1200 * drag.mean(),
            "Months With Negative Cost": int(
                (drag < -1e-10).sum()
            ),
            "Maximum Monthly Cost (bps)": 10000 * drag.max(),
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "monthly_cost_validation.csv",
        index=False
    )

    return df


# ============================================================
# 12. ROLLING FACTOR ALPHA
# ============================================================

def rolling_alpha(portfolios, factors):

    rows = []

    for (weighting, cost, strategy), returns in portfolios.items():

        if cost != "Quote_Proxy":
            continue

        if "_LO_" not in strategy:
            continue

        returns = returns.dropna().sort_index()

        for end in range(ROLLING_WINDOW, len(returns) + 1):

            window = returns.iloc[
                end - ROLLING_WINDOW:end
            ]

            result = factor_regression(
                window,
                factors,
                "FF6",
                "Fully Funded"
            )

            if result:
                rows.append({
                    "Weighting": weighting,
                    "Strategy": strategy,
                    "Window End": str(window.index[-1]),
                    **result
                })

    rolling = pd.DataFrame(rows)

    rolling.to_csv(
        OUT / "rolling_monthly_alpha.csv",
        index=False
    )

    return rolling


# ============================================================
# 13. FIGURES
# ============================================================

def make_figures(portfolios, factors, rolling):

    plt.style.use("default")

    # Cumulative net wealth, VW long-only portfolios.

    fig, ax = plt.subplots(figsize=(12, 6))

    for strategy in [
        "Monthly_LO_on",
        "Monthly_LO_id",
        "Monthly_LO_Combined"
    ]:

        r = portfolios[
            ("VW", "Quote_Proxy", strategy)
        ].dropna()

        wealth = (1 + r).cumprod()

        ax.plot(
            wealth.index.to_timestamp(),
            wealth,
            label=strategy,
            linewidth=1.7
        )

    market = slice_period(
        factors["Market"],
        "2005-01",
        "2025-12"
    )

    ax.plot(
        market.index.to_timestamp(),
        (1 + market).cumprod(),
        label="Fama-French Market",
        color="black",
        linestyle="--"
    )

    ax.set_title(
        "Value-Weighted Monthly Strategies: Net Wealth"
    )
    ax.set_ylabel("Growth of $1")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()

    fig.savefig(
        OUT / "01_monthly_net_wealth.png",
        dpi=200
    )

    plt.close(fig)

    # Rolling 60-month six-factor alpha.

    if not rolling.empty:

        fig, ax = plt.subplots(figsize=(12, 6))

        subset = rolling[
            rolling["Weighting"] == "VW"
        ]

        for strategy, group in subset.groupby("Strategy"):

            ax.plot(
                pd.to_datetime(group["Window End"]),
                group["Annual Alpha (%)"],
                label=strategy
            )

        ax.axhline(0, color="black", linewidth=1)

        ax.set_title(
            "Rolling 60-Month Net Six-Factor Alpha"
        )
        ax.set_ylabel("Annualized arithmetic alpha (%)")
        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            OUT / "02_rolling_monthly_alpha.png",
            dpi=200
        )

        plt.close(fig)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

def print_summary(perf, regs, bench, costs):

    banner("NET MONTHLY PERFORMANCE")

    selected = perf[
        (perf["Cost Model"] == "Quote_Proxy")
        & perf["Strategy"].str.contains("_LO_")
        & perf["Period"].isin([
            "Full Sample",
            "Modern Market",
            "Recent Market"
        ])
    ]

    print(
        selected[[
            "Weighting",
            "Strategy",
            "Period",
            "CAGR (%)",
            "Sharpe",
            "Maximum Drawdown (%)"
        ]].round(3).to_string(index=False)
    )

    banner("NET MONTHLY SIX-FACTOR ALPHA")

    selected = regs[
        (regs["Cost Model"] == "Quote_Proxy")
        & (regs["Model"] == "FF6")
        & (regs["Convention"] == "Fully Funded")
        & regs["Strategy"].str.contains("_LO_")
        & regs["Period"].isin([
            "Full Sample",
            "Modern Market",
            "Recent Market"
        ])
    ]

    print(
        selected[[
            "Weighting",
            "Strategy",
            "Period",
            "Annual Alpha (%)",
            "Alpha t-stat",
            "Alpha p-value",
            "Holm Adjusted p",
            "BH Adjusted p",
            "Beta_Mkt_RF",
            "R2"
        ]].round(4).to_string(index=False)
    )

    banner("NET MARKET-RELATIVE PERFORMANCE")

    selected = bench[
        (bench["Cost Model"] == "Quote_Proxy")
        & (bench["Benchmark"] == "Market")
        & bench["Strategy"].str.contains("_LO_")
        & bench["Period"].isin([
            "Full Sample",
            "Recent Market"
        ])
    ]

    print(
        selected[[
            "Weighting",
            "Strategy",
            "Period",
            "Annualized Mean (%)",
            "NW t-stat",
            "NW p-value",
            "Holm Adjusted p"
        ]].round(4).to_string(index=False)
    )

    banner("MONTHLY COST VALIDATION")

    print(costs.round(4).to_string(index=False))

    banner("MONTHLY VALIDATION COMPLETE")

    print(f"Results directory: {OUT}")

    print("\nGenerated files:")

    for path in sorted(OUT.iterdir()):
        print(path.name)

    print("\nMETHODOLOGICAL QUALIFICATIONS:")

    notes = [
        "The monthly returns are imported from Script 02.",
        "Portfolio construction is not independently audited here.",
        "Factors are aggregated from daily factor series.",
        "Official monthly factors remain preferable for publication.",
        "Market comparison uses the Fama-French market portfolio, not SPY.",
        "Long-short accounting conventions are reported separately.",
        "Newey-West lag length is fixed at three months.",
        "Multiple-testing corrections apply within defined test families.",
        "Recent-market results are retrospective, not prospective.",
        "Opening spreads and realized brokerage fills remain unobserved.",
        "Net profitability does not necessarily imply independent alpha.",
    ]

    for i, note in enumerate(notes, 1):
        print(f"{i}. {note}")


# ============================================================
# 15. EXECUTION
# ============================================================

def main():

    banner("PHASE 1 — Constructing monthly risk factors")
    factors = construct_factors()

    banner("PHASE 2 — Loading monthly portfolio returns")
    portfolios = load_strategies()

    banner("PHASE 3 — Performance and factor regressions")
    perf, regs, bench = analyze(portfolios, factors)

    banner("PHASE 4 — Equal versus value weighting")
    compare_weighting(portfolios)

    banner("PHASE 5 — Transaction cost validation")
    costs = validate_costs(portfolios)

    banner("PHASE 6 — Rolling factor alpha")
    rolling = rolling_alpha(portfolios, factors)

    banner("PHASE 7 — Research figures")
    make_figures(portfolios, factors, rolling)

    print_summary(perf, regs, bench, costs)


if __name__ == "__main__":
    main()