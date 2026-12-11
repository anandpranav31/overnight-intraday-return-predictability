"""
Tug of War — US Equity Research
01_download_data.py

Downloads:
1. Historical S&P 500 membership
2. CRSP daily stock prices and returns
3. Market capitalization
4. Historical bid/ask quotes
5. Trading volume and liquidity variables
6. SPY benchmark
7. Fama-French factors and momentum

Research period: 2005–2025
Formation history: November 2004 onward
"""

from pathlib import Path
from datetime import datetime, timezone
import gzip
import json
import shutil

import numpy as np
import pandas as pd
import wrds


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "download_cache"

DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2004-11-01"
RESEARCH_START = "2005-01-01"
END_DATE = "2025-12-31"

SP500_INDEX_ID = 1000500
SPY_PERMNO = 84398

RESUME = True

REQUIRED_COLUMNS = [
    "permno",
    "ticker",
    "dlycaldt",
    "dlyopen",
    "dlyclose",
    "dlyprc",
    "dlyret",
    "dlyretx",
    "dlycap",
    "dlyprevdt",
    "dlyprcflg",
    "dlyprevprcflg",
    "dlydelflg",
    "dlyretdurflg",
    "dlybid",
    "dlyask",
    "dlyvol"
]

OPTIONAL_COLUMNS = [
    "permco",
    "cusip",
    "shrout",
    "primaryexch",
    "securitytype",
    "securitysubtype",
    "sharetype",
    "tradingstatusflg",
    "dlyhigh",
    "dlylow",
    "dlynumtrd",
    "dlyprcvol",
    "dlyprevcap",
    "dlyprevprc",
    "dlycumfacpr",
    "dlycumfacshr",
    "dlyfacprc",
    "dlyorddivamt",
    "dlynonorddivamt",
    "dlyretmissflg",
    "dlydistretflg",
    "dlycapflg",
    "dlyprevcapflg"
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def log(message):
    print("\n" + "=" * 65, flush=True)
    print(message, flush=True)
    print("=" * 65, flush=True)


def query(sql, date_cols=None):

    result = db.raw_sql(
        sql,
        date_cols=date_cols
    )

    result.columns = (
        result.columns.str.lower().str.strip()
    )

    return result


def atomic_csv(frame, path, compression=None):

    path = Path(path)

    temp = path.with_name(
        path.name + ".tmp"
    )

    frame.to_csv(
        temp,
        index=False,
        compression=compression
    )

    temp.replace(path)


def atomic_json(obj, path):

    path = Path(path)

    temp = path.with_name(
        path.name + ".tmp"
    )

    with temp.open("w") as file:
        json.dump(
            obj,
            file,
            indent=2,
            default=str
        )

    temp.replace(path)


def require_columns(frame, required, label):

    missing = set(required) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{label}: missing columns {sorted(missing)}"
        )


def check_duplicates(frame, keys, label):

    duplicates = frame.duplicated(keys).sum()

    if duplicates:
        raise ValueError(
            f"{label}: {duplicates:,} duplicate records."
        )


def qualified_name(schema, table):

    schema = schema.replace('"', '""')
    table = table.replace('"', '""')

    return f'"{schema}"."{table}"'


# ============================================================
# 3. DISCOVER AVAILABLE DATABASE TABLES
# ============================================================

def discover_catalog():

    log("Discovering accessible WRDS tables")

    # IMPORTANT:
    # No SQL percentage wildcards.
    # Avoids SQLAlchemy/psycopg2 parameter parsing errors.

    sql = """
        SELECT
            n.nspname AS schema_name,
            c.relname AS table_name,

            has_schema_privilege(
                n.oid, 'USAGE'
            ) AS schema_access,

            has_table_privilege(
                c.oid, 'SELECT'
            ) AS select_access

        FROM pg_catalog.pg_class c

        JOIN pg_catalog.pg_namespace n
            ON c.relnamespace = n.oid

        WHERE c.relkind IN ('r', 'v', 'm', 'f', 'p')

          AND (
              LOWER(LEFT(n.nspname, 4)) = 'crsp'
              OR LOWER(LEFT(n.nspname, 2)) = 'ff'
          )

          AND c.relname IN (
              'dsp500list_v2',
              'dsp500list',
              'dsf_v2',
              'stkdlysecuritydata',
              'factors_daily',
              'fivefactors_daily'
          )

        ORDER BY n.nspname, c.relname
    """

    catalog = query(sql)

    atomic_csv(
        catalog,
        DATA_DIR / "wrds_table_access.csv"
    )

    print(catalog.to_string(index=False))

    accessible = catalog.loc[
        catalog["schema_access"].eq(True) &
        catalog["select_access"].eq(True)
    ].copy()

    if accessible.empty:
        raise RuntimeError(
            "No accessible compatible WRDS tables found."
        )

    return accessible


def get_columns(schema, table):

    name = qualified_name(schema, table)

    sample = query(f"""
        SELECT *
        FROM {name}
        LIMIT 0
    """)

    return sample.columns.tolist()


def get_candidates(
    catalog,
    table_names,
    preferred_schemas
):

    candidates = catalog.loc[
        catalog["table_name"].isin(table_names)
    ].copy()

    schema_priority = {
        name: i
        for i, name in enumerate(preferred_schemas)
    }

    table_priority = {
        name: i
        for i, name in enumerate(table_names)
    }

    candidates["schema_priority"] = (
        candidates["schema_name"]
        .map(schema_priority)
        .fillna(100)
    )

    candidates["table_priority"] = (
        candidates["table_name"]
        .map(table_priority)
    )

    return candidates.sort_values([
        "table_priority",
        "schema_priority",
        "schema_name"
    ])


def find_table(
    catalog,
    table_names,
    required,
    preferred_schemas,
    label
):

    candidates = get_candidates(
        catalog,
        table_names,
        preferred_schemas
    )

    for row in candidates.itertuples(index=False):

        schema = row.schema_name
        table = row.table_name

        columns = get_columns(schema, table)

        missing = set(required) - set(columns)

        if missing:

            print(
                f"Skipping {schema}.{table}: "
                f"missing {sorted(missing)}"
            )

            continue

        print(f"{label}: {schema}.{table}")

        return schema, table, columns

    raise RuntimeError(
        f"No accessible compatible table found for {label}."
    )


# ============================================================
# 4. HISTORICAL S&P 500 MEMBERSHIP
# ============================================================

def download_membership(catalog):

    log("Downloading historical S&P 500 membership")

    candidates = get_candidates(
        catalog,
        ["dsp500list_v2", "dsp500list"],
        [
            "crsp",
            "crsp_a_indexes",
            "crsp_m_indexes",
            "crsp_q_indexes"
        ]
    )

    for row in candidates.itertuples(index=False):

        schema = row.schema_name
        table = row.table_name

        columns = get_columns(schema, table)

        name = qualified_name(schema, table)

        print(f"\nChecking {name}")

        # Support both CIZ and legacy membership formats.

        if {
            "permno",
            "mbrstartdt",
            "mbrenddt"
        }.issubset(columns):

            start_col = "mbrstartdt"
            end_col = "mbrenddt"

        elif {
            "permno",
            "start",
            "ending"
        }.issubset(columns):

            start_col = "start"
            end_col = "ending"

        else:
            print("Incompatible membership columns.")
            continue

        index_filter = (
            f"AND indno = {SP500_INDEX_ID}"
            if "indno" in columns
            else ""
        )

        # Validate membership coverage at sample end.

        check = query(f"""
            SELECT
                COUNT(DISTINCT permno) AS n

            FROM {name}

            WHERE "{start_col}" <= '{END_DATE}'

              AND (
                  "{end_col}" >= '{END_DATE}'
                  OR "{end_col}" IS NULL
              )

              {index_filter}
        """)

        n = int(check["n"].iloc[0])

        print(
            f"Members at {END_DATE}: {n}"
        )

        if not 450 <= n <= 550:

            print(
                "Skipping incomplete membership source."
            )

            continue

        membership = query(f"""
            SELECT *

            FROM {name}

            WHERE "{start_col}" <= '{END_DATE}'

              AND (
                  "{end_col}" >= '{START_DATE}'
                  OR "{end_col}" IS NULL
              )

              {index_filter}

            ORDER BY permno, "{start_col}"
        """)

        if membership.empty:
            continue

        membership = membership.rename(columns={
            start_col: "mbrstartdt",
            end_col: "mbrenddt"
        })

        if "indno" not in membership.columns:
            membership["indno"] = SP500_INDEX_ID

        membership["permno"] = (
            pd.to_numeric(
                membership["permno"],
                errors="raise"
            ).astype(int)
        )

        membership = membership.drop_duplicates()

        print(
            "Selected membership source:",
            name
        )

        print(
            "Membership records:",
            f"{len(membership):,}"
        )

        print(
            "Historical securities:",
            membership["permno"].nunique()
        )

        return membership, name

    raise RuntimeError(
        "No accessible historical S&P 500 membership "
        f"source covers {END_DATE}."
    )


# ============================================================
# 5. SPY BENCHMARK
# ============================================================

def download_spy(price_table):

    log("Downloading SPY benchmark from CRSP")

    spy = query(f"""
        SELECT
            permno,
            ticker,
            dlycaldt,
            dlyopen,
            dlyclose,
            dlyret,
            dlyretx

        FROM {price_table}

        WHERE permno = {SPY_PERMNO}

          AND dlycaldt >= '{START_DATE}'
          AND dlycaldt <= '{END_DATE}'

        ORDER BY dlycaldt
    """, date_cols=["dlycaldt"])

    if spy.empty:
        raise RuntimeError("SPY benchmark is empty.")

    check_duplicates(
        spy, ["dlycaldt"], "SPY"
    )

    tickers = set(
        spy["ticker"].dropna()
        .astype(str).str.strip()
    )

    if tickers != {"SPY"}:

        raise ValueError(
            f"Unexpected ticker history: {tickers}"
        )

    spy["dlyret"] = pd.to_numeric(
        spy["dlyret"],
        errors="coerce"
    )

    if not np.isfinite(
        spy["dlyret"]
    ).all():

        raise ValueError(
            "Missing or invalid SPY returns."
        )

    if spy["dlyret"].le(-1).any():

        raise ValueError(
            "Invalid SPY total returns."
        )

    first_date = spy["dlycaldt"].min()
    last_date = spy["dlycaldt"].max()

    if first_date > (
        pd.Timestamp(START_DATE) +
        pd.Timedelta(days=7)
    ):
        raise ValueError("SPY starts too late.")

    if last_date < (
        pd.Timestamp(END_DATE) -
        pd.Timedelta(days=3)
    ):
        raise ValueError("SPY ends too early.")

    spy = spy.rename(columns={
        "dlycaldt": "Date",
        "dlyopen": "Open",
        "dlyclose": "Close"
    })

    # Synthetic total-return wealth index.
    # Named Adj Close for compatibility with
    # the existing research script.

    spy["Adj Close"] = (
        100 * (1 + spy["dlyret"]).cumprod()
    )

    print(f"SPY observations: {len(spy):,}")
    print("First date:", first_date)
    print("Last date:", last_date)

    return spy


# ============================================================
# 6. FAMA-FRENCH FACTORS
# ============================================================

def download_factors(catalog, spy):

    log("Downloading Fama-French factors")

    ff3_required = [
        "date",
        "mktrf",
        "smb",
        "hml",
        "rf"
    ]

    ff5_required = [
        "date",
        "mktrf",
        "smb",
        "hml",
        "rmw",
        "cma",
        "rf"
    ]

    ff3_schema, ff3_table, _ = find_table(
        catalog,
        ["factors_daily"],
        ff3_required,
        ["ff", "ff_all"],
        "Daily FF3"
    )

    ff5_schema, ff5_table, _ = find_table(
        catalog,
        ["fivefactors_daily"],
        ff5_required,
        ["ff", "ff_all"],
        "Daily FF5"
    )

    name3 = qualified_name(
        ff3_schema, ff3_table
    )

    name5 = qualified_name(
        ff5_schema, ff5_table
    )

    ff3 = query(f"""
        SELECT *
        FROM {name3}
        WHERE date >= '{START_DATE}'
          AND date <= '{END_DATE}'
        ORDER BY date
    """, date_cols=["date"])

    ff5 = query(f"""
        SELECT *
        FROM {name5}
        WHERE date >= '{START_DATE}'
          AND date <= '{END_DATE}'
        ORDER BY date
    """, date_cols=["date"])

    require_columns(
        ff3, ff3_required, "FF3"
    )

    require_columns(
        ff5, ff5_required, "FF5"
    )

    check_duplicates(ff3, ["date"], "FF3")
    check_duplicates(ff5, ["date"], "FF5")

    # Find momentum automatically.

    momentum_source = None
    momentum_col = None

    for frame in [ff3, ff5]:

        for col in ["umd", "mom", "momentum"]:

            if col in frame.columns:

                if frame[col].notna().any():

                    momentum_source = frame
                    momentum_col = col
                    break

        if momentum_source is not None:
            break

    if momentum_source is None:

        raise ValueError(
            "Momentum factor not found."
        )

    # Exact benchmark-calendar validation.

    required_dates = pd.DatetimeIndex(
        spy.loc[
            spy["Date"].ge(RESEARCH_START),
            "Date"
        ]
    )

    checks = [
        (ff3, ff3_required[1:], "FF3"),
        (ff5, ff5_required[1:], "FF5"),
        (
            momentum_source,
            [momentum_col],
            "Momentum"
        )
    ]

    for frame, columns, label in checks:

        sample = (
            frame.set_index("date")
            .reindex(required_dates)[columns]
            .apply(pd.to_numeric, errors="coerce")
        )

        if not np.isfinite(
            sample.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"{label} has missing observations "
                "on the research calendar."
            )

    # Confirm decimal-return convention.
    # Do not blindly scale unexpected data.

    for frame, label in [
        (ff3, "FF3"),
        (ff5, "FF5")
    ]:

        volatility = pd.to_numeric(
            frame["mktrf"],
            errors="coerce"
        ).std()

        print(
            f"{label} raw market volatility:",
            round(volatility, 6)
        )

        if not 0.002 < volatility < 0.10:

            raise ValueError(
                f"Unexpected {label} factor units."
            )

    print("FF3 rows:", len(ff3))
    print("FF5 rows:", len(ff5))
    print("FF3 latest date:", ff3["date"].max())
    print("FF5 latest date:", ff5["date"].max())
    print("Momentum column:", momentum_col)

    return {
        "ff3": ff3,
        "ff5": ff5,
        "momentum_source": momentum_source,
        "momentum_col": momentum_col,
        "ff3_table": name3,
        "ff5_table": name5
    }


def export_factors(frame, columns, filename):

    result = frame[
        ["date"] + columns
    ].copy()

    result = result.sort_values("date")

    result["date"] = (
        pd.to_datetime(result["date"])
        .dt.strftime("%Y%m%d")
    )

    # WRDS decimals -> French CSV percentages.

    for col in columns:

        result[col] = pd.to_numeric(
            result[col],
            errors="raise"
        ) * 100

    result = result.rename(columns={
        "date": "",
        "mktrf": "Mkt-RF",
        "smb": "SMB",
        "hml": "HML",
        "rmw": "RMW",
        "cma": "CMA",
        "rf": "RF",
        "umd": "Mom",
        "mom": "Mom",
        "momentum": "Mom"
    })

    atomic_csv(
        result,
        DATA_DIR / filename
    )


# ============================================================
# 7. ANNUAL DATA VALIDATION
# ============================================================

def validate_prices(frame, year_start, year_end):

    if frame.empty:

        raise ValueError(
            "Annual CRSP download is empty."
        )

    require_columns(
        frame,
        REQUIRED_COLUMNS,
        "CRSP daily data"
    )

    check_duplicates(
        frame,
        ["permno", "dlycaldt"],
        "CRSP daily data"
    )

    dates = pd.to_datetime(
        frame["dlycaldt"]
    )

    if not dates.between(
        year_start, year_end
    ).all():

        raise ValueError(
            "Data outside requested annual range."
        )

    bid = pd.to_numeric(
        frame["dlybid"],
        errors="coerce"
    )

    ask = pd.to_numeric(
        frame["dlyask"],
        errors="coerce"
    )

    valid_quotes = (
        bid.gt(0) &
        ask.ge(bid)
    )

    spread = (
        (ask - bid) /
        ((ask + bid) / 2)
    ).where(valid_quotes)

    cap = pd.to_numeric(
        frame["dlycap"],
        errors="coerce"
    )

    volume = pd.to_numeric(
        frame["dlyvol"],
        errors="coerce"
    )

    return {
        "rows": len(frame),
        "securities": frame["permno"].nunique(),
        "first_date": str(dates.min().date()),
        "last_date": str(dates.max().date()),

        "quote_coverage":
            float(valid_quotes.mean()),

        "median_full_spread_bps":
            float(spread.median() * 10000),

        "market_cap_coverage":
            float(cap.gt(0).mean()),

        "volume_coverage":
            float(volume.gt(0).mean())
    }


# ============================================================
# 8. RESUMABLE ANNUAL DOWNLOADS
# ============================================================

def download_prices(
    price_table,
    price_columns,
    permnos,
    spy
):

    log("Downloading daily CRSP stock data")

    signature = {
        "price_table": price_table,
        "start": START_DATE,
        "end": END_DATE,
        "columns": price_columns,
        "permnos": [int(p) for p in permnos]
    }

    signature_path = (
        CACHE_DIR / "download_signature.json"
    )

    if signature_path.exists():

        with signature_path.open() as file:
            existing_signature = json.load(file)

        if existing_signature != signature:

            raise RuntimeError(
                "Existing checkpoints belong to another "
                "data specification. Rename the "
                "download_cache folder before continuing."
            )

    else:

        atomic_json(
            signature, signature_path
        )

    column_sql = ", ".join(
        f'"{col}"' for col in price_columns
    )

    permno_sql = ", ".join(
        str(int(p)) for p in permnos
    )

    annual_files = []
    quality_rows = []

    start_year = pd.Timestamp(START_DATE).year
    end_year = pd.Timestamp(END_DATE).year

    for year in range(start_year, end_year + 1):

        year_start = max(
            START_DATE,
            f"{year}-01-01"
        )

        year_end = min(
            END_DATE,
            f"{year}-12-31"
        )

        cache_file = (
            CACHE_DIR / f"crsp_{year}.csv.gz"
        )

        print(
            f"\nProcessing {year_start} to {year_end}",
            flush=True
        )

        using_cache = (
            RESUME and cache_file.exists()
        )

        if using_cache:

            print(
                "Using completed checkpoint.",
                flush=True
            )

            annual = pd.read_csv(
                cache_file,
                low_memory=False
            )

        else:

            annual = query(f"""
                SELECT {column_sql}

                FROM {price_table}

                WHERE permno IN ({permno_sql})

                  AND dlycaldt >= '{year_start}'

                  AND dlycaldt <= '{year_end}'

                ORDER BY permno, dlycaldt
            """, date_cols=[
                "dlycaldt",
                "dlyprevdt"
            ])

        statistics = validate_prices(
            annual,
            year_start,
            year_end
        )

        # Verify stock data spans the market calendar.

        expected_dates = pd.DatetimeIndex(
            spy.loc[
                spy["Date"].between(
                    year_start, year_end
                ),
                "Date"
            ]
        )

        actual_dates = pd.DatetimeIndex(
            pd.to_datetime(
                annual["dlycaldt"]
            ).unique()
        )

        missing_dates = (
            expected_dates.difference(actual_dates)
        )

        if len(missing_dates):

            raise ValueError(
                f"{year}: missing market dates "
                f"{missing_dates[:10].tolist()}"
            )

        unexpected_permnos = (
            set(annual["permno"].astype(int)) -
            set(permnos)
        )

        if unexpected_permnos:

            raise ValueError(
                "Unexpected security identifiers."
            )

        if not using_cache:

            atomic_csv(
                annual,
                cache_file,
                compression="gzip"
            )

        annual_files.append(cache_file)

        quality_rows.append({
            "year": year,
            **statistics
        })

        print(
            f"Rows: {statistics['rows']:,}"
        )

        print(
            "Valid quote coverage: "
            f"{statistics['quote_coverage']:.2%}"
        )

        print(
            "Median quoted spread: "
            f"{statistics['median_full_spread_bps']:.3f} bps"
        )

        print(
            "Market-cap coverage: "
            f"{statistics['market_cap_coverage']:.2%}"
        )

        print(
            "Cumulative rows: "
            f"{sum(x['rows'] for x in quality_rows):,}"
        )

        atomic_csv(
            pd.DataFrame(quality_rows),
            DATA_DIR / "annual_data_quality.csv"
        )

        del annual

    return annual_files, pd.DataFrame(quality_rows)


# ============================================================
# 9. CONSOLIDATE ANNUAL FILES
# ============================================================

def combine_annual_files(files):

    log("Consolidating annual CRSP files")

    final_path = (
        DATA_DIR / "crsp_daily_prices.csv.gz"
    )

    temporary_path = (
        DATA_DIR / "crsp_daily_prices.tmp.csv.gz"
    )

    expected_header = None

    with gzip.open(
        temporary_path,
        "wt",
        encoding="utf-8"
    ) as destination:

        for i, path in enumerate(files):

            with gzip.open(
                path,
                "rt",
                encoding="utf-8"
            ) as source:

                header = source.readline()

                if i == 0:

                    expected_header = header
                    destination.write(header)

                elif header != expected_header:

                    raise ValueError(
                        f"Inconsistent columns in {path.name}"
                    )

                shutil.copyfileobj(
                    source,
                    destination
                )

    temporary_path.replace(final_path)

    print(
        "Consolidated file size:",
        round(
            final_path.stat().st_size / 1024**2,
            2
        ),
        "MB"
    )


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    global db

    log("Connecting to WRDS")

    db = wrds.Connection()

    try:

        # ----------------------------------------------------
        # PREFLIGHT: VALIDATE ALL SOURCES
        # ----------------------------------------------------

        catalog = discover_catalog()

        membership, membership_table = (
            download_membership(catalog)
        )

        permnos = sorted(
            membership["permno"].unique()
        )

        price_schema, price_name, columns = (
            find_table(
                catalog,
                [
                    "dsf_v2",
                    "stkdlysecuritydata"
                ],
                REQUIRED_COLUMNS,
                [
                    "crsp",
                    "crsp_a_stock",
                    "crsp_m_stock",
                    "crsp_q_stock"
                ],
                "CRSP daily stock prices"
            )
        )

        price_table = qualified_name(
            price_schema,
            price_name
        )

        price_columns = REQUIRED_COLUMNS + [
            col
            for col in OPTIONAL_COLUMNS
            if col in columns
        ]

        print("\nSelected CRSP fields:")

        for col in price_columns:
            print(" -", col)

        # Save available schema information.

        schema = query(f"""
            SELECT
                column_name AS name,
                data_type AS type,
                is_nullable AS nullable

            FROM information_schema.columns

            WHERE table_schema = '{price_schema}'

              AND table_name = '{price_name}'

            ORDER BY ordinal_position
        """)

        # ----------------------------------------------------
        # BENCHMARK AND FACTORS
        # ----------------------------------------------------

        spy = download_spy(price_table)

        factors = download_factors(
            catalog,
            spy
        )

        # ----------------------------------------------------
        # PILOT PRICE QUERY
        # ----------------------------------------------------

        log("Testing CRSP price and bid/ask data")

        pilot = query(f"""
            SELECT
                permno,
                ticker,
                dlycaldt,
                dlyopen,
                dlyclose,
                dlycap,
                dlyret,
                dlybid,
                dlyask,
                dlyvol

            FROM {price_table}

            WHERE permno IN (
                14593,
                10107,
                84398
            )

              AND dlycaldt >= '2025-11-01'

              AND dlycaldt <= '{END_DATE}'

            ORDER BY permno, dlycaldt

            LIMIT 30
        """)

        if pilot.empty:

            raise RuntimeError(
                "CRSP pilot query returned no observations."
            )

        print(
            pilot.to_string(index=False)
        )

        print(
            "\nALL PREFLIGHT CHECKS PASSED.",
            flush=True
        )

        # ----------------------------------------------------
        # SAVE MEMBERSHIP AND BENCHMARK
        # ----------------------------------------------------

        atomic_csv(
            membership,
            DATA_DIR / "sp500_membership_raw.csv"
        )

        atomic_csv(
            schema,
            DATA_DIR / "crsp_price_schema.csv"
        )

        atomic_csv(
            spy,
            DATA_DIR / "spy_benchmark.csv"
        )

        # Preserve original factor data.

        atomic_csv(
            factors["ff3"],
            DATA_DIR / "ff3_wrds_raw.csv"
        )

        atomic_csv(
            factors["ff5"],
            DATA_DIR / "ff5_wrds_raw.csv"
        )

        # Export factors in format expected by research code.

        export_factors(
            factors["ff3"],
            ["mktrf", "smb", "hml", "rf"],
            "F-F_Research_Data_Factors_daily.csv"
        )

        export_factors(
            factors["ff5"],
            [
                "mktrf", "smb", "hml",
                "rmw", "cma", "rf"
            ],
            "F-F_Research_Data_5_Factors_2x3_daily.csv"
        )

        export_factors(
            factors["momentum_source"],
            [factors["momentum_col"]],
            "F-F_Momentum_Factor_daily.csv"
        )

        # ----------------------------------------------------
        # DOWNLOAD STOCK DATA
        # ----------------------------------------------------

        annual_files, quality = download_prices(
            price_table,
            price_columns,
            permnos,
            spy
        )

        combine_annual_files(
            annual_files
        )

        # ----------------------------------------------------
        # FINAL VALIDATION
        # ----------------------------------------------------

        log("Final data quality report")

        total_rows = int(
            quality["rows"].sum()
        )

        quote_coverage = (
            (
                quality["quote_coverage"] *
                quality["rows"]
            ).sum() / total_rows
        )

        cap_coverage = (
            (
                quality["market_cap_coverage"] *
                quality["rows"]
            ).sum() / total_rows
        )

        manifest = {

            "download_utc": (
                datetime.now(timezone.utc).isoformat()
            ),

            "data_start": START_DATE,

            "research_start": RESEARCH_START,

            "data_end": END_DATE,

            "membership_source": membership_table,

            "price_source": price_table,

            "ff3_source": factors["ff3_table"],

            "ff5_source": factors["ff5_table"],

            "momentum_column":
                factors["momentum_col"],

            "historical_securities":
                len(permnos),

            "total_daily_observations":
                total_rows,

            "overall_quote_coverage":
                float(quote_coverage),

            "overall_market_cap_coverage":
                float(cap_coverage),

            "columns":
                price_columns,

            "factor_export_units":
                "Percentage returns",

            "benchmark":
                "SPY CRSP total-return wealth index"
        }

        atomic_json(
            manifest,
            DATA_DIR / "data_manifest.json"
        )

        print(
            quality.round(4).to_string(index=False)
        )

        print(
            "\nHistorical securities:",
            f"{len(permnos):,}"
        )

        print(
            "Daily stock observations:",
            f"{total_rows:,}"
        )

        print(
            "Overall quote coverage:",
            f"{quote_coverage:.2%}"
        )

        print(
            "Overall market-cap coverage:",
            f"{cap_coverage:.2%}"
        )

        if quote_coverage < 0.80:

            print(
                "WARNING: Historical quote coverage is low. "
                "Inspect annual_data_quality.csv before "
                "using the empirical transaction-cost model."
            )

        log("DATA DOWNLOAD COMPLETE")

        for file in sorted(DATA_DIR.iterdir()):

            if file.is_file():

                size = (
                    file.stat().st_size /
                    1024**2
                )

                print(
                    f"{file.name:55s} "
                    f"{size:10.2f} MB"
                )

        print("\nData directory:")
        print(DATA_DIR)

        print("\nReady for research analysis.")

    finally:

        db.close()

        print("\nWRDS connection closed.")


if __name__ == "__main__":
    main()