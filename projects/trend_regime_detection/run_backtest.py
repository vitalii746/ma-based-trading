"""Main clickable script for the trend regime backtest."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd

from trend_regime_detection.pipeline import run_with_timing
from trend_regime_detection.data_ingestion import DEFAULT_END_DATE
from trend_regime_detection.signals import SUPPORTED_THRESHOLD_PCTS

# --- Backtest parameters (edit below) ---
START_YEAR = 2006
FEE = 0.003  # per side, fraction of allocated product capital (0.003 = 0.3%)
LEVERAGE = 5.0
LEVERAGES = [3.0, 5.0, 7.0]
FUNDING_RATE_PER_DAY = 0.0
TRADE_CAPITAL_USD = 1_000.0
INITIAL_CASH_USD = 1_000.0
OPPORTUNITY_ALLOCATION_FRACTION = 0.10
OPPORTUNITY_ALLOCATION_FRACTIONS = [0.03, 0.05, 0.10, 0.20]
TAX_RESIDENCE = "DE"
TAX_RATE = 0.26375
ANNUAL_ALLOWANCE_EUR = 0.0
INSTRUMENT_TYPE = "knockout_certificate"
BASELINE_ANNUAL_CAGR = 0.10
LARGE_CAP_2006_UNIVERSE = [
    "XOM.US",
    "GE.US",
    "MSFT.US",
    "C.US",
    "BAC.US",
    "PFE.US",
    "JNJ.US",
    "WMT.US",
    "AIG.US",
    "JPM.US",
    "IBM.US",
    "PG.US",
    "MRK.US",
    "CVX.US",
    "COP.US",
    "INTC.US",
    "CSCO.US",
    "KO.US",
    "ORCL.US",
    "VZ.US",
    "T.US",
    "HD.US",
    "WFC.US",
    "AAPL.US",
    "AMGN.US",
    "MO.US",
    "DIS.US",
    "MCD.US",
    "MMM.US",
    "BA.US",
    "CAT.US",
    "UPS.US",
    "ABT.US",
    "BMY.US",
    "SLB.US",
    "HPQ.US",
    "QCOM.US",
    "TXN.US",
    "BRK.B.US",
    "UNH.US",
]
TRAINING_RANDOM_SEED = 42
HOURLY_DATASET = "hourly"
DAILY_REFERENCE_DATASET = "daily-reference"
DAILY_REFERENCE_TIMEFRAMES = ["1d", "1W"]
SYMBOLS = [
    "AIG.US",
    "BA.US",
    "BMY.US",
    "BRK.B.US",
    "COP.US",
    "CSCO.US",
    "GE.US",
    "INTC.US",
    "JNJ.US",
    "KO.US",
    "MCD.US",
    "MSFT.US",
    "PFE.US",
    "T.US",
    "TXN.US",
    "UNH.US",
    "UPS.US",
    "VZ.US",
    "WMT.US",
    "XOM.US",
]
TIMEFRAMES = ["1h", "2h", "3h", "4h", "1d", "1W"]
MA_WINDOWS = [50, 100]
ROLLING_THRESHOLD_PCTS = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional command-line overrides for the script config."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold-pct",
        dest="threshold_pcts",
        action="append",
        type=float,
        choices=SUPPORTED_THRESHOLD_PCTS,
        help=(
            "Rolling-base threshold percentage to run. "
            "Repeat for multiple values. Defaults to ROLLING_THRESHOLD_PCTS."
        ),
    )
    parser.add_argument(
        "--start-date",
        default=f"{START_YEAR}-01-01",
        help="Start date for the run in YYYY-MM-DD format. Defaults to the configured start year.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help=(
            "End date for the run in YYYY-MM-DD format. "
            "Defaults to the hourly dataset end for hourly runs or latest available history for daily-reference runs."
        ),
    )
    parser.add_argument(
        "--dataset",
        default=HOURLY_DATASET,
        choices=[HOURLY_DATASET, DAILY_REFERENCE_DATASET],
        help="Dataset family to use. Defaults to the hourly dataset.",
    )
    parser.add_argument(
        "--symbol",
        dest="symbols",
        action="append",
        help="Symbol to run. Repeat for multiple values. Defaults to SYMBOLS.",
    )
    parser.add_argument(
        "--leverage",
        dest="leverages",
        action="append",
        type=float,
        help="Leverage to run. Repeat for multiple values. Defaults to LEVERAGES.",
    )
    parser.add_argument(
        "--allocation-fraction",
        dest="allocation_fractions",
        action="append",
        type=float,
        help=(
            "Fraction of available cash to allocate per opportunity. "
            "Repeat for multiple values. Defaults to OPPORTUNITY_ALLOCATION_FRACTIONS."
        ),
    )
    parser.add_argument(
        "--timeframe",
        dest="timeframes",
        action="append",
        choices=TIMEFRAMES,
        help="Timeframe to run. Repeat for multiple values. Defaults to TIMEFRAMES.",
    )
    parser.add_argument(
        "--ma-window",
        dest="ma_windows",
        action="append",
        type=int,
        choices=MA_WINDOWS,
        help="Moving-average window to run. Repeat for multiple values. Defaults to MA_WINDOWS.",
    )
    parser.add_argument(
        "--tax-residence",
        default=TAX_RESIDENCE,
        help="Tax residence label for the add-on tax simulation. Defaults to TAX_RESIDENCE.",
    )
    parser.add_argument(
        "--tax-rate",
        type=float,
        default=TAX_RATE,
        help="Tax rate for realized annual taxable profit. Defaults to TAX_RATE.",
    )
    parser.add_argument(
        "--annual-allowance-eur",
        type=float,
        default=ANNUAL_ALLOWANCE_EUR,
        help="Annual allowance before tax is applied. Defaults to ANNUAL_ALLOWANCE_EUR.",
    )
    parser.add_argument(
        "--instrument-type",
        default=INSTRUMENT_TYPE,
        choices=["stock", "derivative", "fund", "knockout_certificate"],
        help="Instrument label for tax output metadata. Defaults to INSTRUMENT_TYPE.",
    )
    parser.add_argument(
        "--baseline-annual-cagr",
        type=float,
        default=BASELINE_ANNUAL_CAGR,
        help="Annual CAGR for the compound-growth baseline. Defaults to BASELINE_ANNUAL_CAGR.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Run the configured rolling-window threshold backtest."""

    args = parse_args(argv)
    dataset_kind = args.dataset
    threshold_pcts = (
        ROLLING_THRESHOLD_PCTS if args.threshold_pcts is None else args.threshold_pcts
    )
    if args.symbols is None:
        symbols = None if dataset_kind == DAILY_REFERENCE_DATASET else SYMBOLS
    else:
        symbols = args.symbols
    leverages = LEVERAGES if args.leverages is None else args.leverages
    allocation_fractions = (
        OPPORTUNITY_ALLOCATION_FRACTIONS
        if args.allocation_fractions is None
        else args.allocation_fractions
    )
    if args.timeframes is None:
        timeframes = DAILY_REFERENCE_TIMEFRAMES if dataset_kind == DAILY_REFERENCE_DATASET else TIMEFRAMES
    else:
        timeframes = args.timeframes
    if dataset_kind == DAILY_REFERENCE_DATASET:
        unsupported_timeframes = [timeframe for timeframe in timeframes if timeframe not in DAILY_REFERENCE_TIMEFRAMES]
        if unsupported_timeframes:
            raise ValueError(
                "Daily reference runs only support 1d and 1W timeframes: "
                + ", ".join(unsupported_timeframes)
            )
    ma_windows = MA_WINDOWS if args.ma_windows is None else args.ma_windows
    start_date = pd.Timestamp(args.start_date)
    end_date = pd.Timestamp(args.end_date) if args.end_date is not None else None
    if end_date is None and dataset_kind == HOURLY_DATASET:
        end_date = DEFAULT_END_DATE

    return run_with_timing(
        symbols=symbols,
        fee=FEE,
        initial_cash_usd=INITIAL_CASH_USD,
        timeframes=timeframes,
        ma_windows=ma_windows,
        threshold_pcts=threshold_pcts,
        start_date=start_date,
        end_date=end_date,
        leverage=LEVERAGE,
        leverage_values=leverages,
        funding_rate_per_day=FUNDING_RATE_PER_DAY,
        trade_capital_usd=TRADE_CAPITAL_USD,
        opportunity_allocation_fraction=OPPORTUNITY_ALLOCATION_FRACTION,
        opportunity_allocation_fractions=allocation_fractions,
        tax_residence=args.tax_residence,
        tax_rate=args.tax_rate,
        annual_allowance_eur=args.annual_allowance_eur,
        instrument_type=args.instrument_type,
        baseline_annual_cagr=args.baseline_annual_cagr,
        dataset_kind=dataset_kind,
    )


if __name__ == "__main__":
    main()
