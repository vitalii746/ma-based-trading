"""Run a split-universe walk-forward experiment using point-in-time FT snapshots."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd

from trend_regime_detection.daily_reference_data import (
    load_daily_reference_universe,
    materialize_daily_reference_data_source,
    read_daily_reference_universe,
    resolve_daily_reference_snapshot_data_source,
)
from trend_regime_detection.pipeline import run_backtest_pipeline
from trend_regime_detection.reporting import build_output_dir


TRAIN_SNAPSHOT_YEAR = 2005
VALIDATION_SNAPSHOT_YEAR = 2015
TOP_N = 20

FEE = 0.01
INITIAL_CASH_USD = 1_000.0
TRADE_CAPITAL_USD = 1_000.0
LEVERAGE = 10.0
LEVERAGE_VALUES = [10.0]
OPPORTUNITY_ALLOCATION_FRACTIONS = [0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
TIMEFRAMES = ["1d", "1W"]
MA_WINDOWS = [50, 100, 200]
ROLLING_THRESHOLD_PCTS = [5.0, 7.0, 10.0, 15.0]
TAX_RESIDENCE = "DE"
TAX_RATE = 0.26375
ANNUAL_ALLOWANCE_EUR = 0.0
INSTRUMENT_TYPE = "knockout_certificate"
BASELINE_ANNUAL_CAGR = 0.10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the split-universe runner."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--top-n",
        type=int,
        default=TOP_N,
        help="Number of market-cap ranked companies to keep per snapshot.",
    )
    parser.add_argument(
        "--validation-data-source",
        type=Path,
        default=None,
        help="Reuse an existing local validation snapshot before offline backfilling.",
    )
    return parser.parse_args(argv)


def _read_taxed_summary(output_dir: Path) -> pd.DataFrame:
    summary_files = sorted(output_dir.glob("taxed_capital_constrained_long_portfolio_by_strategy_*.csv"))
    if not summary_files:
        raise FileNotFoundError(f"No taxed summary CSV found in {output_dir}")
    return pd.read_csv(summary_files[-1])


def _read_buy_hold_baseline(output_dir: Path) -> tuple[float, float, float]:
    baseline_files = sorted(output_dir.glob("equal_weight_buy_hold_baseline_*.csv"))
    if not baseline_files:
        raise FileNotFoundError(f"No buy-and-hold baseline CSV found in {output_dir}")
    frame = pd.read_csv(baseline_files[-1])
    initial = float(frame["allocation_usd"].sum())
    final = float(frame["final_value_usd"].sum())
    pnl = float(frame["pnl_usd"].sum())
    return initial, final, pnl


def _read_cagr_baseline(output_dir: Path) -> pd.Series:
    baseline_files = sorted(output_dir.glob("cagr_baseline_*.csv"))
    if not baseline_files:
        raise FileNotFoundError(f"No CAGR baseline CSV found in {output_dir}")
    frame = pd.read_csv(baseline_files[-1])
    return frame.iloc[0]


def _format_currency(value: float) -> str:
    return f"${value:,.2f}"


def _format_percent(value: float) -> str:
    return f"{value:.2f}%"


def _build_validation_dataset(
    project_root: Path,
    script_generated_at: datetime,
    top_n: int,
    validation_base_source: Path | None = None,
) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """Materialize the validation archive locally and backfill missing raw files."""

    if validation_base_source is None:
        validation_base_source = resolve_daily_reference_snapshot_data_source(
            project_root,
            snapshot_year=VALIDATION_SNAPSHOT_YEAR,
        )

    universe = load_daily_reference_universe(validation_base_source).head(top_n).copy()
    if universe.empty:
        raise ValueError(f"No validation symbols found in {validation_base_source}")

    validation_symbols = universe["requested_symbol"].astype(str).tolist()
    run_dir, copied_symbols, missing_symbols = materialize_daily_reference_data_source(
        base_data_source=validation_base_source,
        requested_symbols=validation_symbols,
        output_root=project_root / "data" / "raw",
        output_name=f"historical_reference_{VALIDATION_SNAPSHOT_YEAR}_{script_generated_at:%Y%m%d_%H%M%S}",
    )
    if missing_symbols:
        raise ValueError(
            "Missing validation symbols from local archives: " + ", ".join(missing_symbols)
        )

    backfill_summary = pd.DataFrame(
        [
            {
                "requested": len(validation_symbols),
                "backfilled": len(copied_symbols),
                "missing": len(missing_symbols),
                "backfilled_symbols": ", ".join(copied_symbols),
                "missing_symbols": ", ".join(missing_symbols),
            }
        ]
    )
    return run_dir, universe, backfill_summary


def main() -> Path:
    """Run the walk-forward experiment and write a markdown recap."""

    args = parse_args()
    top_n = args.top_n
    project_root = Path(__file__).resolve().parent
    script_generated_at = datetime.now()
    outer_output_dir = build_output_dir(
        project_root / "data" / "processed",
        "point_in_time_market_cap_walkforward",
        script_generated_at,
    )
    outer_output_dir.mkdir(parents=True, exist_ok=True)

    train_data_source = resolve_daily_reference_snapshot_data_source(
        project_root,
        snapshot_year=TRAIN_SNAPSHOT_YEAR,
    )
    train_universe = load_daily_reference_universe(train_data_source).head(top_n).copy()
    if train_universe.empty:
        raise ValueError(f"No training symbols found in {train_data_source}")
    train_symbols = train_universe["requested_symbol"].astype(str).tolist()
    train_start = pd.Timestamp(train_universe["snapshot_date"].iloc[0])

    validation_data_source, validation_universe, validation_backfill_summary = _build_validation_dataset(
        project_root=project_root,
        script_generated_at=script_generated_at,
        top_n=top_n,
        validation_base_source=args.validation_data_source,
    )
    validation_symbols = load_daily_reference_universe(validation_data_source).head(top_n)
    if validation_symbols.empty:
        raise ValueError(f"No validation symbols found in {validation_data_source}")
    validation_symbol_list = validation_symbols["requested_symbol"].astype(str).tolist()
    validation_start = pd.Timestamp(validation_symbols["snapshot_date"].iloc[0])
    train_end = validation_start - pd.Timedelta(days=1)

    (outer_output_dir / f"train_top{top_n}_symbols.txt").write_text("\n".join(train_symbols) + "\n")
    (outer_output_dir / f"validation_top{top_n}_symbols.txt").write_text("\n".join(validation_symbol_list) + "\n")
    validation_universe.to_csv(outer_output_dir / "validation_universe.csv", index=False)
    validation_backfill_summary.to_csv(outer_output_dir / "validation_backfill_summary.csv", index=False)

    training_output_dir = run_backtest_pipeline(
        symbols=train_symbols,
        fee=FEE,
        initial_cash_usd=INITIAL_CASH_USD,
        timeframes=TIMEFRAMES,
        ma_windows=MA_WINDOWS,
        threshold_pcts=ROLLING_THRESHOLD_PCTS,
        start_date=train_start,
        end_date=train_end,
        leverage=LEVERAGE,
        leverage_values=LEVERAGE_VALUES,
        funding_rate_per_day=0.0,
        trade_capital_usd=TRADE_CAPITAL_USD,
        opportunity_allocation_fraction=0.10,
        opportunity_allocation_fractions=OPPORTUNITY_ALLOCATION_FRACTIONS,
        tax_residence=TAX_RESIDENCE,
        tax_rate=TAX_RATE,
        annual_allowance_eur=ANNUAL_ALLOWANCE_EUR,
        instrument_type=INSTRUMENT_TYPE,
        baseline_annual_cagr=BASELINE_ANNUAL_CAGR,
        dataset_kind="daily-reference",
        daily_reference_data_source=train_data_source,
    )
    training_summary = _read_taxed_summary(training_output_dir)
    training_best = training_summary.sort_values(
        "final_portfolio_after_tax_usd",
        ascending=False,
        ignore_index=True,
    ).iloc[0]
    training_buy_hold_initial, training_buy_hold_final, training_buy_hold_pnl = _read_buy_hold_baseline(
        training_output_dir
    )
    training_cagr = _read_cagr_baseline(training_output_dir)

    validation_output_dir = run_backtest_pipeline(
        symbols=validation_symbol_list,
        fee=FEE,
        initial_cash_usd=INITIAL_CASH_USD,
        timeframes=[str(training_best["timeframe"])],
        ma_windows=[int(training_best["ma_window"])],
        threshold_pcts=[float(training_best["threshold_pct"])],
        start_date=validation_start,
        end_date=None,
        leverage=float(training_best["leverage"]),
        leverage_values=[float(training_best["leverage"])],
        funding_rate_per_day=float(training_best["funding_rate_per_day"]),
        trade_capital_usd=TRADE_CAPITAL_USD,
        opportunity_allocation_fraction=float(training_best["allocation_fraction"]),
        opportunity_allocation_fractions=[float(training_best["allocation_fraction"])],
        tax_residence=TAX_RESIDENCE,
        tax_rate=TAX_RATE,
        annual_allowance_eur=ANNUAL_ALLOWANCE_EUR,
        instrument_type=INSTRUMENT_TYPE,
        baseline_annual_cagr=BASELINE_ANNUAL_CAGR,
        dataset_kind="daily-reference",
        daily_reference_data_source=validation_data_source,
    )
    validation_summary = _read_taxed_summary(validation_output_dir)
    validation_best = validation_summary.sort_values(
        "final_portfolio_after_tax_usd",
        ascending=False,
        ignore_index=True,
    ).iloc[0]
    validation_buy_hold_initial, validation_buy_hold_final, validation_buy_hold_pnl = _read_buy_hold_baseline(
        validation_output_dir
    )
    validation_cagr = _read_cagr_baseline(validation_output_dir)

    combined_doc = project_root / "docs" / f"point_in_time_market_cap_walkforward_{script_generated_at:%Y-%m-%d}.md"
    combined_doc.write_text(
        "\n".join(
            [
                "# Point-In-Time Market-Cap Walk-Forward Experiment",
                "",
                f"This run uses different top-{top_n} universes for training and validation.",
                "",
                "## Training Universe",
                "",
                f"- Snapshot year: {TRAIN_SNAPSHOT_YEAR}",
                f"- Snapshot date: {train_start.strftime('%Y-%m-%d')}",
                f"- Available symbols: {len(train_symbols)}",
                f"- Target top N: {top_n}",
                f"- Symbols: {', '.join(train_symbols)}",
                f"- Training data source: {train_data_source}",
                "",
                "## Validation Universe",
                "",
                f"- Snapshot year: {VALIDATION_SNAPSHOT_YEAR}",
                f"- Snapshot date: {validation_start.strftime('%Y-%m-%d')}",
                f"- Available symbols: {len(validation_symbol_list)}",
                f"- Target top N: {top_n}",
                f"- Symbols: {', '.join(validation_symbol_list)}",
                f"- Validation data source: {validation_data_source}",
                f"- Validation backfilled rows: {int(validation_backfill_summary['backfilled'].iloc[0])}",
                f"- Validation backfill missing rows: {int(validation_backfill_summary['missing'].iloc[0])}",
                "",
                "## Training Grid",
                "",
                f"- Leverage: {', '.join(f'{value:g}x' for value in LEVERAGE_VALUES)}",
                f"- Allocation fractions: {', '.join(f'{value * 100:g}%' for value in OPPORTUNITY_ALLOCATION_FRACTIONS)}",
                f"- Timeframes: {', '.join(TIMEFRAMES)}",
                f"- MA windows: {', '.join(str(value) for value in MA_WINDOWS)}",
                f"- Threshold percentages: {', '.join(f'{value:g}' for value in ROLLING_THRESHOLD_PCTS)}",
                f"- Tax model: {TAX_RESIDENCE}, rate {TAX_RATE}, annual allowance EUR {ANNUAL_ALLOWANCE_EUR}",
                "",
                "## Training Window",
                "",
                f"- Window: {train_start.strftime('%Y-%m-%d')} to {train_end.strftime('%Y-%m-%d')}",
                f"- Actual dataset end: {training_cagr['end_time']}",
                f"- Training artifact: {training_output_dir}",
                f"- Best setup: {training_best['leverage']:g}x, {training_best['allocation_fraction'] * 100:g}%, {training_best['timeframe']}, MA{int(training_best['ma_window'])}, threshold {training_best['threshold_pct']:g}%",
                f"- Final after tax: {_format_currency(float(training_best['final_portfolio_after_tax_usd']))}",
                f"- After-tax return: {_format_percent(float(training_best['total_return_after_tax_pct']))}",
                f"- Trades: {int(training_best['completed_trades'])}",
                f"- Knockout rate: {_format_percent(float(training_best['knockout_rate_pct']))}",
                f"- Buy-and-hold baseline: {_format_currency(training_buy_hold_final)}",
                f"- 10% CAGR baseline: {_format_currency(float(training_cagr['final_value_usd']))}",
                "",
                "## Validation Window",
                "",
                f"- Window: {validation_start.strftime('%Y-%m-%d')} to latest available history",
                f"- Actual dataset end: {validation_cagr['end_time']}",
                f"- Validation artifact: {validation_output_dir}",
                f"- Validation result: {_format_currency(float(validation_best['final_portfolio_after_tax_usd']))}",
                f"- Validation return: {_format_percent(float(validation_best['total_return_after_tax_pct']))}",
                f"- Trades: {int(validation_best['completed_trades'])}",
                f"- Knockout rate: {_format_percent(float(validation_best['knockout_rate_pct']))}",
                f"- Tax paid: {_format_currency(float(validation_best['total_tax_paid_usd']))}",
                f"- Buy-and-hold baseline: {_format_currency(validation_buy_hold_final)}",
                f"- 10% CAGR baseline: {_format_currency(float(validation_cagr['final_value_usd']))}",
                "",
                "## Baselines",
                "",
                f"- Training buy-and-hold PnL: {_format_currency(training_buy_hold_pnl)} on {_format_currency(training_buy_hold_initial)} initial.",
                f"- Validation buy-and-hold PnL: {_format_currency(validation_buy_hold_pnl)} on {_format_currency(validation_buy_hold_initial)} initial.",
                f"- The training and validation universes are derived from different point-in-time FT Global 500 snapshots.",
                "",
            ]
        )
        + "\n"
    )

    print(f"Training data source: {train_data_source}")
    print(f"Validation data source: {validation_data_source}")
    print(f"Training outputs written to {training_output_dir}")
    print(f"Validation outputs written to {validation_output_dir}")
    print(f"Summary doc written to {combined_doc}")
    return combined_doc


if __name__ == "__main__":
    main()
