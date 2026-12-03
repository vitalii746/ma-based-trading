"""Run the market-cap-ranked walk-forward experiment for the trend strategy."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd

from trend_regime_detection.data_ingestion import DEFAULT_END_DATE, list_symbols, resolve_data_source
from trend_regime_detection.market_cap_universe import (
    MARKET_CAP_RANKING_URL,
    build_market_cap_universe,
    fetch_market_cap_ranking,
    normalize_market_cap_symbol,
)
from trend_regime_detection.pipeline import run_backtest_pipeline
from trend_regime_detection.reporting import build_output_dir


TRAIN_START = pd.Timestamp("2006-01-01 00:00:00")
TRAIN_END = pd.Timestamp("2014-12-31 23:59:59")
VALIDATION_START = pd.Timestamp("2015-01-01 00:00:00")

FEE = 0.01
INITIAL_CASH_USD = 1_000.0
TRADE_CAPITAL_USD = 1_000.0
LEVERAGE = 10.0
LEVERAGE_VALUES = [10.0]
OPPORTUNITY_ALLOCATION_FRACTIONS = [0.05, 0.07, 0.10, 0.15, 0.20]
TIMEFRAMES = ["4h", "1d", "1W"]
MA_WINDOWS = [50, 100]
ROLLING_THRESHOLD_PCTS = [5.0, 10.0, 15.0]
TAX_RESIDENCE = "DE"
TAX_RATE = 0.26375
ANNUAL_ALLOWANCE_EUR = 0.0
INSTRUMENT_TYPE = "knockout_certificate"
BASELINE_ANNUAL_CAGR = 0.10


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


def main() -> Path:
    """Run the market-cap walk-forward experiment and write a markdown recap."""

    project_root = Path(__file__).resolve().parent
    data_source = resolve_data_source(project_root)
    script_generated_at = datetime.now()
    outer_output_dir = build_output_dir(
        project_root / "data" / "processed",
        "market_cap_walkforward",
        script_generated_at,
    )
    outer_output_dir.mkdir(parents=True, exist_ok=True)

    all_symbols = list_symbols(data_source, timeframe_code="H1")
    required_company_codes = {
        normalize_market_cap_symbol(symbol) for symbol in all_symbols
    }
    ranking_source = fetch_market_cap_ranking(required_company_codes=required_company_codes)
    symbol_ranking = build_market_cap_universe(all_symbols, ranking_source)
    symbol_ranking.to_csv(outer_output_dir / "symbol_market_cap_ranking.csv", index=False)
    ranking_source.to_csv(outer_output_dir / "market_cap_source_ranking.csv", index=False)

    selected_symbols = (
        symbol_ranking.sort_values(["market_cap_rank", "symbol"], ascending=[True, True])
        .head(250)["symbol"]
        .tolist()
    )
    unresolved_symbols = (
        symbol_ranking.loc[
            symbol_ranking["market_cap_source_status"] == "missing", "symbol"
        ]
        .tolist()
    )
    selected_symbols_path = outer_output_dir / "top_250_symbols.txt"
    selected_symbols_path.write_text("\n".join(selected_symbols) + "\n")

    training_output_dir = run_backtest_pipeline(
        symbols=selected_symbols,
        fee=FEE,
        initial_cash_usd=INITIAL_CASH_USD,
        timeframes=TIMEFRAMES,
        ma_windows=MA_WINDOWS,
        threshold_pcts=ROLLING_THRESHOLD_PCTS,
        start_date=TRAIN_START,
        end_date=TRAIN_END,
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
        symbols=selected_symbols,
        fee=FEE,
        initial_cash_usd=INITIAL_CASH_USD,
        timeframes=[str(training_best["timeframe"])],
        ma_windows=[int(training_best["ma_window"])],
        threshold_pcts=[float(training_best["threshold_pct"])],
        start_date=VALIDATION_START,
        end_date=DEFAULT_END_DATE,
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

    combined_doc = project_root / "docs" / f"market_cap_walkforward_{script_generated_at:%Y-%m-%d}.md"
    combined_doc.write_text(
        "\n".join(
            [
                "# Market-Cap Ranked Walk-Forward Experiment",
                "",
                "This document captures the current walk-forward experiment that uses",
                "the top 250 symbols by market cap from the 519-symbol research",
                "universe.",
                "",
                "## Universe",
                "",
                f"- Source ranking page: {MARKET_CAP_RANKING_URL}",
                f"- Available symbols: {len(all_symbols)}",
                f"- Selected symbols: {len(selected_symbols)}",
                f"- Unresolved current market-cap rows: {len(unresolved_symbols)}",
                f"- Ranking artifact: {outer_output_dir / 'symbol_market_cap_ranking.csv'}",
                f"- Global source artifact: {outer_output_dir / 'market_cap_source_ranking.csv'}",
                "",
                "Unresolved symbols in the current ranking source:",
                "",
                ", ".join(unresolved_symbols),
                "",
                "## Training Window",
                "",
                f"- Window: {TRAIN_START.strftime('%Y-%m-%d')} to {TRAIN_END.strftime('%Y-%m-%d')}",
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
                f"- Window: {VALIDATION_START.strftime('%Y-%m-%d')} to {DEFAULT_END_DATE.strftime('%Y-%m-%d')}",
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
                f"- The CAGR baseline is the standard 10% compound-growth reference.",
                "",
            ]
        )
        + "\n"
    )

    print(f"Universe ranking saved to {outer_output_dir}")
    print(f"Training outputs written to {training_output_dir}")
    print(f"Validation outputs written to {validation_output_dir}")
    print(f"Summary doc written to {combined_doc}")
    return combined_doc


if __name__ == "__main__":
    main()
