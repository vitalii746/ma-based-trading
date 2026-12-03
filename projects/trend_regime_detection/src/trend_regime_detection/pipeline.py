"""Run moving-average trend backtests from explicit script parameters."""

from datetime import datetime
from pathlib import Path
import time

import pandas as pd

from trend_regime_detection.baseline import (
    build_cagr_baseline,
    build_equal_weight_buy_hold_baseline,
)
from trend_regime_detection.backtest import (
    run_symbol_backtests,
    run_symbol_long_trade_analysis,
    simulate_ma_strategy,
)
from trend_regime_detection.data_ingestion import (
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    DIRECT_TIMEFRAMES,
    list_symbols,
    load_timeframe_data,
    resolve_data_source,
)
from trend_regime_detection.daily_reference_data import (
    list_daily_reference_symbols,
    load_daily_reference_history,
    resolve_daily_reference_data_source,
)
from trend_regime_detection.reporting import (
    build_output_dir,
    summarize_results,
    write_reports,
    write_runtime_metadata,
)
from trend_regime_detection.resample import resample_daily_to_weekly, resample_intraday
from trend_regime_detection.trade_analysis import (
    simulate_capital_constrained_long_portfolios,
    simulate_taxed_capital_constrained_long_portfolios,
    summarize_long_trades,
)


HOURLY_DATASET = "hourly"
DAILY_REFERENCE_DATASET = "daily-reference"
DAILY_REFERENCE_TIMEFRAMES = ["1d", "1W"]


def load_requested_frames(
    data_source: Path,
    symbol: str,
    timeframes: list[str],
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp = DEFAULT_END_DATE,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load and derive all requested timeframe DataFrames for one symbol."""

    timeframe_to_frame: dict[str, pd.DataFrame] = {}

    needs_hourly = any(timeframe in {"1h", "2h", "3h"} for timeframe in timeframes)
    hourly: pd.DataFrame | None = None

    if needs_hourly:
        hourly = load_timeframe_data(
            data_source=data_source,
            symbol=symbol,
            timeframe_code="H1",
            start_date=start_date,
            end_date=end_date,
        )
        if "1h" in timeframes and not hourly.empty:
            timeframe_to_frame["1h"] = hourly
        if "2h" in timeframes and not hourly.empty:
            timeframe_to_frame["2h"] = resample_intraday(hourly, hours=2)
        if "3h" in timeframes and not hourly.empty:
            timeframe_to_frame["3h"] = resample_intraday(hourly, hours=3)

    for timeframe in timeframes:
        if timeframe in timeframe_to_frame:
            continue
        frame = load_timeframe_data(
            data_source=data_source,
            symbol=symbol,
            timeframe_code=DIRECT_TIMEFRAMES[timeframe],
            start_date=start_date,
            end_date=end_date,
        )
        if not frame.empty:
            timeframe_to_frame[timeframe] = frame

    baseline_frame = (
        hourly
        if hourly is not None
        else load_timeframe_data(
            data_source=data_source,
            symbol=symbol,
            timeframe_code="H1",
            start_date=start_date,
            end_date=end_date,
        )
    )
    return timeframe_to_frame, baseline_frame


def load_daily_requested_frames(
    data_source: Path,
    symbol: str,
    timeframes: list[str],
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp = DEFAULT_END_DATE,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load daily bars and derive requested daily/weekly frames for one symbol."""

    unsupported_timeframes = [
        timeframe for timeframe in timeframes if timeframe not in DAILY_REFERENCE_TIMEFRAMES
    ]
    if unsupported_timeframes:
        raise ValueError(
            "Daily reference dataset only supports 1d and 1W timeframes: "
            + ", ".join(unsupported_timeframes)
        )

    daily = load_daily_reference_history(
        data_source=data_source,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
    )
    timeframe_to_frame: dict[str, pd.DataFrame] = {}
    if "1d" in timeframes and not daily.empty:
        timeframe_to_frame["1d"] = daily
    if "1W" in timeframes and not daily.empty:
        weekly = resample_daily_to_weekly(daily)
        if not weekly.empty:
            timeframe_to_frame["1W"] = weekly

    return timeframe_to_frame, daily


def _format_requested_end(end_date: pd.Timestamp | None) -> str:
    """Render the requested end date for the summary text."""

    if end_date is None or pd.Timestamp(end_date) == pd.Timestamp.max:
        return "latest available history"
    return pd.Timestamp(end_date).strftime("%Y-%m-%d")


def _resolve_effective_end_date(
    dataset_kind: str,
    end_date: pd.Timestamp | None,
) -> pd.Timestamp:
    """Return the concrete end date used for filtering."""

    if end_date is not None:
        return pd.Timestamp(end_date)
    if dataset_kind == DAILY_REFERENCE_DATASET:
        return pd.Timestamp.max
    return DEFAULT_END_DATE


def select_symbols(all_symbols: list[str], requested_symbols: list[str]) -> list[str]:
    """Return the explicit symbol list to use for the backtest run."""

    selected_symbols = [symbol for symbol in requested_symbols if symbol in all_symbols]
    missing_symbols = [symbol for symbol in requested_symbols if symbol not in all_symbols]

    if missing_symbols:
        raise ValueError(
            "Requested symbols are missing from the dataset: "
            + ", ".join(missing_symbols)
        )

    if not selected_symbols:
        raise ValueError("No requested symbols were found in the dataset")

    return selected_symbols


def resolve_symbols_for_dataset(
    all_symbols: list[str],
    requested_symbols: list[str] | None,
) -> list[str]:
    """Return either the full dataset universe or an explicit requested subset."""

    if requested_symbols is None:
        if not all_symbols:
            raise ValueError("No symbols are available in the dataset")
        return all_symbols
    return select_symbols(all_symbols, requested_symbols)


def normalize_float_values(values: list[float] | None, fallback: float) -> list[float]:
    """Return a non-empty list of unique float config values."""

    raw_values = [fallback] if values is None else values
    normalized_values: list[float] = []
    for value in raw_values:
        normalized = float(value)
        if normalized not in normalized_values:
            normalized_values.append(normalized)
    if not normalized_values:
        raise ValueError("At least one config value is required")
    return normalized_values


def run_backtest_pipeline(
    symbols: list[str] | None,
    fee: float,
    initial_cash_usd: float,
    timeframes: list[str],
    ma_windows: list[int],
    threshold_pcts: list[float] | None = None,
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp | None = None,
    leverage: float = 5.0,
    leverage_values: list[float] | None = None,
    funding_rate_per_day: float = 0.0,
    trade_capital_usd: float = 10_000.0,
    opportunity_allocation_fraction: float = 0.10,
    opportunity_allocation_fractions: list[float] | None = None,
    chart_ma_window: int = 50,
    tax_residence: str = "DE",
    tax_rate: float = 0.26375,
    annual_allowance_eur: float = 1_000.0,
    instrument_type: str = "knockout_certificate",
    baseline_annual_cagr: float = 0.10,
    dataset_kind: str = HOURLY_DATASET,
    daily_reference_data_source: Path | None = None,
) -> Path:
    """Run the full backtest pipeline and write timestamped reports."""

    threshold_pcts = [0.0] if threshold_pcts is None else threshold_pcts
    leverage_values = normalize_float_values(leverage_values, leverage)
    opportunity_allocation_fractions = normalize_float_values(
        opportunity_allocation_fractions,
        opportunity_allocation_fraction,
    )
    project_root = Path(__file__).resolve().parents[2]
    effective_end_date = _resolve_effective_end_date(dataset_kind, end_date)

    if dataset_kind == HOURLY_DATASET:
        data_source = resolve_data_source(project_root)
        all_symbols = list_symbols(data_source, timeframe_code="H1")
        load_frames = load_requested_frames
        output_prefix = "ma_backtest_results"
    elif dataset_kind == DAILY_REFERENCE_DATASET:
        data_source = (
            daily_reference_data_source
            if daily_reference_data_source is not None
            else resolve_daily_reference_data_source(project_root)
        )
        all_symbols = list_daily_reference_symbols(data_source)
        load_frames = load_daily_requested_frames
        output_prefix = "daily_ma_backtest_results"
    else:
        raise ValueError(f"Unsupported dataset kind: {dataset_kind}")

    selected_symbols = resolve_symbols_for_dataset(all_symbols, symbols)

    all_results: list[dict[str, object]] = []
    all_long_trade_frames: list[pd.DataFrame] = []
    baseline_frames: dict[str, pd.DataFrame] = {}
    chart_histories: dict[str, pd.DataFrame] = {}
    actual_end = pd.Timestamp.min

    for index, symbol in enumerate(selected_symbols, start=1):
        print(f"[{index}/{len(selected_symbols)}] {symbol}", flush=True)
        timeframe_to_frame, baseline_frame = load_frames(
            data_source=data_source,
            symbol=symbol,
            timeframes=timeframes,
            start_date=start_date,
            end_date=effective_end_date,
        )
        for frame in timeframe_to_frame.values():
            actual_end = max(actual_end, frame["datetime"].max())
        if not baseline_frame.empty:
            actual_end = max(actual_end, baseline_frame["datetime"].max())
        baseline_frames[symbol] = baseline_frame

        all_results.extend(
            run_symbol_backtests(
                symbol=symbol,
                timeframe_to_frame=timeframe_to_frame,
                ma_windows=ma_windows,
                threshold_pcts=threshold_pcts,
                initial_cash=initial_cash_usd,
                fee=fee,
                simulation_start_date=start_date,
            )
        )
        for leverage_value in leverage_values:
            long_trades = run_symbol_long_trade_analysis(
                symbol=symbol,
                timeframe_to_frame=timeframe_to_frame,
                ma_windows=ma_windows,
                threshold_pcts=threshold_pcts,
                fee=fee,
                simulation_start_date=start_date,
                leverage=leverage_value,
                funding_rate_per_day=funding_rate_per_day,
                trade_capital_usd=trade_capital_usd,
            )
            if not long_trades.empty:
                all_long_trade_frames.append(long_trades)

        if "1W" in timeframe_to_frame and chart_ma_window in ma_windows:
            history_result = simulate_ma_strategy(
                frame=timeframe_to_frame["1W"],
                ma_window=chart_ma_window,
                threshold_pct=threshold_pcts[0],
                initial_cash=initial_cash_usd,
                fee=fee,
                simulation_start_date=start_date,
                return_history=True,
            )
            chart_histories[symbol] = history_result["history"]  # type: ignore[assignment]

    results = pd.DataFrame(all_results)
    if results.empty:
        raise ValueError("No backtest results were produced")

    summary_by_strategy = summarize_results(results)
    long_trade_ledger = (
        pd.concat(all_long_trade_frames, ignore_index=True)
        if all_long_trade_frames
        else pd.DataFrame()
    )
    long_trade_summary = summarize_long_trades(long_trade_ledger)
    capital_trade_frames: list[pd.DataFrame] = []
    capital_summary_frames: list[pd.DataFrame] = []
    taxed_trade_frames: list[pd.DataFrame] = []
    taxed_annual_frames: list[pd.DataFrame] = []
    taxed_summary_frames: list[pd.DataFrame] = []
    for allocation_fraction in opportunity_allocation_fractions:
        capital_trades, capital_summary = simulate_capital_constrained_long_portfolios(
            long_trade_ledger,
            initial_cash_usd=initial_cash_usd,
            allocation_fraction=allocation_fraction,
        )
        if not capital_trades.empty:
            capital_trade_frames.append(capital_trades)
        if not capital_summary.empty:
            capital_summary_frames.append(capital_summary)
        taxed_trades, taxed_annual_summary, taxed_summary = (
            simulate_taxed_capital_constrained_long_portfolios(
                long_trade_ledger,
                initial_cash_usd=initial_cash_usd,
                allocation_fraction=allocation_fraction,
                tax_residence=tax_residence,
                tax_rate=tax_rate,
                annual_allowance_eur=annual_allowance_eur,
                instrument_type=instrument_type,
            )
        )
        if not taxed_trades.empty:
            taxed_trade_frames.append(taxed_trades)
        if not taxed_annual_summary.empty:
            taxed_annual_frames.append(taxed_annual_summary)
        if not taxed_summary.empty:
            taxed_summary_frames.append(taxed_summary)
    capital_constrained_trades = (
        pd.concat(capital_trade_frames, ignore_index=True)
        if capital_trade_frames
        else pd.DataFrame()
    )
    capital_constrained_summary = (
        pd.concat(capital_summary_frames, ignore_index=True)
        if capital_summary_frames
        else pd.DataFrame()
    )
    taxed_capital_constrained_trades = (
        pd.concat(taxed_trade_frames, ignore_index=True)
        if taxed_trade_frames
        else pd.DataFrame()
    )
    taxed_annual_summary = (
        pd.concat(taxed_annual_frames, ignore_index=True)
        if taxed_annual_frames
        else pd.DataFrame()
    )
    taxed_capital_constrained_summary = (
        pd.concat(taxed_summary_frames, ignore_index=True)
        if taxed_summary_frames
        else pd.DataFrame()
    )
    buy_hold_baseline = build_equal_weight_buy_hold_baseline(
        baseline_frames,
        total_capital_usd=initial_cash_usd,
        start_date=start_date,
    )
    cagr_baseline = build_cagr_baseline(
        initial_value_usd=initial_cash_usd,
        start_time=start_date,
        end_time=actual_end,
        annual_cagr=baseline_annual_cagr,
    )

    output_dir = build_output_dir(
        project_root / "data" / "processed",
        output_prefix,
        datetime.now(),
    )
    write_reports(
        results=results,
        summary_by_strategy=summary_by_strategy,
        long_trade_ledger=long_trade_ledger,
        long_trade_summary=long_trade_summary,
        capital_constrained_trades=capital_constrained_trades,
        capital_constrained_summary=capital_constrained_summary,
        taxed_capital_constrained_trades=taxed_capital_constrained_trades,
        taxed_annual_summary=taxed_annual_summary,
        taxed_capital_constrained_summary=taxed_capital_constrained_summary,
        buy_hold_baseline=buy_hold_baseline,
        cagr_baseline=cagr_baseline,
        output_dir=output_dir,
        metadata={
            "symbols_tested": len(selected_symbols),
            "symbol_list": ", ".join(selected_symbols),
            "timeframes": ", ".join(timeframes),
            "ma_windows": ", ".join(str(value) for value in ma_windows),
            "threshold_pcts": ", ".join(f"{value:g}" for value in threshold_pcts),
            "fee": fee,
            "leverage_values": ", ".join(f"{value:g}" for value in leverage_values),
            "funding_rate_per_day": funding_rate_per_day,
            "trade_capital_usd": trade_capital_usd,
            "initial_cash": initial_cash_usd,
            "opportunity_allocation_fractions": ", ".join(
                f"{value:g}" for value in opportunity_allocation_fractions
            ),
            "opportunity_allocation_pcts": ", ".join(
                f"{value * 100:g}" for value in opportunity_allocation_fractions
            ),
            "tax_residence": tax_residence,
            "tax_rate": tax_rate,
            "annual_allowance_eur": annual_allowance_eur,
            "instrument_type": instrument_type,
            "baseline_annual_cagr": baseline_annual_cagr,
            "dataset_kind": dataset_kind,
            "chart_ma_window": chart_ma_window,
            "requested_start": start_date.strftime("%Y-%m-%d")
            if start_date != DEFAULT_START_DATE
            else "earliest available history",
            "requested_end": _format_requested_end(
                end_date if end_date is not None else (
                    DEFAULT_END_DATE if dataset_kind == HOURLY_DATASET else None
                )
            ),
            "actual_end": actual_end.strftime("%Y-%m-%d %H:%M:%S"),
        },
        chart_histories=chart_histories,
    )
    return output_dir


def run_with_timing(
    symbols: list[str] | None,
    fee: float,
    initial_cash_usd: float,
    timeframes: list[str],
    ma_windows: list[int],
    threshold_pcts: list[float] | None = None,
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp = DEFAULT_END_DATE,
    leverage: float = 5.0,
    leverage_values: list[float] | None = None,
    funding_rate_per_day: float = 0.0,
    trade_capital_usd: float = 10_000.0,
    opportunity_allocation_fraction: float = 0.10,
    opportunity_allocation_fractions: list[float] | None = None,
    chart_ma_window: int = 50,
    tax_residence: str = "DE",
    tax_rate: float = 0.26375,
    annual_allowance_eur: float = 1_000.0,
    instrument_type: str = "knockout_certificate",
    baseline_annual_cagr: float = 0.10,
    dataset_kind: str = HOURLY_DATASET,
    daily_reference_data_source: Path | None = None,
) -> Path:
    """Execute the trend backtest pipeline and print runtime."""

    started_at = time.perf_counter()
    output_dir = run_backtest_pipeline(
        symbols=symbols,
        fee=fee,
        initial_cash_usd=initial_cash_usd,
        timeframes=timeframes,
        ma_windows=ma_windows,
        threshold_pcts=threshold_pcts,
        start_date=start_date,
        end_date=end_date,
        leverage=leverage,
        leverage_values=leverage_values,
        funding_rate_per_day=funding_rate_per_day,
        trade_capital_usd=trade_capital_usd,
        opportunity_allocation_fraction=opportunity_allocation_fraction,
        opportunity_allocation_fractions=opportunity_allocation_fractions,
        chart_ma_window=chart_ma_window,
        tax_residence=tax_residence,
        tax_rate=tax_rate,
        annual_allowance_eur=annual_allowance_eur,
        instrument_type=instrument_type,
        baseline_annual_cagr=baseline_annual_cagr,
        dataset_kind=dataset_kind,
        daily_reference_data_source=daily_reference_data_source,
    )
    elapsed = time.perf_counter() - started_at
    write_runtime_metadata(output_dir, elapsed)
    print(f"Backtest outputs written to {output_dir}")
    print(f"\nrun_backtest.py completed in {elapsed:.1f}s")
    return output_dir
