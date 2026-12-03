"""Moving-average backtest logic for trend-following strategies."""

if __name__ == "__main__":
    raise SystemExit(
        "Do not run src/trend_regime_detection/backtest.py directly. "
        "Run projects/trend_regime_detection/run_backtest.py instead."
    )

import pandas as pd

from trend_regime_detection.engine import simulate_signal_strategy
from trend_regime_detection.signals import add_moving_average, add_threshold_signal
from trend_regime_detection.trade_analysis import build_long_trade_ledger


def prepare_strategy_frame(
    frame: pd.DataFrame,
    ma_window: int,
    threshold_pct: float = 0.0,
) -> pd.DataFrame:
    """Add the rolling mean base and threshold signal columns for one strategy frame."""

    result = add_moving_average(frame, ma_window)
    return add_threshold_signal(result, f"ma_{ma_window}", threshold_pct)


def simulate_ma_strategy(
    frame: pd.DataFrame,
    ma_window: int,
    initial_cash: float = 1000.0,
    fee: float = 0.002,
    simulation_start_date: pd.Timestamp | None = None,
    return_history: bool = False,
    threshold_pct: float = 0.0,
) -> dict[str, object]:
    """Simulate one rolling-window threshold strategy for one asset and timeframe."""

    strategy_frame = prepare_strategy_frame(frame, ma_window, threshold_pct)
    ma_column = f"ma_{ma_window}"
    result = simulate_signal_strategy(
        strategy_frame=strategy_frame,
        signal_value_column=ma_column,
        initial_cash=initial_cash,
        fee=fee,
        simulation_start_date=simulation_start_date,
        return_history=return_history,
    )
    result["threshold_pct"] = threshold_pct
    return result


def simulate_ma_long_trades(
    frame: pd.DataFrame,
    ma_window: int,
    fee: float = 0.002,
    simulation_start_date: pd.Timestamp | None = None,
    threshold_pct: float = 0.0,
    leverage: float = 5.0,
    funding_rate_per_day: float = 0.0,
    trade_capital_usd: float = 10_000.0,
) -> pd.DataFrame:
    """Build a long-trade ledger for one rolling-window threshold strategy."""

    strategy_frame = prepare_strategy_frame(frame, ma_window, threshold_pct)
    trades = build_long_trade_ledger(
        strategy_frame=strategy_frame,
        signal_value_column=f"ma_{ma_window}",
        leverage=leverage,
        fee=fee,
        funding_rate_per_day=funding_rate_per_day,
        trade_capital_usd=trade_capital_usd,
        simulation_start_date=simulation_start_date,
    )
    trades["threshold_pct"] = threshold_pct
    return trades


def run_symbol_backtests(
    symbol: str,
    timeframe_to_frame: dict[str, pd.DataFrame],
    ma_windows: list[int],
    initial_cash: float = 10_000.0,
    fee: float = 0.005,
    simulation_start_date: pd.Timestamp | None = None,
    threshold_pcts: list[float] | None = None,
) -> list[dict[str, object]]:
    """Run all requested MA windows for one symbol across all prepared timeframes."""

    results: list[dict[str, object]] = []
    threshold_pcts = [0.0] if threshold_pcts is None else threshold_pcts

    for timeframe, frame in timeframe_to_frame.items():
        for ma_window in ma_windows:
            if len(frame) <= ma_window + 1:
                continue

            for threshold_pct in threshold_pcts:
                metrics = simulate_ma_strategy(
                    frame=frame,
                    ma_window=ma_window,
                    threshold_pct=threshold_pct,
                    initial_cash=initial_cash,
                    fee=fee,
                    simulation_start_date=simulation_start_date,
                )
                metrics["symbol"] = symbol
                metrics["timeframe"] = timeframe
                metrics["ma_window"] = ma_window
                results.append(metrics)

    return results


def run_symbol_long_trade_analysis(
    symbol: str,
    timeframe_to_frame: dict[str, pd.DataFrame],
    ma_windows: list[int],
    fee: float = 0.005,
    simulation_start_date: pd.Timestamp | None = None,
    threshold_pcts: list[float] | None = None,
    leverage: float = 5.0,
    funding_rate_per_day: float = 0.0,
    trade_capital_usd: float = 10_000.0,
) -> pd.DataFrame:
    """Run long-trade analysis for one symbol across all strategy parameters."""

    trade_frames: list[pd.DataFrame] = []
    threshold_pcts = [0.0] if threshold_pcts is None else threshold_pcts

    for timeframe, frame in timeframe_to_frame.items():
        for ma_window in ma_windows:
            if len(frame) <= ma_window + 1:
                continue

            for threshold_pct in threshold_pcts:
                trades = simulate_ma_long_trades(
                    frame=frame,
                    ma_window=ma_window,
                    threshold_pct=threshold_pct,
                    fee=fee,
                    simulation_start_date=simulation_start_date,
                    leverage=leverage,
                    funding_rate_per_day=funding_rate_per_day,
                    trade_capital_usd=trade_capital_usd,
                )
                if trades.empty:
                    continue

                trades["symbol"] = symbol
                trades["timeframe"] = timeframe
                trades["ma_window"] = ma_window
                trade_frames.append(trades)

    if not trade_frames:
        return pd.DataFrame()

    return pd.concat(trade_frames, ignore_index=True)
