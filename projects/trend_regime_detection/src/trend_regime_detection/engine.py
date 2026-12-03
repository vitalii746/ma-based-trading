"""Reusable signal-based backtest engine."""

if __name__ == "__main__":
    raise SystemExit(
        "Do not run src/trend_regime_detection/engine.py directly. "
        "Run projects/trend_regime_detection/run_backtest.py instead."
    )

import pandas as pd


def simulate_signal_strategy(
    strategy_frame: pd.DataFrame,
    signal_value_column: str,
    initial_cash: float = 1000.0,
    fee: float = 0.002,
    simulation_start_date: pd.Timestamp | None = None,
    return_history: bool = False,
) -> dict[str, object]:
    """Simulate next-open execution for a frame that already has strategy signals."""

    if strategy_frame.empty:
        raise ValueError("strategy_frame must not be empty")
    if initial_cash <= 0:
        raise ValueError("initial_cash must be positive")
    if not 0 <= fee < 1:
        raise ValueError("fee must be between 0 and 1")

    required_columns = {"datetime", "open", "close", "signal", signal_value_column}
    missing_columns = sorted(required_columns.difference(strategy_frame.columns))
    if missing_columns:
        raise ValueError("strategy_frame is missing columns: " + ", ".join(missing_columns))

    frame = strategy_frame.copy()
    if simulation_start_date is not None:
        frame = frame.loc[frame["datetime"] >= simulation_start_date].reset_index(drop=True)

    if frame.empty:
        raise ValueError("frame does not contain any rows on or after simulation_start_date")

    row_count = len(frame)
    datetimes = frame["datetime"].to_list()
    opens = frame["open"].to_numpy(dtype="float64")
    closes = frame["close"].to_numpy(dtype="float64")
    signals = frame["signal"].to_list()
    signal_values = frame[signal_value_column].to_list()

    first_open = float(opens[0])
    initial_shares = initial_cash / first_open

    cash = 0.0
    shares = initial_shares
    trades = 0
    buy_trades = 0
    sell_trades = 0
    pending_signal: str | None = None
    history_rows: list[dict[str, float | str]] = []
    final_amount_usd = initial_cash
    buy_and_hold_amount_usd = initial_cash

    for row_index in range(row_count):
        open_price = float(opens[row_index])
        close_price = float(closes[row_index])

        if pending_signal == "buy" and cash > 0:
            shares = (cash / open_price) * (1 - fee)
            cash = 0.0
            trades += 1
            buy_trades += 1
        elif pending_signal == "sell" and shares > 0:
            cash = shares * (1 - fee) * open_price
            shares = 0.0
            trades += 1
            sell_trades += 1

        strategy_value = cash if shares == 0 else shares * close_price
        buy_and_hold_value = initial_shares * close_price
        final_amount_usd = strategy_value
        buy_and_hold_amount_usd = buy_and_hold_value

        if return_history:
            asset_value = shares * close_price
            asset_weight_pct = 0.0 if strategy_value == 0 else (asset_value / strategy_value) * 100
            history_rows.append(
                {
                    "datetime": datetimes[row_index].strftime("%Y-%m-%d %H:%M:%S"),
                    "close": close_price,
                    signal_value_column: signal_values[row_index],
                    "strategy_portfolio_usd": strategy_value,
                    "buy_and_hold_portfolio_usd": buy_and_hold_value,
                    "asset_weight_pct": asset_weight_pct,
                }
            )

        pending_signal = None
        if row_index < row_count - 1 and signals[row_index] in {"buy", "sell"}:
            pending_signal = str(signals[row_index])

    profit_pct = ((final_amount_usd / initial_cash) - 1) * 100
    buy_and_hold_pct = ((buy_and_hold_amount_usd / initial_cash) - 1) * 100
    relative_to_buy_and_hold_pct = ((final_amount_usd / buy_and_hold_amount_usd) - 1) * 100

    result: dict[str, object] = {
        "final_amount_usd": round(final_amount_usd, 2),
        "buy_and_hold_amount_usd": round(buy_and_hold_amount_usd, 2),
        "initial_amount_usd": round(initial_cash, 2),
        "fee": round(fee, 6),
        "profit_pct": round(profit_pct, 4),
        "buy_and_hold_pct": round(buy_and_hold_pct, 4),
        "relative_to_buy_and_hold_pct": round(relative_to_buy_and_hold_pct, 4),
        "trades": trades,
        "buy_trades": buy_trades,
        "sell_trades": sell_trades,
        "start_date": datetimes[0].strftime("%Y-%m-%d %H:%M:%S"),
        "end_date": datetimes[-1].strftime("%Y-%m-%d %H:%M:%S"),
    }

    if return_history:
        result["history"] = pd.DataFrame(history_rows)

    return result
