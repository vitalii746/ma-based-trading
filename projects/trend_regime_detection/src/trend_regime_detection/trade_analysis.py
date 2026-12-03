"""Long-trade ledger and KPI helpers."""

import pandas as pd

LONG_TRADE_COLUMNS = [
    "entry_time",
    "entry_price",
    "exit_time",
    "exit_price",
    "exit_reason",
    "duration_days",
    "underlying_return_pct",
    "gross_leveraged_return_pct",
    "fee_cost_pct",
    "funding_cost_pct",
    "trade_return_pct",
    "trade_capital_usd",
    "trade_pnl_usd",
    "return_per_day_pct",
    "max_adverse_excursion_pct",
    "max_favorable_excursion_pct",
    "knockout_price",
    "knocked_out",
    "leverage",
    "fee",
    "funding_rate_per_day",
]

LONG_TRADE_SUMMARY_COLUMNS = [
    "timeframe",
    "ma_window",
    "threshold_pct",
    "leverage",
    "fee",
    "funding_rate_per_day",
    "trade_capital_usd",
    "total_pnl_usd",
    "avg_pnl_usd",
    "avg_trade_return_pct",
    "median_trade_return_pct",
    "win_rate_pct",
    "avg_win_pct",
    "avg_loss_pct",
    "expectancy_pct",
    "avg_duration_days",
    "avg_return_per_day_pct",
    "avg_max_adverse_excursion_pct",
    "avg_max_favorable_excursion_pct",
    "knockout_rate_pct",
    "trades",
    "symbols_tested",
]

CAPITAL_CONSTRAINED_TRADE_COLUMNS = [
    "timeframe",
    "ma_window",
    "threshold_pct",
    "leverage",
    "fee",
    "funding_rate_per_day",
    "initial_cash_usd",
    "allocation_fraction",
    "allocation_pct",
    "symbol",
    "entry_time",
    "exit_time",
    "exit_reason",
    "allocation_usd",
    "exit_value_usd",
    "realized_pnl_usd",
    "trade_return_pct",
    "cash_after_entry_usd",
    "cash_after_exit_usd",
    "knocked_out",
]

CAPITAL_CONSTRAINED_SUMMARY_COLUMNS = [
    "timeframe",
    "ma_window",
    "threshold_pct",
    "leverage",
    "fee",
    "funding_rate_per_day",
    "initial_cash_usd",
    "allocation_fraction",
    "allocation_pct",
    "final_portfolio_usd",
    "total_pnl_usd",
    "total_return_pct",
    "avg_allocation_usd",
    "avg_pnl_usd",
    "win_rate_pct",
    "knockout_rate_pct",
    "opportunities",
    "completed_trades",
    "skipped_trades",
    "max_concurrent_positions",
    "symbols_tested",
    "symbols_traded",
]

TAXED_CAPITAL_CONSTRAINED_TRADE_COLUMNS = [
    "timeframe",
    "ma_window",
    "threshold_pct",
    "leverage",
    "fee",
    "funding_rate_per_day",
    "initial_cash_usd",
    "allocation_fraction",
    "allocation_pct",
    "tax_residence",
    "tax_rate",
    "annual_allowance_eur",
    "instrument_type",
    "symbol",
    "entry_time",
    "exit_time",
    "exit_reason",
    "allocation_usd",
    "exit_value_usd",
    "realized_pnl_usd",
    "trade_return_pct",
    "cash_after_entry_usd",
    "cash_after_exit_before_tax_usd",
    "knocked_out",
]

TAXED_ANNUAL_SUMMARY_COLUMNS = [
    "timeframe",
    "ma_window",
    "threshold_pct",
    "leverage",
    "fee",
    "funding_rate_per_day",
    "initial_cash_usd",
    "allocation_fraction",
    "allocation_pct",
    "tax_residence",
    "tax_rate",
    "annual_allowance_eur",
    "instrument_type",
    "tax_year",
    "realized_pnl_usd",
    "loss_carryforward_in_usd",
    "net_profit_before_allowance_usd",
    "annual_allowance_used_usd",
    "taxable_profit_usd",
    "tax_due_usd",
    "loss_carryforward_out_usd",
    "cash_after_tax_usd",
]

TAXED_CAPITAL_CONSTRAINED_SUMMARY_COLUMNS = [
    "timeframe",
    "ma_window",
    "threshold_pct",
    "leverage",
    "fee",
    "funding_rate_per_day",
    "initial_cash_usd",
    "allocation_fraction",
    "allocation_pct",
    "tax_residence",
    "tax_rate",
    "annual_allowance_eur",
    "instrument_type",
    "final_portfolio_after_tax_usd",
    "total_pnl_after_tax_usd",
    "total_return_after_tax_pct",
    "gross_realized_pnl_usd",
    "total_tax_paid_usd",
    "ending_loss_carryforward_usd",
    "avg_allocation_usd",
    "avg_pnl_usd",
    "win_rate_pct",
    "knockout_rate_pct",
    "opportunities",
    "completed_trades",
    "skipped_trades",
    "max_concurrent_positions",
    "symbols_tested",
    "symbols_traded",
    "tax_years",
]


def build_long_trade_ledger(
    strategy_frame: pd.DataFrame,
    signal_value_column: str,
    leverage: float = 5.0,
    fee: float = 0.002,
    funding_rate_per_day: float = 0.0,
    trade_capital_usd: float = 10_000.0,
    simulation_start_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build a completed long-trade ledger from next-open signal execution."""

    if strategy_frame.empty:
        return pd.DataFrame(columns=LONG_TRADE_COLUMNS)
    if leverage <= 0:
        raise ValueError("leverage must be positive")
    if not 0 <= fee < 1:
        raise ValueError("fee must be between 0 and 1")
    if trade_capital_usd <= 0:
        raise ValueError("trade_capital_usd must be positive")

    required_columns = {"datetime", "open", "high", "low", "close", "signal", signal_value_column}
    missing_columns = sorted(required_columns.difference(strategy_frame.columns))
    if missing_columns:
        raise ValueError("strategy_frame is missing columns: " + ", ".join(missing_columns))

    frame = strategy_frame.copy()
    if simulation_start_date is not None:
        frame = frame.loc[frame["datetime"] >= simulation_start_date].reset_index(drop=True)

    if frame.empty:
        return pd.DataFrame(columns=LONG_TRADE_COLUMNS)

    trades: list[dict[str, object]] = []
    position: dict[str, object] | None = None
    pending_signal: str | None = None
    row_count = len(frame)
    datetimes = frame["datetime"].to_list()
    opens = frame["open"].to_numpy(dtype="float64")
    highs = frame["high"].to_numpy(dtype="float64")
    lows = frame["low"].to_numpy(dtype="float64")
    closes = frame["close"].to_numpy(dtype="float64")
    signals = frame["signal"].to_list()

    for row_index in range(row_count):
        current_time = pd.Timestamp(datetimes[row_index])
        open_price = float(opens[row_index])
        high_price = float(highs[row_index])
        low_price = float(lows[row_index])
        close_price = float(closes[row_index])
        signal = signals[row_index]

        if pending_signal == "buy" and position is None:
            position = {
                "entry_time": current_time,
                "entry_price": open_price,
                "knockout_price": open_price * (1 - 1 / leverage),
                "min_low": open_price,
                "max_high": open_price,
            }
        elif pending_signal == "sell" and position is not None:
            trades.append(
                _build_long_trade(
                    position=position,
                    exit_time=current_time,
                    exit_price=open_price,
                    exit_reason="sell_signal",
                    leverage=leverage,
                    fee=fee,
                    funding_rate_per_day=funding_rate_per_day,
                    trade_capital_usd=trade_capital_usd,
                )
            )
            position = None

        pending_signal = None

        if position is not None:
            position["min_low"] = min(float(position["min_low"]), low_price)
            position["max_high"] = max(float(position["max_high"]), high_price)

            knockout_price = float(position["knockout_price"])
            if low_price <= knockout_price:
                trades.append(
                    _build_long_trade(
                        position=position,
                        exit_time=current_time,
                        exit_price=knockout_price,
                        exit_reason="knockout",
                        leverage=leverage,
                        fee=fee,
                        funding_rate_per_day=funding_rate_per_day,
                        trade_capital_usd=trade_capital_usd,
                    )
                )
                position = None

        if row_index < row_count - 1 and signal in {"buy", "sell"}:
            if signal == "buy" and position is None:
                pending_signal = "buy"
            elif signal == "sell" and position is not None:
                pending_signal = "sell"

        if row_index == row_count - 1 and position is not None:
            position["min_low"] = min(float(position["min_low"]), low_price)
            position["max_high"] = max(float(position["max_high"]), high_price)
            trades.append(
                _build_long_trade(
                    position=position,
                    exit_time=current_time,
                    exit_price=close_price,
                    exit_reason="end_of_data",
                    leverage=leverage,
                    fee=fee,
                    funding_rate_per_day=funding_rate_per_day,
                    trade_capital_usd=trade_capital_usd,
                )
            )

    return pd.DataFrame(trades, columns=LONG_TRADE_COLUMNS)


def summarize_long_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """Aggregate long-trade rows into strategy-level KPIs."""

    if trades.empty:
        return pd.DataFrame(columns=LONG_TRADE_SUMMARY_COLUMNS)

    group_columns = [
        "timeframe",
        "ma_window",
        "threshold_pct",
        "leverage",
        "fee",
        "funding_rate_per_day",
        "trade_capital_usd",
    ]

    rows: list[dict[str, object]] = []
    for group_values, group in trades.groupby(group_columns, dropna=False):
        wins = group.loc[group["trade_return_pct"] > 0, "trade_return_pct"]
        losses = group.loc[group["trade_return_pct"] < 0, "trade_return_pct"]
        trade_count = len(group)
        win_rate = len(wins) / trade_count * 100
        knockout_rate = group["knocked_out"].mean() * 100

        row = dict(zip(group_columns, group_values, strict=True))
        row.update(
            {
                "avg_trade_return_pct": round(float(group["trade_return_pct"].mean()), 4),
                "total_pnl_usd": round(float(group["trade_pnl_usd"].sum()), 2),
                "avg_pnl_usd": round(float(group["trade_pnl_usd"].mean()), 2),
                "median_trade_return_pct": round(float(group["trade_return_pct"].median()), 4),
                "win_rate_pct": round(float(win_rate), 4),
                "avg_win_pct": round(float(wins.mean()), 4) if not wins.empty else 0.0,
                "avg_loss_pct": round(float(losses.mean()), 4) if not losses.empty else 0.0,
                "expectancy_pct": round(float(group["trade_return_pct"].mean()), 4),
                "avg_duration_days": round(float(group["duration_days"].mean()), 4),
                "avg_return_per_day_pct": round(float(group["return_per_day_pct"].mean()), 4),
                "avg_max_adverse_excursion_pct": round(
                    float(group["max_adverse_excursion_pct"].mean()), 4
                ),
                "avg_max_favorable_excursion_pct": round(
                    float(group["max_favorable_excursion_pct"].mean()), 4
                ),
                "knockout_rate_pct": round(float(knockout_rate), 4),
                "trades": trade_count,
                "symbols_tested": group["symbol"].nunique(),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows, columns=LONG_TRADE_SUMMARY_COLUMNS).sort_values(group_columns)


def simulate_capital_constrained_long_portfolios(
    trades: pd.DataFrame,
    initial_cash_usd: float,
    allocation_fraction: float,
    min_allocation_usd: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate each strategy with finite cash and percent-of-cash position sizing."""

    if trades.empty:
        return (
            pd.DataFrame(columns=CAPITAL_CONSTRAINED_TRADE_COLUMNS),
            pd.DataFrame(columns=CAPITAL_CONSTRAINED_SUMMARY_COLUMNS),
        )
    if initial_cash_usd <= 0:
        raise ValueError("initial_cash_usd must be positive")
    if not 0 < allocation_fraction <= 1:
        raise ValueError("allocation_fraction must be greater than 0 and at most 1")
    if min_allocation_usd < 0:
        raise ValueError("min_allocation_usd must be non-negative")

    required_columns = {
        "symbol",
        "timeframe",
        "ma_window",
        "threshold_pct",
        "leverage",
        "fee",
        "funding_rate_per_day",
        "entry_time",
        "exit_time",
        "exit_reason",
        "trade_return_pct",
        "knocked_out",
    }
    missing_columns = sorted(required_columns.difference(trades.columns))
    if missing_columns:
        raise ValueError("trades is missing columns: " + ", ".join(missing_columns))

    frame = trades.copy()
    frame["_entry_time"] = pd.to_datetime(frame["entry_time"])
    frame["_exit_time"] = pd.to_datetime(frame["exit_time"])
    group_columns = [
        "timeframe",
        "ma_window",
        "threshold_pct",
        "leverage",
        "fee",
        "funding_rate_per_day",
    ]

    trade_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for group_values, group in frame.groupby(group_columns, dropna=False):
        group = group.sort_values(["_entry_time", "symbol", "_exit_time"]).reset_index(drop=True)
        group_records = group.to_dict("records")
        entries_by_time: dict[pd.Timestamp, list[int]] = {}
        exits_by_time: dict[pd.Timestamp, list[int]] = {}

        for trade_index, record in enumerate(group_records):
            entry_time = pd.Timestamp(record["_entry_time"])
            exit_time = pd.Timestamp(record["_exit_time"])
            entries_by_time.setdefault(entry_time, []).append(trade_index)
            exits_by_time.setdefault(exit_time, []).append(trade_index)

        cash = initial_cash_usd
        positions: dict[int, dict[str, float]] = {}
        group_trade_rows: list[dict[str, object]] = []
        max_concurrent_positions = 0
        processed_exits: set[int] = set()
        event_times = sorted(set(entries_by_time).union(exits_by_time))

        def close_positions_at(event_time: pd.Timestamp) -> None:
            nonlocal cash
            for trade_index in exits_by_time.get(event_time, []):
                if trade_index in processed_exits or trade_index not in positions:
                    continue
                processed_exits.add(trade_index)
                position = positions.pop(trade_index)
                record = group_records[trade_index]
                allocation_usd = position["allocation_usd"]
                trade_return_pct = float(record["trade_return_pct"])
                exit_value_usd = allocation_usd * max(0.0, 1 + trade_return_pct / 100)
                realized_pnl_usd = exit_value_usd - allocation_usd
                cash += exit_value_usd

                row = dict(zip(group_columns, group_values, strict=True))
                row.update(
                    {
                        "initial_cash_usd": round(initial_cash_usd, 2),
                        "allocation_fraction": allocation_fraction,
                        "allocation_pct": round(allocation_fraction * 100, 4),
                        "symbol": record["symbol"],
                        "entry_time": record["entry_time"],
                        "exit_time": record["exit_time"],
                        "exit_reason": record["exit_reason"],
                        "allocation_usd": round(allocation_usd, 2),
                        "exit_value_usd": round(exit_value_usd, 2),
                        "realized_pnl_usd": round(realized_pnl_usd, 2),
                        "trade_return_pct": round(trade_return_pct, 4),
                        "cash_after_entry_usd": round(position["cash_after_entry_usd"], 2),
                        "cash_after_exit_usd": round(cash, 2),
                        "knocked_out": bool(record["knocked_out"]),
                    }
                )
                group_trade_rows.append(row)

        for event_time in event_times:
            close_positions_at(event_time)

            for trade_index in entries_by_time.get(event_time, []):
                allocation_usd = cash * allocation_fraction
                if allocation_usd < min_allocation_usd:
                    continue
                cash -= allocation_usd
                positions[trade_index] = {
                    "allocation_usd": allocation_usd,
                    "cash_after_entry_usd": cash,
                }
                max_concurrent_positions = max(max_concurrent_positions, len(positions))

            close_positions_at(event_time)

        completed_trades = len(group_trade_rows)
        final_portfolio_usd = cash
        total_pnl_usd = final_portfolio_usd - initial_cash_usd
        total_return_pct = total_pnl_usd / initial_cash_usd * 100
        realized_pnls = [float(row["realized_pnl_usd"]) for row in group_trade_rows]
        allocations = [float(row["allocation_usd"]) for row in group_trade_rows]
        knockout_count = sum(1 for row in group_trade_rows if row["knocked_out"])
        win_count = sum(1 for value in realized_pnls if value > 0)
        symbols_traded = {str(row["symbol"]) for row in group_trade_rows}

        summary_row = dict(zip(group_columns, group_values, strict=True))
        summary_row.update(
            {
                "initial_cash_usd": round(initial_cash_usd, 2),
                "allocation_fraction": allocation_fraction,
                "allocation_pct": round(allocation_fraction * 100, 4),
                "final_portfolio_usd": round(final_portfolio_usd, 2),
                "total_pnl_usd": round(total_pnl_usd, 2),
                "total_return_pct": round(total_return_pct, 4),
                "avg_allocation_usd": round(sum(allocations) / completed_trades, 2)
                if completed_trades
                else 0.0,
                "avg_pnl_usd": round(sum(realized_pnls) / completed_trades, 2)
                if completed_trades
                else 0.0,
                "win_rate_pct": round(win_count / completed_trades * 100, 4)
                if completed_trades
                else 0.0,
                "knockout_rate_pct": round(knockout_count / completed_trades * 100, 4)
                if completed_trades
                else 0.0,
                "opportunities": len(group),
                "completed_trades": completed_trades,
                "skipped_trades": len(group) - completed_trades,
                "max_concurrent_positions": max_concurrent_positions,
                "symbols_tested": group["symbol"].nunique(),
                "symbols_traded": len(symbols_traded),
            }
        )
        summary_rows.append(summary_row)
        trade_rows.extend(group_trade_rows)

    return (
        pd.DataFrame(trade_rows, columns=CAPITAL_CONSTRAINED_TRADE_COLUMNS),
        pd.DataFrame(summary_rows, columns=CAPITAL_CONSTRAINED_SUMMARY_COLUMNS).sort_values(
            group_columns
        ),
    )


def simulate_taxed_capital_constrained_long_portfolios(
    trades: pd.DataFrame,
    initial_cash_usd: float,
    allocation_fraction: float,
    tax_residence: str = "DE",
    tax_rate: float = 0.26375,
    annual_allowance_eur: float = 1_000.0,
    instrument_type: str = "knockout_certificate",
    min_allocation_usd: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Simulate finite-cash portfolios with annual realized-profit taxation."""

    empty_result = (
        pd.DataFrame(columns=TAXED_CAPITAL_CONSTRAINED_TRADE_COLUMNS),
        pd.DataFrame(columns=TAXED_ANNUAL_SUMMARY_COLUMNS),
        pd.DataFrame(columns=TAXED_CAPITAL_CONSTRAINED_SUMMARY_COLUMNS),
    )
    if trades.empty:
        return empty_result
    if initial_cash_usd <= 0:
        raise ValueError("initial_cash_usd must be positive")
    if not 0 < allocation_fraction <= 1:
        raise ValueError("allocation_fraction must be greater than 0 and at most 1")
    if not 0 <= tax_rate < 1:
        raise ValueError("tax_rate must be at least 0 and below 1")
    if annual_allowance_eur < 0:
        raise ValueError("annual_allowance_eur must be non-negative")
    if not instrument_type:
        raise ValueError("instrument_type must be non-empty")
    if min_allocation_usd < 0:
        raise ValueError("min_allocation_usd must be non-negative")

    required_columns = {
        "symbol",
        "timeframe",
        "ma_window",
        "threshold_pct",
        "leverage",
        "fee",
        "funding_rate_per_day",
        "entry_time",
        "exit_time",
        "exit_reason",
        "trade_return_pct",
        "knocked_out",
    }
    missing_columns = sorted(required_columns.difference(trades.columns))
    if missing_columns:
        raise ValueError("trades is missing columns: " + ", ".join(missing_columns))

    frame = trades.copy()
    frame["_entry_time"] = pd.to_datetime(frame["entry_time"])
    frame["_exit_time"] = pd.to_datetime(frame["exit_time"])
    group_columns = [
        "timeframe",
        "ma_window",
        "threshold_pct",
        "leverage",
        "fee",
        "funding_rate_per_day",
    ]

    trade_rows: list[dict[str, object]] = []
    annual_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    tax_residence_label = tax_residence.upper()

    for group_values, group in frame.groupby(group_columns, dropna=False):
        group = group.sort_values(["_entry_time", "symbol", "_exit_time"]).reset_index(drop=True)
        group_records = group.to_dict("records")
        entries_by_time: dict[pd.Timestamp, list[int]] = {}
        exits_by_time: dict[pd.Timestamp, list[int]] = {}

        for trade_index, record in enumerate(group_records):
            entry_time = pd.Timestamp(record["_entry_time"])
            exit_time = pd.Timestamp(record["_exit_time"])
            entries_by_time.setdefault(entry_time, []).append(trade_index)
            exits_by_time.setdefault(exit_time, []).append(trade_index)

        cash = initial_cash_usd
        positions: dict[int, dict[str, float]] = {}
        group_trade_rows: list[dict[str, object]] = []
        group_annual_rows: list[dict[str, object]] = []
        annual_realized_pnl_by_year: dict[int, float] = {}
        loss_carryforward = 0.0
        max_concurrent_positions = 0
        processed_exits: set[int] = set()
        event_times = sorted(set(entries_by_time).union(exits_by_time))
        current_tax_year = event_times[0].year if event_times else None

        def tax_metadata() -> dict[str, object]:
            return {
                "tax_residence": tax_residence_label,
                "tax_rate": round(tax_rate, 6),
                "annual_allowance_eur": round(annual_allowance_eur, 2),
                "instrument_type": instrument_type,
            }

        def settle_tax_year(tax_year: int) -> None:
            nonlocal cash, loss_carryforward

            realized_pnl = annual_realized_pnl_by_year.get(tax_year, 0.0)
            loss_carryforward_in = loss_carryforward
            net_profit_before_allowance = realized_pnl + loss_carryforward_in
            if net_profit_before_allowance > 0:
                allowance_used = min(annual_allowance_eur, net_profit_before_allowance)
                taxable_profit = max(0.0, net_profit_before_allowance - allowance_used)
                tax_due = taxable_profit * tax_rate
                loss_carryforward = 0.0
            else:
                allowance_used = 0.0
                taxable_profit = 0.0
                tax_due = 0.0
                loss_carryforward = net_profit_before_allowance

            cash -= tax_due
            if (
                realized_pnl
                or loss_carryforward_in
                or taxable_profit
                or tax_due
                or loss_carryforward
            ):
                row = dict(zip(group_columns, group_values, strict=True))
                row.update(
                    {
                        "initial_cash_usd": round(initial_cash_usd, 2),
                        "allocation_fraction": allocation_fraction,
                        "allocation_pct": round(allocation_fraction * 100, 4),
                        **tax_metadata(),
                        "tax_year": tax_year,
                        "realized_pnl_usd": round(realized_pnl, 2),
                        "loss_carryforward_in_usd": round(loss_carryforward_in, 2),
                        "net_profit_before_allowance_usd": round(
                            net_profit_before_allowance,
                            2,
                        ),
                        "annual_allowance_used_usd": round(allowance_used, 2),
                        "taxable_profit_usd": round(taxable_profit, 2),
                        "tax_due_usd": round(tax_due, 2),
                        "loss_carryforward_out_usd": round(loss_carryforward, 2),
                        "cash_after_tax_usd": round(cash, 2),
                    }
                )
                group_annual_rows.append(row)

        def close_positions_at(event_time: pd.Timestamp) -> None:
            nonlocal cash
            for trade_index in exits_by_time.get(event_time, []):
                if trade_index in processed_exits or trade_index not in positions:
                    continue
                processed_exits.add(trade_index)
                position = positions.pop(trade_index)
                record = group_records[trade_index]
                allocation_usd = position["allocation_usd"]
                trade_return_pct = float(record["trade_return_pct"])
                exit_value_usd = allocation_usd * max(0.0, 1 + trade_return_pct / 100)
                realized_pnl_usd = exit_value_usd - allocation_usd
                cash += exit_value_usd
                tax_year = pd.Timestamp(record["_exit_time"]).year
                annual_realized_pnl_by_year[tax_year] = (
                    annual_realized_pnl_by_year.get(tax_year, 0.0) + realized_pnl_usd
                )

                row = dict(zip(group_columns, group_values, strict=True))
                row.update(
                    {
                        "initial_cash_usd": round(initial_cash_usd, 2),
                        "allocation_fraction": allocation_fraction,
                        "allocation_pct": round(allocation_fraction * 100, 4),
                        **tax_metadata(),
                        "symbol": record["symbol"],
                        "entry_time": record["entry_time"],
                        "exit_time": record["exit_time"],
                        "exit_reason": record["exit_reason"],
                        "allocation_usd": round(allocation_usd, 2),
                        "exit_value_usd": round(exit_value_usd, 2),
                        "realized_pnl_usd": round(realized_pnl_usd, 2),
                        "trade_return_pct": round(trade_return_pct, 4),
                        "cash_after_entry_usd": round(position["cash_after_entry_usd"], 2),
                        "cash_after_exit_before_tax_usd": round(cash, 2),
                        "knocked_out": bool(record["knocked_out"]),
                    }
                )
                group_trade_rows.append(row)

        for event_time in event_times:
            if current_tax_year is not None:
                while current_tax_year < event_time.year:
                    settle_tax_year(current_tax_year)
                    current_tax_year += 1

            close_positions_at(event_time)

            for trade_index in entries_by_time.get(event_time, []):
                allocation_usd = max(0.0, cash) * allocation_fraction
                if allocation_usd < min_allocation_usd:
                    continue
                cash -= allocation_usd
                positions[trade_index] = {
                    "allocation_usd": allocation_usd,
                    "cash_after_entry_usd": cash,
                }
                max_concurrent_positions = max(max_concurrent_positions, len(positions))

            close_positions_at(event_time)

        if current_tax_year is not None:
            settle_tax_year(current_tax_year)

        completed_trades = len(group_trade_rows)
        final_portfolio_after_tax_usd = cash
        total_pnl_after_tax_usd = final_portfolio_after_tax_usd - initial_cash_usd
        total_return_after_tax_pct = total_pnl_after_tax_usd / initial_cash_usd * 100
        realized_pnls = [float(row["realized_pnl_usd"]) for row in group_trade_rows]
        allocations = [float(row["allocation_usd"]) for row in group_trade_rows]
        total_tax_paid = sum(float(row["tax_due_usd"]) for row in group_annual_rows)
        knockout_count = sum(1 for row in group_trade_rows if row["knocked_out"])
        win_count = sum(1 for value in realized_pnls if value > 0)
        symbols_traded = {str(row["symbol"]) for row in group_trade_rows}

        summary_row = dict(zip(group_columns, group_values, strict=True))
        summary_row.update(
            {
                "initial_cash_usd": round(initial_cash_usd, 2),
                "allocation_fraction": allocation_fraction,
                "allocation_pct": round(allocation_fraction * 100, 4),
                **tax_metadata(),
                "final_portfolio_after_tax_usd": round(final_portfolio_after_tax_usd, 2),
                "total_pnl_after_tax_usd": round(total_pnl_after_tax_usd, 2),
                "total_return_after_tax_pct": round(total_return_after_tax_pct, 4),
                "gross_realized_pnl_usd": round(sum(realized_pnls), 2),
                "total_tax_paid_usd": round(total_tax_paid, 2),
                "ending_loss_carryforward_usd": round(loss_carryforward, 2),
                "avg_allocation_usd": round(sum(allocations) / completed_trades, 2)
                if completed_trades
                else 0.0,
                "avg_pnl_usd": round(sum(realized_pnls) / completed_trades, 2)
                if completed_trades
                else 0.0,
                "win_rate_pct": round(win_count / completed_trades * 100, 4)
                if completed_trades
                else 0.0,
                "knockout_rate_pct": round(knockout_count / completed_trades * 100, 4)
                if completed_trades
                else 0.0,
                "opportunities": len(group),
                "completed_trades": completed_trades,
                "skipped_trades": len(group) - completed_trades,
                "max_concurrent_positions": max_concurrent_positions,
                "symbols_tested": group["symbol"].nunique(),
                "symbols_traded": len(symbols_traded),
                "tax_years": len(group_annual_rows),
            }
        )
        summary_rows.append(summary_row)
        trade_rows.extend(group_trade_rows)
        annual_rows.extend(group_annual_rows)

    return (
        pd.DataFrame(trade_rows, columns=TAXED_CAPITAL_CONSTRAINED_TRADE_COLUMNS),
        pd.DataFrame(annual_rows, columns=TAXED_ANNUAL_SUMMARY_COLUMNS),
        pd.DataFrame(summary_rows, columns=TAXED_CAPITAL_CONSTRAINED_SUMMARY_COLUMNS).sort_values(
            group_columns
        ),
    )


def _build_long_trade(
    position: dict[str, object],
    exit_time: pd.Timestamp,
    exit_price: float,
    exit_reason: str,
    leverage: float,
    fee: float,
    funding_rate_per_day: float,
    trade_capital_usd: float,
) -> dict[str, object]:
    entry_time = pd.Timestamp(position["entry_time"])
    entry_price = float(position["entry_price"])
    duration_days = max((exit_time - entry_time).total_seconds() / 86400, 0.0)
    underlying_return_pct = ((exit_price / entry_price) - 1) * 100
    gross_leveraged_return_pct = underlying_return_pct * leverage
    fee_cost_pct = 2 * fee * 100
    funding_cost_pct = funding_rate_per_day * duration_days * leverage * 100

    if exit_reason == "knockout":
        trade_return_pct = -100.0
    else:
        trade_return_pct = gross_leveraged_return_pct - fee_cost_pct - funding_cost_pct

    trade_pnl_usd = trade_capital_usd * trade_return_pct / 100
    return_per_day_pct = trade_return_pct / duration_days if duration_days > 0 else 0.0
    min_low = float(position["min_low"])
    max_high = float(position["max_high"])

    return {
        "entry_time": entry_time.strftime("%Y-%m-%d %H:%M:%S"),
        "entry_price": round(entry_price, 6),
        "exit_time": exit_time.strftime("%Y-%m-%d %H:%M:%S"),
        "exit_price": round(exit_price, 6),
        "exit_reason": exit_reason,
        "duration_days": round(duration_days, 6),
        "underlying_return_pct": round(underlying_return_pct, 4),
        "gross_leveraged_return_pct": round(gross_leveraged_return_pct, 4),
        "fee_cost_pct": round(fee_cost_pct, 4),
        "funding_cost_pct": round(funding_cost_pct, 4),
        "trade_return_pct": round(trade_return_pct, 4),
        "trade_capital_usd": round(trade_capital_usd, 2),
        "trade_pnl_usd": round(trade_pnl_usd, 2),
        "return_per_day_pct": round(return_per_day_pct, 4),
        "max_adverse_excursion_pct": round(max(0.0, (1 - min_low / entry_price) * 100), 4),
        "max_favorable_excursion_pct": round(max(0.0, (max_high / entry_price - 1) * 100), 4),
        "knockout_price": round(float(position["knockout_price"]), 6),
        "knocked_out": exit_reason == "knockout",
        "leverage": leverage,
        "fee": round(fee, 6),
        "funding_rate_per_day": funding_rate_per_day,
    }
