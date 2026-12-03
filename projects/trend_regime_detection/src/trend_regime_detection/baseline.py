"""Baseline portfolio calculations."""

import pandas as pd

BASELINE_COLUMNS = [
    "symbol",
    "entry_time",
    "entry_price",
    "exit_time",
    "exit_price",
    "allocation_usd",
    "shares",
    "final_value_usd",
    "pnl_usd",
    "return_pct",
]

CAGR_BASELINE_COLUMNS = [
    "start_time",
    "end_time",
    "initial_value_usd",
    "annual_cagr",
    "annual_cagr_pct",
    "elapsed_years",
    "final_value_usd",
    "pnl_usd",
    "return_pct",
]


def build_equal_weight_buy_hold_baseline(
    symbol_to_frame: dict[str, pd.DataFrame],
    total_capital_usd: float,
    start_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Split capital equally across symbols and hold from first open to last close."""

    if total_capital_usd <= 0:
        raise ValueError("total_capital_usd must be positive")
    if not symbol_to_frame:
        return pd.DataFrame(columns=BASELINE_COLUMNS)

    eligible_rows: list[dict[str, object]] = []

    for symbol in sorted(symbol_to_frame):
        frame = symbol_to_frame[symbol].copy()
        if start_date is not None:
            frame = frame.loc[frame["datetime"] >= start_date]
        if frame.empty:
            continue

        frame = frame.sort_values("datetime").reset_index(drop=True)
        entry = frame.iloc[0]
        exit_row = frame.iloc[-1]
        entry_price = float(entry["open"])
        exit_price = float(exit_row["close"])
        if entry_price <= 0 or exit_price <= 0:
            continue

        eligible_rows.append(
            {
                "symbol": symbol,
                "entry_time": pd.Timestamp(entry["datetime"]).strftime("%Y-%m-%d %H:%M:%S"),
                "entry_price": round(entry_price, 6),
                "exit_time": pd.Timestamp(exit_row["datetime"]).strftime("%Y-%m-%d %H:%M:%S"),
                "exit_price": round(exit_price, 6),
            }
        )

    if not eligible_rows:
        return pd.DataFrame(columns=BASELINE_COLUMNS)

    allocation_usd = total_capital_usd / len(eligible_rows)
    rows: list[dict[str, object]] = []
    for row in eligible_rows:
        shares = allocation_usd / float(row["entry_price"])
        final_value_usd = shares * float(row["exit_price"])
        pnl_usd = final_value_usd - allocation_usd
        return_pct = pnl_usd / allocation_usd * 100

        rows.append(
            {
                "symbol": row["symbol"],
                "entry_time": row["entry_time"],
                "entry_price": row["entry_price"],
                "exit_time": row["exit_time"],
                "exit_price": row["exit_price"],
                "allocation_usd": round(allocation_usd, 2),
                "shares": round(shares, 8),
                "final_value_usd": round(final_value_usd, 2),
                "pnl_usd": round(pnl_usd, 2),
                "return_pct": round(return_pct, 4),
            }
        )

    return pd.DataFrame(rows, columns=BASELINE_COLUMNS)


def build_cagr_baseline(
    initial_value_usd: float,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    annual_cagr: float = 0.10,
) -> pd.DataFrame:
    """Build a one-row compound annual growth baseline over the tested period."""

    if initial_value_usd <= 0:
        raise ValueError("initial_value_usd must be positive")
    if annual_cagr <= -1:
        raise ValueError("annual_cagr must be greater than -1")

    start_time = pd.Timestamp(start_time)
    end_time = pd.Timestamp(end_time)
    if end_time < start_time:
        raise ValueError("end_time must be greater than or equal to start_time")

    elapsed_years = (end_time - start_time).total_seconds() / (365.25 * 24 * 60 * 60)
    final_value_usd = initial_value_usd * ((1 + annual_cagr) ** elapsed_years)
    pnl_usd = final_value_usd - initial_value_usd
    return_pct = pnl_usd / initial_value_usd * 100

    row = {
        "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": end_time.strftime("%Y-%m-%d %H:%M:%S"),
        "initial_value_usd": round(initial_value_usd, 2),
        "annual_cagr": round(annual_cagr, 6),
        "annual_cagr_pct": round(annual_cagr * 100, 4),
        "elapsed_years": round(elapsed_years, 6),
        "final_value_usd": round(final_value_usd, 2),
        "pnl_usd": round(pnl_usd, 2),
        "return_pct": round(return_pct, 4),
    }
    return pd.DataFrame([row], columns=CAGR_BASELINE_COLUMNS)
