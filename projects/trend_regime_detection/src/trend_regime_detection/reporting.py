"""Reporting helpers for trend backtest outputs."""

from datetime import datetime
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def frame_to_markdown_table(frame: pd.DataFrame) -> str:
    """Render a small DataFrame as a Markdown table without optional dependencies."""

    headers = list(frame.columns)
    rows = [[str(value) for value in row] for row in frame.to_numpy().tolist()]
    widths = [len(header) for header in headers]

    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    header_line = "| " + " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)) + " |"
    separator_line = "| " + " | ".join("-" * widths[index] for index in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator_line, *body_lines])


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate detailed backtest rows into a strategy-level summary."""

    group_columns = ["timeframe", "ma_window", "fee"]
    if "threshold_pct" in results.columns:
        group_columns.insert(2, "threshold_pct")

    return (
        results.groupby(group_columns, as_index=False)
        .agg(
            average_profit_pct=("profit_pct", "mean"),
            average_relative_to_buy_and_hold_pct=("relative_to_buy_and_hold_pct", "mean"),
            average_final_amount_usd=("final_amount_usd", "mean"),
            average_buy_and_hold_amount_usd=("buy_and_hold_amount_usd", "mean"),
            average_trades=("trades", "mean"),
            symbols_tested=("symbol", "nunique"),
        )
        .sort_values(group_columns)
    )


def build_output_dir(base_dir: Path, run_prefix: str, generated_at: datetime) -> Path:
    """Create a timestamped output directory for one analysis run."""

    timestamp = generated_at.strftime("%Y%m%d_%H%M%S")
    return base_dir / f"{run_prefix}_{timestamp}"


def build_output_name(stem: str, generated_at: datetime, suffix: str) -> str:
    """Create a timestamped output filename."""

    timestamp = generated_at.strftime("%Y%m%d_%H%M%S")
    return f"{stem}_{timestamp}.{suffix}"


def sanitize_symbol(symbol: str) -> str:
    """Convert a market symbol into a filename-safe label."""

    return symbol.replace(".", "_")


def write_symbol_results(results: pd.DataFrame, output_dir: Path, generated_at: datetime) -> None:
    """Write one detailed results CSV per asset."""

    for symbol, symbol_rows in results.groupby("symbol", as_index=False):
        stem = f"backtest_results_{sanitize_symbol(symbol)}"
        symbol_rows.to_csv(output_dir / build_output_name(stem, generated_at, "csv"), index=False)


def write_long_trade_results(trades: pd.DataFrame, output_dir: Path, generated_at: datetime) -> None:
    """Write one long-trade ledger CSV per asset."""

    for symbol, symbol_rows in trades.groupby("symbol", as_index=False):
        stem = f"long_trade_ledger_{sanitize_symbol(symbol)}"
        symbol_rows.to_csv(output_dir / build_output_name(stem, generated_at, "csv"), index=False)


def write_capital_constrained_results(
    trades: pd.DataFrame,
    output_dir: Path,
    generated_at: datetime,
) -> None:
    """Write one capital-constrained trade ledger CSV."""

    trades.to_csv(
        output_dir / build_output_name("capital_constrained_long_trades", generated_at, "csv"),
        index=False,
    )


def write_taxed_capital_constrained_results(
    trades: pd.DataFrame,
    output_dir: Path,
    generated_at: datetime,
) -> None:
    """Write one taxed capital-constrained trade ledger CSV."""

    trades.to_csv(
        output_dir / build_output_name("taxed_capital_constrained_long_trades", generated_at, "csv"),
        index=False,
    )


def write_runtime_metadata(output_dir: Path, runtime_seconds: float) -> None:
    """Save elapsed runtime in the output folder and summary markdown."""

    rounded_runtime = round(runtime_seconds, 1)
    generated_at = datetime.now()
    runtime_path = output_dir / build_output_name("run_runtime", generated_at, "csv")
    runtime_path.write_text(f"runtime_seconds\n{rounded_runtime:.1f}\n")

    summary_files = sorted(output_dir.glob("summary_*.md"))
    if not summary_files:
        return

    summary_path = summary_files[-1]
    lines = summary_path.read_text().splitlines()
    runtime_line = f"- Runtime seconds: {rounded_runtime:.1f}"

    for index, line in enumerate(lines):
        if line.startswith("- Runtime seconds:"):
            lines[index] = runtime_line
            break
    else:
        for index, line in enumerate(lines):
            if line.startswith("- Generated at:"):
                lines.insert(index + 1, runtime_line)
                break
        else:
            lines.insert(0, runtime_line)

    summary_path.write_text("\n".join(lines) + "\n")


def plot_symbol_chart(
    symbol: str,
    history: pd.DataFrame,
    output_dir: Path,
    generated_at: datetime,
    ma_window: int,
) -> None:
    """Create one three-panel chart for the selected weekly MA strategy of one asset."""

    history = history.copy()
    history["datetime"] = pd.to_datetime(history["datetime"])
    ma_column = f"ma_{ma_window}"
    ma_label = f"{ma_window}W MA"

    figure, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    axes[0].plot(history["datetime"], history["strategy_portfolio_usd"], label=f"{ma_label} strategy")
    axes[0].plot(history["datetime"], history["buy_and_hold_portfolio_usd"], label="Buy and hold")
    axes[0].set_title(f"{symbol} portfolio growth: {ma_label} vs buy and hold")
    axes[0].set_ylabel("USD")
    axes[0].set_yscale("log")
    axes[0].legend()

    axes[1].plot(history["datetime"], history["close"], label="Price")
    axes[1].plot(history["datetime"], history[ma_column], label=ma_label)
    axes[1].set_title(f"{symbol} price and {ma_label}")
    axes[1].set_ylabel("Price")
    axes[1].set_yscale("log")
    axes[1].legend()

    axes[2].plot(history["datetime"], history["asset_weight_pct"], label="Asset weight in portfolio")
    axes[2].set_title(f"{symbol} asset percentage in portfolio")
    axes[2].set_ylabel("Asset %")
    axes[2].set_xlabel("Date")
    axes[2].set_ylim(0, 100)
    axes[2].legend()
    axes[2].ticklabel_format(useOffset=False, style="plain", axis="y")

    figure.tight_layout()
    stem = f"weekly_{ma_window}ma_chart_{sanitize_symbol(symbol)}"
    figure.savefig(output_dir / build_output_name(stem, generated_at, "png"), dpi=150)
    plt.close(figure)


def write_reports(
    results: pd.DataFrame,
    summary_by_strategy: pd.DataFrame,
    long_trade_ledger: pd.DataFrame,
    long_trade_summary: pd.DataFrame,
    capital_constrained_trades: pd.DataFrame,
    capital_constrained_summary: pd.DataFrame,
    taxed_capital_constrained_trades: pd.DataFrame,
    taxed_annual_summary: pd.DataFrame,
    taxed_capital_constrained_summary: pd.DataFrame,
    buy_hold_baseline: pd.DataFrame,
    cagr_baseline: pd.DataFrame,
    output_dir: Path,
    metadata: dict[str, str | int | float],
    chart_histories: dict[str, pd.DataFrame],
) -> None:
    """Write CSV, Markdown, and PNG outputs for a completed backtest run."""

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now()

    write_symbol_results(results, output_dir, generated_at)
    summary_by_strategy.to_csv(
        output_dir / build_output_name("average_profit_by_strategy", generated_at, "csv"),
        index=False,
    )
    if not long_trade_ledger.empty:
        write_long_trade_results(long_trade_ledger, output_dir, generated_at)
    if not long_trade_summary.empty:
        long_trade_summary.to_csv(
            output_dir / build_output_name("long_trade_kpis_by_strategy", generated_at, "csv"),
            index=False,
        )
    if not capital_constrained_trades.empty:
        write_capital_constrained_results(capital_constrained_trades, output_dir, generated_at)
    if not capital_constrained_summary.empty:
        capital_constrained_summary.to_csv(
            output_dir / build_output_name(
                "capital_constrained_long_portfolio_by_strategy",
                generated_at,
                "csv",
            ),
            index=False,
        )
    if not taxed_capital_constrained_trades.empty:
        write_taxed_capital_constrained_results(
            taxed_capital_constrained_trades,
            output_dir,
            generated_at,
        )
    if not taxed_annual_summary.empty:
        taxed_annual_summary.to_csv(
            output_dir / build_output_name("taxed_annual_tax_by_strategy", generated_at, "csv"),
            index=False,
        )
    if not taxed_capital_constrained_summary.empty:
        taxed_capital_constrained_summary.to_csv(
            output_dir / build_output_name(
                "taxed_capital_constrained_long_portfolio_by_strategy",
                generated_at,
                "csv",
            ),
            index=False,
        )
    if not buy_hold_baseline.empty:
        buy_hold_baseline.to_csv(
            output_dir / build_output_name("equal_weight_buy_hold_baseline", generated_at, "csv"),
            index=False,
        )
    if not cagr_baseline.empty:
        cagr_baseline.to_csv(
            output_dir / build_output_name("cagr_baseline", generated_at, "csv"),
            index=False,
        )

    chart_ma_window = int(metadata["chart_ma_window"])
    for symbol, history in chart_histories.items():
        plot_symbol_chart(symbol, history, output_dir, generated_at, chart_ma_window)

    lines = [
        "# Trend Regime Backtest Summary",
        "",
        f"- Generated at: {generated_at.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Symbols tested: {metadata['symbols_tested']}",
        f"- Symbol list: {metadata['symbol_list']}",
        f"- Dataset kind: {metadata.get('dataset_kind', 'hourly')}",
        f"- Timeframes: {metadata['timeframes']}",
        f"- Rolling windows: {metadata['ma_windows']}",
        f"- Threshold percentages: {metadata['threshold_pcts']}",
        f"- Fee: {metadata['fee']}",
        f"- Long leverages: {metadata['leverage_values']}",
        f"- Funding rate per day: {metadata['funding_rate_per_day']}",
        f"- Fixed long-trade comparison capital: USD {metadata['trade_capital_usd']} per completed opportunity",
        f"- Capital-constrained initial cash: USD {metadata['initial_cash']}",
        f"- Capital-constrained opportunity allocations: {metadata['opportunity_allocation_pcts']}% of available cash",
        f"- Tax model: {metadata['tax_residence']}, rate {metadata['tax_rate']}, annual allowance EUR {metadata['annual_allowance_eur']}, instrument {metadata['instrument_type']}",
        f"- Example chart MA window: {metadata['chart_ma_window']}W",
        f"- Buy-and-hold baseline capital: USD {metadata['initial_cash']} split equally across symbols",
        f"- CAGR baseline: {float(metadata['baseline_annual_cagr']) * 100:g}% annually from requested start to actual dataset end",
        f"- Initial portfolio per run: 100% asset, sized from USD {metadata['initial_cash']} at first open",
        f"- Requested date range: {metadata['requested_start']} to {metadata['requested_end']}",
        f"- Actual last dataset timestamp: {metadata['actual_end']}",
        "",
        "## Average Profit By Strategy",
        "",
    ]

    top_rows = summary_by_strategy.sort_values("average_relative_to_buy_and_hold_pct", ascending=False).head(10)
    lines.append(frame_to_markdown_table(top_rows))
    lines.append("")

    if not buy_hold_baseline.empty:
        baseline_initial = float(buy_hold_baseline["allocation_usd"].sum())
        baseline_final = float(buy_hold_baseline["final_value_usd"].sum())
        baseline_pnl = float(buy_hold_baseline["pnl_usd"].sum())
        baseline_return_pct = baseline_pnl / baseline_initial * 100 if baseline_initial else 0.0
        baseline_rows = buy_hold_baseline[
            [
                "symbol",
                "allocation_usd",
                "entry_time",
                "entry_price",
                "exit_time",
                "exit_price",
                "final_value_usd",
                "pnl_usd",
                "return_pct",
            ]
        ]
        lines.extend(
            [
                "## Equal-Weight Buy And Hold Baseline",
                "",
                f"- Initial capital: USD {baseline_initial:.2f}",
                f"- Final value: USD {baseline_final:.2f}",
                f"- Total PnL: USD {baseline_pnl:.2f}",
                f"- Total return: {baseline_return_pct:.4f}%",
                "",
                frame_to_markdown_table(baseline_rows),
                "",
            ]
        )

    if not cagr_baseline.empty:
        row = cagr_baseline.iloc[0]
        lines.extend(
            [
                "## 10% CAGR Baseline",
                "",
                f"- Initial capital: USD {float(row['initial_value_usd']):.2f}",
                f"- Final value: USD {float(row['final_value_usd']):.2f}",
                f"- Total PnL: USD {float(row['pnl_usd']):.2f}",
                f"- Total return: {float(row['return_pct']):.4f}%",
                f"- Elapsed years: {float(row['elapsed_years']):.6f}",
                "",
                frame_to_markdown_table(cagr_baseline),
                "",
            ]
        )

    if not capital_constrained_summary.empty:
        lines.extend(
            [
                "## Capital-Constrained Long Portfolio",
                "",
                "Sorted by `final_portfolio_usd`; each entry uses the configured percent of available cash.",
                "",
            ]
        )
        top_capital_rows = capital_constrained_summary.sort_values(
            "final_portfolio_usd",
            ascending=False,
        ).head(10)
        lines.append(frame_to_markdown_table(top_capital_rows))
        lines.append("")

    if not taxed_capital_constrained_summary.empty:
        lines.extend(
            [
                "## Taxed Capital-Constrained Long Portfolio",
                "",
                "Add-on view: annual realized-profit tax is deducted from cash at year end.",
                "",
            ]
        )
        top_taxed_rows = taxed_capital_constrained_summary.sort_values(
            "final_portfolio_after_tax_usd",
            ascending=False,
        ).head(10)
        lines.append(frame_to_markdown_table(top_taxed_rows))
        lines.append("")

    if not long_trade_summary.empty:
        lines.extend(
            [
                "## Fixed-Capital Long Trade KPIs",
                "",
                "Diagnostic only: sorted by independent fixed-capital `total_pnl_usd`.",
                "",
            ]
        )
        top_trade_rows = long_trade_summary.sort_values("total_pnl_usd", ascending=False).head(10)
        lines.append(frame_to_markdown_table(top_trade_rows))
        lines.append("")

    (output_dir / build_output_name("summary", generated_at, "md")).write_text("\n".join(lines))
