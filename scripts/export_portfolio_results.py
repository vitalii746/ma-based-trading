"""Export aggregate artifacts from historical backtest reports."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd

if __package__:
    from .reproduce_top50 import check_metrics, check_setup, read_report, report_files
else:
    from reproduce_top50 import check_metrics, check_setup, read_report, report_files

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = "taxed_capital_constrained_long_portfolio_by_strategy"
COLS = ["timeframe", "ma_window", "threshold_pct", "leverage", "allocation_fraction",
        "fee", "funding_rate_per_day", "initial_cash_usd", "tax_rate",
        "final_portfolio_after_tax_usd", "total_return_after_tax_pct",
        "total_tax_paid_usd", "win_rate_pct", "knockout_rate_pct",
        "completed_trades", "skipped_trades", "max_concurrent_positions",
        "symbols_tested", "symbols_traded"]
VALUE = "final_portfolio_after_tax_usd"
REPORTS = [SUMMARY, "taxed_annual_tax_by_strategy", "equal_weight_buy_hold_baseline", "cagr_baseline"]


def selected_training(grid):
    eligible = grid.loc[~((grid["timeframe"] == "1W") & (grid["ma_window"] == 200))]
    return eligible.sort_values(VALUE, ascending=False).iloc[0]


def save_figure(fig, path):
    fig.tight_layout(pad=2)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dollar_axis(ax):
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)


def export(train_dir, validation_dir, out):
    if len(report_files(train_dir)) != 103 or len(report_files(validation_dir)) != 109:
        raise ValueError("Unexpected historical report counts: expected 103 training and 109 validation files.")
    train = read_report(train_dir, SUMMARY)
    validation = read_report(validation_dir, SUMMARY)
    best = selected_training(train)
    check_setup(best)
    if len(validation) != 1:
        raise ValueError("Expected exactly one validation configuration.")
    result = validation.iloc[0]
    check_setup(result)
    check_metrics(train_dir, best, "train")
    check_metrics(validation_dir, result, "validation")

    # Export only aggregate fields; never export prices, symbols, or trade-level ledgers.
    grid = train[COLS].copy()
    grid = grid.sort_values(["timeframe", "ma_window", "threshold_pct", "allocation_fraction"])
    extra_mask = (grid["timeframe"] == "1W") & (grid["ma_window"] == 200)
    supplementary = grid.loc[extra_mask].copy()
    grid = grid.loc[~extra_mask].copy()
    validation_export = validation[COLS].copy()
    comparison = (grid.sort_values(VALUE, ascending=False)
                  .groupby(["timeframe", "ma_window"], as_index=False).first()
                  .sort_values(["timeframe", "ma_window"]))
    benchmarks = []
    for phase, directory, row in [("training", train_dir, best), ("validation", validation_dir, result)]:
        benchmarks.extend([
            {"phase": phase, "benchmark": "Selected strategy (after simplified tax)", "final_value_usd": float(row[VALUE])},
            {"phase": phase, "benchmark": "Equal-weight buy and hold", "final_value_usd": round(float(read_report(directory, "equal_weight_buy_hold_baseline")["final_value_usd"].sum()), 2)},
            {"phase": phase, "benchmark": "10% CAGR reference", "final_value_usd": float(read_report(directory, "cagr_baseline")["final_value_usd"].iloc[0])},
        ])
    benchmarks = pd.DataFrame(benchmarks)
    annual = read_report(validation_dir, "taxed_annual_tax_by_strategy")
    for key in ["timeframe", "ma_window", "threshold_pct", "allocation_fraction", "leverage"]:
        if not (annual[key] == result[key]).all():
            raise ValueError(f"Unexpected annual strategy rows: {key}")
    annual = annual[["tax_year", "realized_pnl_usd", "tax_due_usd"]].sort_values("tax_year").copy()
    annual["net_realized_pnl_usd"] = annual["realized_pnl_usd"] - annual["tax_due_usd"]
    out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / "training_parameter_grid.csv", index=False)
    supplementary.to_csv(out / "supplementary_training_configurations.csv", index=False)
    validation_export.to_csv(out / "validation_strategy.csv", index=False)
    comparison.to_csv(out / "best_by_ma_and_timeframe.csv", index=False)
    benchmarks.to_csv(out / "benchmark_comparison.csv", index=False)
    annual.to_csv(out / "validation_annual_realized_pnl.csv", index=False)

    plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold", "axes.labelcolor": "#334155",
                         "text.color": "#172b40", "xtick.color": "#334155", "ytick.color": "#334155"})
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, timeframe in enumerate(["1d", "1W"]):
        rows = comparison[comparison["timeframe"] == timeframe].set_index("ma_window")
        windows = [50, 100, 200] if timeframe == "1d" else [50, 100]
        bars = ax.bar([j + (i - .5)*.34 for j in range(len(windows))], rows.loc[windows, VALUE],
                      width=.32, label={"1d":"Daily", "1W":"Weekly"}[timeframe],
                      color=["#176d83", "#a9b5c4"][i])
        ax.bar_label(bars, fmt="$%.0f", padding=3, fontsize=9)
    ax.set_xticks(range(3), ["MA50", "MA100", "MA200"])
    ax.set_title("Training grid | best result by moving-average window", loc="left")
    ax.set_ylabel("Final simulated capital after tax (USD)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, comparison[VALUE].max()*1.23)
    dollar_axis(ax)
    fig.text(.12, .015, "Primary selection grid: 120 configurations. Training only; not validation.", fontsize=9)
    save_figure(fig, out / "moving_average_comparison.svg")

    fig, ax = plt.subplots(figsize=(9, 5))
    rows = benchmarks[benchmarks["phase"] == "validation"]
    bars = ax.bar(["Selected\nstrategy", "Buy and\nhold", "10% CAGR\nreference"],
                  rows["final_value_usd"], color=["#176d83", "#a9b5c4", "#a9b5c4"], width=.55)
    ax.bar_label(bars, labels=[f"${x:,.2f}" for x in rows["final_value_usd"]], padding=5)
    ax.set_title("Historical validation | final portfolio value", loc="left")
    ax.set_ylabel("Simulated final value (USD)")
    ax.set_ylim(0, rows["final_value_usd"].max()*1.22)
    dollar_axis(ax)
    fig.text(.12, .015, "31 Mar 2015–17 Jul 2026 | $1,000 initial capital | 10x leveraged strategy; simplified tax.", fontsize=9)
    save_figure(fig, out / "validation_benchmarks.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    years = annual["tax_year"].astype(int).astype(str)
    vals = annual["net_realized_pnl_usd"]
    ax.bar(years, vals, color=["#176d83" if v >= 0 else "#bc6457" for v in vals])
    ax.axhline(0, color="#64748b", lw=.9)
    ax.set_title("Validation | annual net realized profit and loss", loc="left")
    ax.set_ylabel("Realized P&L less modeled tax (USD)")
    ax.tick_params(axis="x", labelrotation=45)
    dollar_axis(ax)
    fig.text(.12, .015, "Realized P&L only; excludes unrealized fluctuations. 2015 and 2026 are partial years.", fontsize=9)
    save_figure(fig, out / "validation_annual_pnl.png")

    provenance = {"source": "Historical backtest output reports",
                  "training_report_count": 103, "validation_report_count": 109,
                  "training_grid_rows": len(grid), "supplementary_grid_rows": len(supplementary), "source_report_sha256": {}}
    for phase, directory in [("training", train_dir), ("validation", validation_dir)]:
        for stem in REPORTS:
            path, = directory.glob(f"{stem}_*.csv")
            provenance["source_report_sha256"][f"{phase}/{stem}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Exported {len(grid)} training configurations and {len(validation)} validation configuration to results/.")
    print("Only aggregate historical results were exported; no raw market data or trade-level rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_reports", type=Path)
    parser.add_argument("validation_reports", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    export(args.training_reports.resolve(), args.validation_reports.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
