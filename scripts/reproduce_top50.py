"""Run the top-50 historical study and verify its published results."""
import argparse
import math
import re
from pathlib import Path

import pandas as pd

from trend_regime_detection.daily_reference_data import load_daily_reference_universe
from trend_regime_detection.pipeline import run_backtest_pipeline

EXPECTED = {
    "train": {"final_portfolio_after_tax_usd": 1698.73, "completed_trades": 248,
              "knockout_rate_pct": 54.44, "buy_hold": 1510.31, "cagr": 2592.73},
    "validation": {"final_portfolio_after_tax_usd": 13436.07, "completed_trades": 297,
                   "knockout_rate_pct": 47.81, "total_tax_paid_usd": 4455.04,
                   "buy_hold": 3093.90, "cagr": 2934.86},
}
SETUP = {"timeframe": "1d", "ma_window": 200, "threshold_pct": 10.0,
         "allocation_fraction": 0.03, "leverage": 10.0}

def read_report(folder, prefix):
    matches = sorted(folder.glob(f"{prefix}_*.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {prefix} CSV in {folder}, got {len(matches)}")
    return pd.read_csv(matches[0])

def symbols(source, snapshot):
    universe = load_daily_reference_universe(source).head(50)
    if len(universe) != 50 or set(pd.to_datetime(universe["snapshot_date"]).dt.strftime("%Y-%m-%d")) != {snapshot}:
        raise ValueError(f"Expected 50 usable symbols from {snapshot} in {source}")
    return universe["requested_symbol"].astype(str).tolist()

def run(source, start, end, timeframes, windows, thresholds, allocations):
    return run_backtest_pipeline(
        symbols=symbols(source, start), fee=0.01, initial_cash_usd=1000.0,
        timeframes=timeframes, ma_windows=windows, threshold_pcts=thresholds,
        start_date=pd.Timestamp(start), end_date=pd.Timestamp(end),
        leverage=10.0, leverage_values=[10.0], funding_rate_per_day=0.0,
        trade_capital_usd=1000.0, opportunity_allocation_fraction=0.10,
        opportunity_allocation_fractions=allocations, tax_residence="DE",
        tax_rate=0.26375, annual_allowance_eur=0.0,
        instrument_type="knockout_certificate", baseline_annual_cagr=0.10,
        dataset_kind="daily-reference", daily_reference_data_source=source,
    )

def summary(folder):
    return read_report(folder, "taxed_capital_constrained_long_portfolio_by_strategy")

def check_setup(row):
    for key, expected in SETUP.items():
        actual = row[key]
        if (actual != expected if isinstance(expected, str) else
                not math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-8)):
            raise AssertionError(f"Setup mismatch: {key}: {actual} != {expected}")

def check_metrics(folder, row, phase):
    actual = dict(row)
    actual["buy_hold"] = read_report(folder, "equal_weight_buy_hold_baseline")["final_value_usd"].sum()
    actual["cagr"] = read_report(folder, "cagr_baseline")["final_value_usd"].iloc[0]
    for key, expected in EXPECTED[phase].items():
        value = float(actual[key])
        tolerance = 0 if key == "completed_trades" else 0.0050001
        if not math.isclose(value, expected, rel_tol=0, abs_tol=tolerance):
            raise AssertionError(f"{phase}: {key}: {value} != {expected}")
    print(f"{phase}: all reference headline metrics match at reported precision.")

def report_files(folder):
    """Match deterministic CSV report names while ignoring generated timestamps."""
    reports = {}
    for path in folder.glob("*.csv"):
        match = re.fullmatch(r"(.+)_\d{8}_\d{6}\.csv", path.name)
        if not match:
            continue
        key = match.group(1)
        if key == "run_runtime":
            continue
        if key in reports:
            raise ValueError(f"Duplicate report key: {key} in {folder}")
        reports[key] = path
    if not reports:
        raise ValueError(f"No timestamped result CSVs in {folder}")
    return reports

def compare_reports(original, regenerated):
    old, new = report_files(original), report_files(regenerated)
    if old.keys() != new.keys():
        raise AssertionError(f"Report set mismatch: missing={sorted(old.keys() - new.keys())}, extra={sorted(new.keys() - old.keys())}")
    for key in sorted(old):
        left = pd.read_csv(old[key], float_precision="round_trip")
        right = pd.read_csv(new[key], float_precision="round_trip")
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-12,
                                      atol=1e-8, obj=key)
    print(f"Matched {len(old)} deterministic CSVs: {original.name}")

def compare_published_tables(published, generated):
    """Compare every aggregate CSV, including column order and numeric values."""
    expected = {p.name for p in published.glob("*.csv")}
    actual = {p.name for p in generated.glob("*.csv")}
    if not expected or expected != actual:
        raise AssertionError(f"Published table set mismatch: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    for name in sorted(expected):
        left = pd.read_csv(published / name, float_precision="round_trip")
        right = pd.read_csv(generated / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(left, right, check_exact=False,
                                      rtol=1e-12, atol=1e-8, obj=name)
        print(f"Matched published table: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_data", type=Path, help="Training snapshot directory")
    parser.add_argument("validation_data", type=Path, help="Validation snapshot directory")
    parser.add_argument("--reference-training-reports", type=Path)
    parser.add_argument("--reference-validation-reports", type=Path)
    args = parser.parse_args()
    if bool(args.reference_training_reports) != bool(args.reference_validation_reports):
        parser.error("Provide both reference report directories or neither.")
    if args.reference_training_reports:
        report_files(args.reference_training_reports)
        report_files(args.reference_validation_reports)
    train = run(args.training_data.resolve(), "2005-03-31", "2015-03-30",
                ["1d", "1W"], [50, 100, 200], [5., 7., 10., 15.],
                [.03, .05, .07, .10, .15, .20])
    grid = summary(train)
    eligible = grid.loc[~((grid["timeframe"] == "1W") & (grid["ma_window"] == 200))]
    best = eligible.sort_values("final_portfolio_after_tax_usd", ascending=False).iloc[0]
    check_setup(best)
    check_metrics(train, best, "train")
    validation = run(args.validation_data.resolve(), "2015-03-31", "2026-07-17",
                     [best["timeframe"]], [int(best["ma_window"])],
                     [float(best["threshold_pct"])], [float(best["allocation_fraction"])])
    result = summary(validation)
    if len(result) != 1:
        raise AssertionError("Expected one validation configuration")
    check_setup(result.iloc[0])
    check_metrics(validation, result.iloc[0], "validation")
    # Rebuild aggregate outputs from this execution and compare to published tables.
    from tempfile import TemporaryDirectory
    if __package__:
        from .export_portfolio_results import export
    else:
        from export_portfolio_results import export
    published = Path(__file__).resolve().parents[1] / "results"
    with TemporaryDirectory() as tmp:
        generated = Path(tmp)
        export(train, validation, generated)
        compare_published_tables(published, generated)
    if args.reference_training_reports:
        compare_reports(args.reference_training_reports, train)
        compare_reports(args.reference_validation_reports, validation)
    print("Historical verification passed: published result tables match within numerical precision.")


if __name__ == "__main__":
    main()
