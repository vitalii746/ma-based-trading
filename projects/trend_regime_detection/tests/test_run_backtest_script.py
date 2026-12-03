import sys
from pathlib import Path
import unittest
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import run_backtest


class RunBacktestScriptTests(unittest.TestCase):
    def test_leverage_default_is_five(self) -> None:
        self.assertEqual(run_backtest.LEVERAGE, 5.0)
        self.assertEqual(run_backtest.LEVERAGES, [3.0, 5.0, 7.0])
        self.assertEqual(run_backtest.HOURLY_DATASET, "hourly")
        self.assertEqual(run_backtest.DAILY_REFERENCE_DATASET, "daily-reference")
        self.assertEqual(run_backtest.DAILY_REFERENCE_TIMEFRAMES, ["1d", "1W"])

    def test_fee_and_capital_defaults_match_training_run(self) -> None:
        self.assertEqual(run_backtest.FEE, 0.003)
        self.assertEqual(run_backtest.TRADE_CAPITAL_USD, 1_000.0)
        self.assertEqual(run_backtest.INITIAL_CASH_USD, 1_000.0)
        self.assertEqual(run_backtest.OPPORTUNITY_ALLOCATION_FRACTION, 0.10)
        self.assertEqual(run_backtest.OPPORTUNITY_ALLOCATION_FRACTIONS, [0.03, 0.05, 0.10, 0.20])
        self.assertEqual(run_backtest.TAX_RESIDENCE, "DE")
        self.assertEqual(run_backtest.TAX_RATE, 0.26375)
        self.assertEqual(run_backtest.ANNUAL_ALLOWANCE_EUR, 0.0)
        self.assertEqual(run_backtest.INSTRUMENT_TYPE, "knockout_certificate")
        self.assertEqual(run_backtest.BASELINE_ANNUAL_CAGR, 0.10)

    def test_config_thresholds_include_supported_values(self) -> None:
        self.assertEqual(
            run_backtest.ROLLING_THRESHOLD_PCTS,
            [0.0, 1.0, 2.0, 3.0, 5.0, 10.0],
        )

    def test_cli_threshold_pct_overrides_config(self) -> None:
        args = run_backtest.parse_args(["--threshold-pct", "1", "--threshold-pct", "10"])
        self.assertEqual(args.threshold_pcts, [1.0, 10.0])

    def test_cli_leverage_and_allocation_overrides_config(self) -> None:
        args = run_backtest.parse_args(
            [
                "--leverage",
                "3",
                "--leverage",
                "7",
                "--allocation-fraction",
                "0.05",
                "--allocation-fraction",
                "0.2",
            ]
        )
        self.assertEqual(args.leverages, [3.0, 7.0])
        self.assertEqual(args.allocation_fractions, [0.05, 0.2])

    def test_cli_timeframe_and_ma_window_overrides_config(self) -> None:
        args = run_backtest.parse_args(
            [
                "--timeframe",
                "4h",
                "--timeframe",
                "1W",
                "--ma-window",
                "50",
                "--ma-window",
                "100",
            ]
        )
        self.assertEqual(args.timeframes, ["4h", "1W"])
        self.assertEqual(args.ma_windows, [50, 100])

    def test_cli_tax_and_cagr_overrides_config(self) -> None:
        args = run_backtest.parse_args(
            [
                "--start-date",
                "2006-01-01",
                "--end-date",
                "2014-12-31",
                "--tax-rate",
                "0.25",
                "--annual-allowance-eur",
                "2000",
                "--tax-residence",
                "DE",
                "--instrument-type",
                "stock",
                "--baseline-annual-cagr",
                "0.08",
            ]
        )
        self.assertEqual(args.tax_rate, 0.25)
        self.assertEqual(args.annual_allowance_eur, 2000.0)
        self.assertEqual(args.tax_residence, "DE")
        self.assertEqual(args.instrument_type, "stock")
        self.assertEqual(args.baseline_annual_cagr, 0.08)
        self.assertEqual(args.start_date, "2006-01-01")
        self.assertEqual(args.end_date, "2014-12-31")

    def test_training_symbols_are_fixed_seed_sample_from_large_cap_universe(self) -> None:
        self.assertEqual(run_backtest.TRAINING_RANDOM_SEED, 42)
        self.assertEqual(len(run_backtest.LARGE_CAP_2006_UNIVERSE), 40)
        self.assertEqual(len(run_backtest.SYMBOLS), 20)
        self.assertTrue(set(run_backtest.SYMBOLS).issubset(run_backtest.LARGE_CAP_2006_UNIVERSE))
        self.assertEqual(run_backtest.MA_WINDOWS, [50, 100])

    def test_cli_symbol_overrides_config(self) -> None:
        args = run_backtest.parse_args(["--symbol", "XOM.US", "--symbol", "GE.US"])
        self.assertEqual(args.symbols, ["XOM.US", "GE.US"])

    def test_cli_daily_reference_dataset_defaults_to_daily_mode(self) -> None:
        args = run_backtest.parse_args(["--dataset", "daily-reference"])
        self.assertEqual(args.dataset, "daily-reference")
        self.assertIsNone(args.timeframes)
        self.assertIsNone(args.end_date)

    def test_daily_reference_run_rejects_intraday_timeframes(self) -> None:
        with self.assertRaises(ValueError):
            run_backtest.main(["--dataset", "daily-reference", "--timeframe", "4h"])

    def test_daily_reference_run_defaults_to_all_available_symbols(self) -> None:
        captured: dict[str, object] = {}

        def fake_run_with_timing(**kwargs):
            captured.update(kwargs)
            return Path("/tmp/daily-reference-output")

        with patch.object(run_backtest, "run_with_timing", side_effect=fake_run_with_timing):
            run_backtest.main(
                [
                    "--dataset",
                    "daily-reference",
                    "--timeframe",
                    "1d",
                    "--timeframe",
                    "1W",
                    "--ma-window",
                    "50",
                    "--threshold-pct",
                    "1",
                    "--leverage",
                    "7",
                    "--allocation-fraction",
                    "0.2",
                ]
            )

        self.assertIsNone(captured["symbols"])
        self.assertEqual(captured["dataset_kind"], "daily-reference")


if __name__ == "__main__":
    unittest.main()
