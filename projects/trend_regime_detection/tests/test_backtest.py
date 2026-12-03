import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trend_regime_detection.backtest import run_symbol_backtests, simulate_ma_strategy
from trend_regime_detection.engine import simulate_signal_strategy
from trend_regime_detection.pipeline import select_symbols


class BacktestTests(unittest.TestCase):
    def test_select_symbols_raises_for_missing_requested_symbols(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "Requested symbols are missing from the dataset: HSBC.US, TM.US",
        ):
            select_symbols(
                all_symbols=["MSFT.US", "C.US", "BAC.US", "PFE.US", "JNJ.US", "WMT.US"],
                requested_symbols=[
                    "MSFT.US",
                    "C.US",
                    "BAC.US",
                    "HSBC.US",
                    "TM.US",
                    "PFE.US",
                    "JNJ.US",
                    "WMT.US",
                ],
            )

    def test_strategy_starts_fully_invested_in_asset(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=5, freq="D"),
                "open": [10.0, 10.0, 10.0, 10.0, 12.0],
                "high": [10.0, 10.0, 10.0, 12.0, 12.0],
                "low": [10.0, 10.0, 10.0, 10.0, 12.0],
                "close": [10.0, 10.0, 10.0, 12.0, 12.0],
                "volume": [100, 100, 100, 100, 100],
            }
        )

        result = simulate_ma_strategy(frame, ma_window=2, initial_cash=100.0, fee=0.0)
        self.assertAlmostEqual(result["final_amount_usd"], 120.0, places=2)
        self.assertAlmostEqual(result["buy_and_hold_amount_usd"], 120.0, places=2)
        self.assertAlmostEqual(result["relative_to_buy_and_hold_pct"], 0.0, places=4)

    def test_signal_engine_executes_precomputed_strategy_signals(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=4, freq="D"),
                "open": [10.0, 10.0, 8.0, 8.0],
                "close": [10.0, 9.0, 8.0, 8.0],
                "custom_indicator": [50.0, 40.0, 30.0, 30.0],
                "signal": ["hold", "sell", "hold", "hold"],
            }
        )

        result = simulate_signal_strategy(
            frame,
            signal_value_column="custom_indicator",
            initial_cash=100.0,
            fee=0.0,
            return_history=True,
        )

        self.assertEqual(result["sell_trades"], 1)
        self.assertAlmostEqual(result["final_amount_usd"], 80.0, places=2)
        self.assertIn("custom_indicator", result["history"].columns)

    def test_sell_executes_on_next_open(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=5, freq="D"),
                "open": [10.0, 10.0, 9.0, 8.0, 8.0],
                "high": [10.0, 10.0, 9.0, 8.0, 8.0],
                "low": [10.0, 10.0, 9.0, 8.0, 8.0],
                "close": [10.0, 10.0, 9.0, 8.0, 8.0],
                "volume": [100, 100, 100, 100, 100],
            }
        )

        result = simulate_ma_strategy(frame, ma_window=2, initial_cash=100.0, fee=0.0)
        self.assertAlmostEqual(result["final_amount_usd"], 80.0, places=2)
        self.assertEqual(result["sell_trades"], 1)
        self.assertEqual(result["threshold_pct"], 0.0)

    def test_fee_reduces_final_amount(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=6, freq="D"),
                "open": [10.0, 10.0, 9.0, 11.0, 12.0, 12.0],
                "high": [10.0, 10.0, 9.0, 11.0, 12.0, 12.0],
                "low": [10.0, 10.0, 9.0, 11.0, 12.0, 12.0],
                "close": [10.0, 10.0, 9.0, 11.0, 12.0, 12.0],
                "volume": [100, 100, 100, 100, 100, 100],
            }
        )

        no_fee = simulate_ma_strategy(frame, ma_window=2, initial_cash=100.0, fee=0.0)
        with_fee = simulate_ma_strategy(frame, ma_window=2, initial_cash=100.0, fee=0.005)

        self.assertLess(with_fee["final_amount_usd"], no_fee["final_amount_usd"])
        self.assertLess(with_fee["relative_to_buy_and_hold_pct"], no_fee["relative_to_buy_and_hold_pct"])
        self.assertEqual(with_fee["fee"], 0.005)

    def test_history_contains_asset_weight(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=5, freq="D"),
                "open": [10.0, 10.0, 9.0, 11.0, 12.0],
                "high": [10.0, 10.0, 9.0, 11.0, 12.0],
                "low": [10.0, 10.0, 9.0, 11.0, 12.0],
                "close": [10.0, 10.0, 9.0, 11.0, 12.0],
                "volume": [100, 100, 100, 100, 100],
            }
        )

        result = simulate_ma_strategy(frame, ma_window=2, initial_cash=100.0, fee=0.0, return_history=True)
        history = result["history"]
        self.assertIn("asset_weight_pct", history.columns)
        self.assertEqual(len(history), len(frame))

    def test_simulation_start_date_uses_prior_history_for_ma_warmup(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2005-12-30",
                        "2005-12-31",
                        "2006-01-01",
                        "2006-01-02",
                    ]
                ),
                "open": [10.0, 11.0, 12.0, 12.0],
                "high": [10.0, 11.0, 12.0, 12.0],
                "low": [10.0, 11.0, 12.0, 12.0],
                "close": [10.0, 11.0, 12.0, 12.0],
                "volume": [100, 100, 100, 100],
            }
        )

        result = simulate_ma_strategy(
            frame,
            ma_window=3,
            initial_cash=120.0,
            fee=0.0,
            simulation_start_date=pd.Timestamp("2006-01-01"),
            return_history=True,
        )

        history = result["history"]
        self.assertEqual(result["start_date"], "2006-01-01 00:00:00")
        self.assertEqual(len(history), 2)
        self.assertAlmostEqual(history.iloc[0]["ma_3"], 11.0, places=6)

    def test_run_symbol_backtests_runs_each_requested_threshold(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=5, freq="D"),
                "open": [10.0, 10.0, 9.0, 11.0, 12.0],
                "high": [10.0, 10.0, 9.0, 11.0, 12.0],
                "low": [10.0, 10.0, 9.0, 11.0, 12.0],
                "close": [10.0, 10.0, 9.0, 11.0, 12.0],
                "volume": [100, 100, 100, 100, 100],
            }
        )

        results = run_symbol_backtests(
            symbol="TEST.US",
            timeframe_to_frame={"1d": frame},
            ma_windows=[2],
            threshold_pcts=[0.0, 5.0],
            initial_cash=100.0,
            fee=0.0,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual({result["threshold_pct"] for result in results}, {0.0, 5.0})


if __name__ == "__main__":
    unittest.main()
