import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trend_regime_detection.signals import (
    add_cross_signal,
    add_moving_average,
    add_threshold_signal,
    classify_trend,
    momentum,
    moving_average,
)


class SignalTests(unittest.TestCase):
    def test_moving_average(self) -> None:
        result = moving_average([1, 2, 3, 4, 5], window=2)
        self.assertEqual(result, 4.5)

    def test_momentum_positive(self) -> None:
        result = momentum([100, 102, 103, 106], lookback=2)
        self.assertEqual(result, 4)

    def test_classify_trend_bullish(self) -> None:
        prices = list(range(1, 101))
        result = classify_trend(prices, short_window=10, long_window=30, momentum_lookback=5)
        self.assertEqual(result, "bullish")

    def test_classify_trend_bearish(self) -> None:
        prices = list(range(100, 0, -1))
        result = classify_trend(prices, short_window=10, long_window=30, momentum_lookback=5)
        self.assertEqual(result, "bearish")

    def test_add_cross_signal_detects_buy(self) -> None:
        frame = pd.DataFrame(
            {
                "close": [9.0, 9.5, 10.5],
                "ma_2": [10.0, 10.0, 10.0],
            }
        )
        result = add_cross_signal(frame, "ma_2")
        self.assertEqual(result.iloc[-1]["signal"], "buy")

    def test_threshold_signal_detects_buy_above_upper_band(self) -> None:
        for threshold_pct in [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 50.0]:
            with self.subTest(threshold_pct=threshold_pct):
                base_price = 100.0
                threshold_multiplier = 1 + threshold_pct / 100
                frame = pd.DataFrame(
                    {
                        "close": [base_price, base_price * threshold_multiplier + 0.01],
                        "ma_2": [base_price, base_price],
                    }
                )

                result = add_threshold_signal(frame, "ma_2", threshold_pct)
                self.assertEqual(result.iloc[-1]["signal"], "buy")

    def test_threshold_signal_holds_when_above_base_but_below_upper_band(self) -> None:
        for threshold_pct in [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 50.0]:
            with self.subTest(threshold_pct=threshold_pct):
                base_price = 100.0
                threshold_multiplier = 1 + threshold_pct / 100
                frame = pd.DataFrame(
                    {
                        "close": [base_price, base_price * (1 + (threshold_multiplier - 1) / 2)],
                        "ma_2": [base_price, base_price],
                    }
                )

                result = add_threshold_signal(frame, "ma_2", threshold_pct)
                self.assertEqual(result.iloc[-1]["signal"], "hold")

    def test_threshold_signal_detects_sell_below_lower_band(self) -> None:
        for threshold_pct in [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 50.0]:
            with self.subTest(threshold_pct=threshold_pct):
                base_price = 100.0
                threshold_multiplier = 1 + threshold_pct / 100
                frame = pd.DataFrame(
                    {
                        "close": [base_price, base_price / threshold_multiplier - 0.01],
                        "ma_2": [base_price, base_price],
                    }
                )

                result = add_threshold_signal(frame, "ma_2", threshold_pct)
                self.assertEqual(result.iloc[-1]["signal"], "sell")

    def test_threshold_signal_holds_when_below_base_but_above_lower_band(self) -> None:
        for threshold_pct in [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 50.0]:
            with self.subTest(threshold_pct=threshold_pct):
                base_price = 100.0
                threshold_multiplier = 1 + threshold_pct / 100
                frame = pd.DataFrame(
                    {
                        "close": [base_price, (base_price + base_price / threshold_multiplier) / 2],
                        "ma_2": [base_price, base_price],
                    }
                )

                result = add_threshold_signal(frame, "ma_2", threshold_pct)
                self.assertEqual(result.iloc[-1]["signal"], "hold")

    def test_zero_threshold_matches_previous_cross_signal_behavior(self) -> None:
        frame = pd.DataFrame(
            {
                "close": [10.0, 9.0, 11.0, 12.0, 10.0, 8.0, 9.0, 12.0],
                "ma_2": [10.0] * 8,
            }
        )

        old_result = add_cross_signal(frame, "ma_2")
        new_result = add_threshold_signal(frame, "ma_2", threshold_pct=0.0)

        self.assertEqual(list(new_result["signal"]), list(old_result["signal"]))

    def test_add_moving_average_creates_column(self) -> None:
        frame = pd.DataFrame({"close": [1.0, 2.0, 3.0]})
        result = add_moving_average(frame, window=2)
        self.assertIn("ma_2", result.columns)


if __name__ == "__main__":
    unittest.main()
