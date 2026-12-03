import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trend_regime_detection.baseline import (
    build_cagr_baseline,
    build_equal_weight_buy_hold_baseline,
)


class BaselineTests(unittest.TestCase):
    def test_equal_weight_buy_hold_splits_capital_and_holds(self) -> None:
        frames = {
            "AAA.US": pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2023-12-31", "2024-01-01", "2024-01-02"]),
                    "open": [8.0, 10.0, 20.0],
                    "close": [8.0, 12.0, 20.0],
                }
            ),
            "BBB.US": pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                    "open": [20.0, 10.0],
                    "close": [18.0, 10.0],
                }
            ),
        }

        baseline = build_equal_weight_buy_hold_baseline(
            frames,
            total_capital_usd=100.0,
            start_date=pd.Timestamp("2024-01-01"),
        )

        self.assertEqual(len(baseline), 2)
        self.assertEqual(float(baseline["allocation_usd"].sum()), 100.0)
        self.assertEqual(float(baseline["final_value_usd"].sum()), 125.0)
        self.assertEqual(float(baseline["pnl_usd"].sum()), 25.0)

        aaa = baseline.loc[baseline["symbol"] == "AAA.US"].iloc[0]
        self.assertEqual(aaa["entry_time"], "2024-01-01 00:00:00")
        self.assertEqual(aaa["allocation_usd"], 50.0)
        self.assertEqual(aaa["final_value_usd"], 100.0)
        self.assertEqual(aaa["return_pct"], 100.0)

    def test_equal_weight_buy_hold_skips_non_positive_entry_prices(self) -> None:
        frames = {
            "BAD.US": pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                    "open": [0.0, 10.0],
                    "close": [1.0, 10.0],
                }
            ),
            "GOOD.US": pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                    "open": [10.0, 12.0],
                    "close": [11.0, 12.0],
                }
            ),
        }

        baseline = build_equal_weight_buy_hold_baseline(
            frames,
            total_capital_usd=100.0,
            start_date=pd.Timestamp("2024-01-01"),
        )

        self.assertEqual(list(baseline["symbol"]), ["GOOD.US"])
        self.assertEqual(float(baseline["allocation_usd"].sum()), 100.0)
        self.assertEqual(float(baseline["final_value_usd"].sum()), 120.0)

    def test_cagr_baseline_compounds_over_elapsed_years(self) -> None:
        baseline = build_cagr_baseline(
            initial_value_usd=1_000.0,
            start_time=pd.Timestamp("2024-01-01"),
            end_time=pd.Timestamp("2025-01-01 06:00:00"),
            annual_cagr=0.10,
        )

        row = baseline.iloc[0]
        self.assertAlmostEqual(row["elapsed_years"], 1.002738, places=6)
        self.assertAlmostEqual(row["final_value_usd"], 1100.29, places=2)
        self.assertAlmostEqual(row["return_pct"], 10.0287, places=4)


if __name__ == "__main__":
    unittest.main()
