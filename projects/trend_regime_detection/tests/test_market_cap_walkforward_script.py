import sys
from pathlib import Path
import unittest

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import run_market_cap_walkforward  # noqa: E402
import run_point_in_time_market_cap_walkforward  # noqa: E402


class MarketCapWalkforwardScriptTests(unittest.TestCase):
    def test_ma200_is_excluded_from_training_grid(self) -> None:
        self.assertEqual(run_market_cap_walkforward.MA_WINDOWS, [50, 100])
        self.assertNotIn(200, run_market_cap_walkforward.MA_WINDOWS)

    def test_point_in_time_runner_includes_ma200_in_training_grid(self) -> None:
        self.assertEqual(run_point_in_time_market_cap_walkforward.MA_WINDOWS, [50, 100, 200])
        self.assertIn(200, run_point_in_time_market_cap_walkforward.MA_WINDOWS)

    def test_point_in_time_runner_accepts_top_n_override(self) -> None:
        self.assertEqual(run_point_in_time_market_cap_walkforward.TOP_N, 20)
        args = run_point_in_time_market_cap_walkforward.parse_args(["--top-n", "100"])
        self.assertEqual(args.top_n, 100)


if __name__ == "__main__":
    unittest.main()
