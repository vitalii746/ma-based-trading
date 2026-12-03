"""Verify the published aggregate selection grid against the archived outcome."""
import itertools
import unittest
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"

class PublishedResultsTests(unittest.TestCase):
    def test_grid_and_optimum(self):
        grid = pd.read_csv(ROOT / "training_parameter_grid.csv")
        extra = pd.read_csv(ROOT / "supplementary_training_configurations.csv")
        keys = ["timeframe", "ma_window", "threshold_pct", "allocation_fraction"]
        expected = {(tf, ma, k, a) for tf, ma in [("1d",50),("1d",100),("1d",200),("1W",50),("1W",100)]
                    for k, a in itertools.product([5,7,10,15],[.03,.05,.07,.10,.15,.20])}
        self.assertEqual(len(grid), 120)
        self.assertEqual(set(grid[keys].itertuples(index=False, name=None)), expected)
        self.assertEqual(len(extra), 24)
        self.assertTrue((extra["timeframe"] == "1W").all() and (extra["ma_window"] == 200).all())
        best = grid.loc[grid["final_portfolio_after_tax_usd"].idxmax()]
        self.assertEqual(tuple(best[k] for k in keys), ("1d",200,10,.03))
        self.assertAlmostEqual(best["final_portfolio_after_tax_usd"], 1698.73, places=2)
        self.assertEqual(best["completed_trades"], 248)
        val = pd.read_csv(ROOT / "validation_strategy.csv")
        self.assertEqual(len(val), 1)
        self.assertEqual(tuple(val.iloc[0][k] for k in keys), tuple(best[k] for k in keys))
        self.assertAlmostEqual(val.iloc[0]["final_portfolio_after_tax_usd"], 13436.07, places=2)
        self.assertEqual(val.iloc[0]["completed_trades"], 297)

if __name__ == "__main__":
    unittest.main()
