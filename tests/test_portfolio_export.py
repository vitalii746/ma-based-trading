"""Offline regression test for the aggregate historical artifact export."""
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from scripts import export_portfolio_results as exporter


class PortfolioExportTests(unittest.TestCase):
    def test_export_contains_only_aggregate_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, validation, out = [root / name for name in ("train", "validation", "results")]
            for folder in (train, validation):
                folder.mkdir()
            rows = []
            for frame, ma in itertools.product(["1d", "1W"], [50, 100, 200]):
                row = dict.fromkeys(exporter.COLS, 1)
                row.update(timeframe=frame, ma_window=ma, threshold_pct=10.0,
                           leverage=10.0, allocation_fraction=.03,
                           final_portfolio_after_tax_usd=1000 + ma)
                rows.append(row)
            grid = pd.DataFrame(rows)
            selected = grid[(grid.timeframe == "1d") & (grid.ma_window == 200)].copy()
            selected[exporter.VALUE] = 13436.07
            annual = selected[["timeframe", "ma_window", "threshold_pct", "allocation_fraction", "leverage"]].copy()
            annual["tax_year"] = 2026
            annual["realized_pnl_usd"] = 200
            annual["tax_due_usd"] = 40
            for folder, table in [(train, grid), (validation, selected)]:
                table.to_csv(folder / f"{exporter.SUMMARY}_fixture.csv", index=False)
                annual.to_csv(folder / "taxed_annual_tax_by_strategy_fixture.csv", index=False)
                pd.DataFrame({"final_value_usd": [1200], "symbol": ["PRIVATE_TEST_SYMBOL"]}).to_csv(folder / "equal_weight_buy_hold_baseline_fixture.csv", index=False)
                pd.DataFrame({"final_value_usd": [1300]}).to_csv(folder / "cagr_baseline_fixture.csv", index=False)
            with patch.object(exporter, "report_files", side_effect=lambda folder: range(103 if folder == train else 109)), patch.object(exporter, "check_metrics"):
                exporter.export(train, validation, out)
            self.assertEqual(len(list(out.iterdir())), 10)
            self.assertEqual(len(pd.read_csv(out / "training_parameter_grid.csv")), 5)
            self.assertEqual(len(pd.read_csv(out / "supplementary_training_configurations.csv")), 1)
            self.assertEqual(len(pd.read_csv(out / "validation_strategy.csv")), 1)
            for path in out.glob("*.csv"):
                self.assertNotIn("PRIVATE_TEST_SYMBOL", path.read_text())
                self.assertNotIn("symbol", pd.read_csv(path).columns)
            self.assertEqual(len(list(out.glob("*.png"))), 2)
            self.assertEqual(len(list(out.glob("*.svg"))), 1)


if __name__ == "__main__":
    unittest.main()
