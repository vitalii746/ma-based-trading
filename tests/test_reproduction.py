"""Tests for comparing reference and regenerated backtest reports."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.reproduce_top50 import compare_reports, compare_published_tables

class CompareReportsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old = Path(self.temp.name) / "old"
        self.new = Path(self.temp.name) / "new"
        self.old.mkdir()
        self.new.mkdir()
        (self.old / "trades_20250101_120000.csv").write_text("symbol,value\nABC,123.456\n")
        (self.new / "trades_20250102_120000.csv").write_text("symbol,value\nABC,123.456\n")

    def test_equal_with_different_timestamps_and_runtime(self):
        (self.new / "run_runtime_20250102_120000.csv").write_text("runtime_seconds\n1\n")
        compare_reports(self.old, self.new)

    def test_changed_number_fails(self):
        (self.new / "trades_20250102_120000.csv").write_text("symbol,value\nABC,123.457\n")
        with self.assertRaises(AssertionError):
            compare_reports(self.old, self.new)

    def test_missing_report_fails(self):
        (self.old / "baseline_20250101_120000.csv").write_text("value\n10\n")
        with self.assertRaises(AssertionError):
            compare_reports(self.old, self.new)

class PublishedTableComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.published = Path(self.temp.name) / "published"
        self.generated = Path(self.temp.name) / "generated"
        self.published.mkdir()
        self.generated.mkdir()
        (self.published / "grid.csv").write_text("value\n1.25\n")
        (self.generated / "grid.csv").write_text("value\n1.25\n")

    def test_equal_tables_pass(self):
        compare_published_tables(self.published, self.generated)

    def test_changed_value_fails(self):
        (self.generated / "grid.csv").write_text("value\n1.26\n")
        with self.assertRaises(AssertionError):
            compare_published_tables(self.published, self.generated)

    def test_missing_table_fails(self):
        (self.generated / "grid.csv").unlink()
        with self.assertRaises(AssertionError):
            compare_published_tables(self.published, self.generated)


if __name__ == "__main__":
    unittest.main()
