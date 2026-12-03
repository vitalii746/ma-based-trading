import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trend_regime_detection.reporting import write_runtime_metadata


class ReportingTests(unittest.TestCase):
    def test_write_runtime_metadata_saves_csv_and_summary_line(self) -> None:
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            summary_path = output_dir / "summary_20240101_000000.md"
            summary_path.write_text(
                "# Trend Regime Backtest Summary\n\n"
                "- Generated at: 2024-01-01 00:00:00\n"
                "- Symbols tested: 2\n"
            )

            write_runtime_metadata(output_dir, 12.34)

            runtime_files = list(output_dir.glob("run_runtime_*.csv"))
            self.assertEqual(len(runtime_files), 1)
            self.assertEqual(runtime_files[0].read_text(), "runtime_seconds\n12.3\n")

            lines = summary_path.read_text().splitlines()
            self.assertIn("- Runtime seconds: 12.3", lines)
            self.assertLess(
                lines.index("- Runtime seconds: 12.3"),
                lines.index("- Symbols tested: 2"),
            )


if __name__ == "__main__":
    unittest.main()
