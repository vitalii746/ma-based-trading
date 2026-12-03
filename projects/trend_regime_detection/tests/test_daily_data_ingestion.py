import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trend_regime_detection.daily_data_ingestion import (  # noqa: E402
    download_daily_universe_history,
    filter_daily_history,
    load_universe_symbols,
    normalize_yahoo_symbol,
)


class DailyDataIngestionTests(unittest.TestCase):
    def test_normalize_yahoo_symbol(self) -> None:
        self.assertEqual(normalize_yahoo_symbol("AAPL.US"), "AAPL")
        self.assertEqual(normalize_yahoo_symbol("BRK.B.US"), "BRK-B")
        self.assertEqual(normalize_yahoo_symbol("BP.UK"), "BP.L")
        self.assertEqual(normalize_yahoo_symbol("DTE.DE"), "DTE.DE")

    def test_filter_daily_history_keeps_requested_window(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2006-01-02", "2006-01-03", "2006-01-04"]),
                "open": [1.0, 2.0, 3.0],
                "high": [1.1, 2.1, 3.1],
                "low": [0.9, 1.9, 2.9],
                "close": [1.05, 2.05, 3.05],
                "volume": [100, 200, 300],
            }
        )
        filtered = filter_daily_history(frame, "2006-01-03", "2006-01-04")
        self.assertEqual(list(filtered["close"]), [2.05, 3.05])

    def test_load_universe_symbols_sorts_by_rank_and_limits_rows(self) -> None:
        with TemporaryDirectory() as temp_dir:
            universe_csv = Path(temp_dir) / "universe.csv"
            universe_csv.write_text(
                "rank,symbol,name\n"
                "2,MSFT.US,Microsoft\n"
                "1,AAPL.US,Apple\n"
                "3,BRK.B.US,Berkshire\n"
            )

            universe = load_universe_symbols(universe_csv, top_n=2)
            self.assertEqual(list(universe["symbol"]), ["AAPL.US", "MSFT.US"])
            self.assertEqual(list(universe["rank"]), [1, 2])

    def test_download_daily_universe_history_writes_manifest_and_symbol_csv(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            universe_csv = temp_path / "universe.csv"
            universe_csv.write_text("rank,symbol\n1,AAPL.US\n")

            from trend_regime_detection import daily_data_ingestion as module  # noqa: E402

            def fake_fetch(symbol: str, start_date, end_date) -> pd.DataFrame:
                self.assertEqual(symbol, "AAPL")
                self.assertEqual(str(start_date), "2006-01-01 00:00:00")
                self.assertEqual(str(end_date), "2006-01-31 00:00:00")
                return pd.DataFrame(
                    {
                        "date": pd.to_datetime(["2006-01-02", "2006-01-03"]),
                        "open": [10.0, 11.0],
                        "high": [10.5, 11.5],
                        "low": [9.5, 10.5],
                        "close": [10.2, 11.2],
                        "volume": [1000, 2000],
                    }
                )

            original_fetch = module.fetch_yahoo_daily_history
            module.fetch_yahoo_daily_history = fake_fetch
            try:
                summary = download_daily_universe_history(
                    universe_csv=universe_csv,
                    output_root=temp_path,
                    start_date=pd.Timestamp("2006-01-01"),
                    end_date=pd.Timestamp("2006-01-31"),
                    top_n=1,
                    source_name="yahoo",
                    overwrite=True,
                )
            finally:
                module.fetch_yahoo_daily_history = original_fetch

            self.assertEqual(summary.iloc[0]["universe_size"], 1)
            self.assertEqual(summary.iloc[0]["downloaded"], 1)

            run_dir = Path(summary.iloc[0]["run_dir"])
            self.assertTrue((run_dir / "download_manifest.csv").exists())
            self.assertTrue((run_dir / "raw" / "AAPL.US.csv").exists())
            written = pd.read_csv(run_dir / "raw" / "AAPL.US.csv")
            self.assertEqual(list(written["close"]), [10.2, 11.2])


if __name__ == "__main__":
    unittest.main()
