import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from trend_regime_detection.daily_reference_data import (  # noqa: E402
    list_daily_reference_symbols,
    load_daily_reference_history,
    load_daily_reference_universe,
    materialize_daily_reference_data_source,
    resolve_daily_reference_file_symbol,
)
from trend_regime_detection.pipeline import load_daily_requested_frames  # noqa: E402
from trend_regime_detection.resample import resample_daily_to_weekly  # noqa: E402


def _write_daily_csv(path: Path, rows: list[tuple[str, float, float, float, float, int]]) -> None:
    frame = pd.DataFrame(
        rows,
        columns=["date", "open", "high", "low", "close", "volume"],
    )
    frame.to_csv(path, index=False)


def _build_daily_reference_dataset(temp_dir: str) -> Path:
    data_source = Path(temp_dir) / "historical_reference_2005_20250101_120000"
    raw_dir = data_source / "daily_stock_history_20250101_120000" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    (data_source / "historical_reference_universe.csv").write_text(
        "market_cap_rank,symbol,source_symbol,company_code,country\n"
        "1,AIG.US,AIG,AIG,US\n"
        "2,,MCD,MCD,US\n"
        "3,BRK-B.US,BRK-B,BRK-B,US\n"
    )

    _write_daily_csv(
        raw_dir / "AIG.US.csv",
        [("2005-03-31", 10.0, 10.5, 9.5, 10.2, 1000)],
    )
    _write_daily_csv(
        raw_dir / "MCD.csv",
        [
            ("2005-03-31", 31.6, 31.6, 31.09, 31.14, 5400600),
            ("2005-04-01", 31.2, 31.52, 30.88, 31.00, 4399000),
            ("2005-04-04", 31.07, 31.14, 30.65, 30.99, 5859300),
            ("2005-04-05", 31.00, 31.20, 30.80, 31.05, 4800000),
            ("2005-04-06", 31.10, 31.40, 30.90, 31.30, 5100000),
        ],
    )
    _write_daily_csv(
        raw_dir / "BRK-B.US.csv",
        [("2005-03-31", 57.66, 57.70, 56.96, 57.12, 995000)],
    )

    return data_source


def _build_backfill_sources(temp_dir: str) -> tuple[Path, Path]:
    base_source = Path(temp_dir) / "historical_reference_2015_000001"
    base_raw_dir = base_source / "daily_stock_history_2015" / "raw"
    base_raw_dir.mkdir(parents=True, exist_ok=True)
    (base_source / "historical_reference_universe.csv").write_text(
        "market_cap_rank,symbol,source_symbol,company_code,country\n"
        "1,AIG.US,AIG,AIG,US\n"
        "2,DELL.US,DELL,DELL,US\n"
    )
    _write_daily_csv(
        base_raw_dir / "AIG.US.csv",
        [("2015-03-31", 10.0, 10.5, 9.5, 10.2, 1000)],
    )

    donor_source = Path(temp_dir) / "historical_reference_2005_000001"
    donor_raw_dir = donor_source / "daily_stock_history_2005" / "raw"
    donor_raw_dir.mkdir(parents=True, exist_ok=True)
    (donor_source / "historical_reference_universe.csv").write_text(
        "market_cap_rank,symbol,source_symbol,company_code,country\n"
        "1,DELL.US,DELL,DELL,US\n"
    )
    _write_daily_csv(
        donor_raw_dir / "DELL.US.csv",
        [("2005-03-31", 20.0, 20.5, 19.5, 20.2, 2000)],
    )

    return base_source, donor_source


class DailyReferenceDataTests(unittest.TestCase):
    def test_universe_lists_requested_symbols_and_file_aliases(self) -> None:
        with TemporaryDirectory() as temp_dir:
            data_source = _build_daily_reference_dataset(temp_dir)

            universe = load_daily_reference_universe(data_source)
            self.assertEqual(
                list(universe["requested_symbol"]),
                ["AIG.US", "MCD.US", "BRK.B.US"],
            )
            self.assertEqual(list_daily_reference_symbols(data_source), ["AIG.US", "MCD.US", "BRK.B.US"])
            self.assertEqual(resolve_daily_reference_file_symbol(data_source, "MCD.US"), "MCD")
            self.assertEqual(
                resolve_daily_reference_file_symbol(data_source, "BRK.B.US"),
                "BRK-B.US",
            )

    def test_load_daily_reference_history_uses_requested_symbol(self) -> None:
        with TemporaryDirectory() as temp_dir:
            data_source = _build_daily_reference_dataset(temp_dir)

            frame = load_daily_reference_history(
                data_source,
                "MCD.US",
                start_date=pd.Timestamp("2005-04-01"),
                end_date=pd.Timestamp("2005-04-04"),
            )

            self.assertEqual(list(frame["symbol"]), ["MCD.US", "MCD.US"])
            self.assertEqual(list(frame["timeframe"]), ["1d", "1d"])
            self.assertEqual(list(frame["close"]), [31.0, 30.99])

    def test_resample_daily_to_weekly_aggregates_ohlcv(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2005-04-04",
                        "2005-04-05",
                        "2005-04-06",
                        "2005-04-07",
                        "2005-04-08",
                    ]
                ),
                "open": [31.07, 31.00, 31.10, 31.20, 31.30],
                "high": [31.14, 31.20, 31.40, 31.45, 31.60],
                "low": [30.65, 30.80, 30.90, 30.85, 30.95],
                "close": [30.99, 31.05, 31.30, 31.40, 31.55],
                "volume": [5859300, 4800000, 5100000, 4700000, 5200000],
                "symbol": ["MCD.US"] * 5,
            }
        )

        weekly = resample_daily_to_weekly(frame)

        self.assertEqual(len(weekly), 1)
        self.assertEqual(weekly.iloc[0]["datetime"], pd.Timestamp("2005-04-08"))
        self.assertEqual(weekly.iloc[0]["open"], 31.07)
        self.assertEqual(weekly.iloc[0]["high"], 31.6)
        self.assertEqual(weekly.iloc[0]["low"], 30.65)
        self.assertEqual(weekly.iloc[0]["close"], 31.55)
        self.assertEqual(weekly.iloc[0]["volume"], 25659300)
        self.assertEqual(weekly.iloc[0]["timeframe"], "W1")

    def test_pipeline_loader_supports_daily_and_weekly_only(self) -> None:
        with TemporaryDirectory() as temp_dir:
            data_source = _build_daily_reference_dataset(temp_dir)

            frames, baseline = load_daily_requested_frames(
                data_source=data_source,
                symbol="MCD.US",
                timeframes=["1d", "1W"],
                start_date=pd.Timestamp("2005-03-31"),
                end_date=pd.Timestamp("2005-04-06"),
            )

            self.assertEqual(set(frames), {"1d", "1W"})
            self.assertEqual(len(baseline), 5)
            self.assertEqual(frames["1d"].iloc[0]["symbol"], "MCD.US")
            self.assertEqual(frames["1W"].iloc[0]["symbol"], "MCD.US")

            with self.assertRaises(ValueError):
                load_daily_requested_frames(
                    data_source=data_source,
                    symbol="MCD.US",
                    timeframes=["4h"],
                    start_date=pd.Timestamp("2005-03-31"),
                    end_date=pd.Timestamp("2005-04-06"),
                )

    def test_materialize_daily_reference_data_source_backfills_missing_symbols(self) -> None:
        with TemporaryDirectory() as temp_dir:
            base_source, donor_source = _build_backfill_sources(temp_dir)

            target_source, copied_symbols, missing_symbols = materialize_daily_reference_data_source(
                base_data_source=base_source,
                requested_symbols=["AIG.US", "DELL.US"],
                donor_data_sources=[donor_source],
                output_root=Path(temp_dir),
                output_name="historical_reference_2015_backfilled",
            )

            self.assertEqual(copied_symbols, ["DELL.US"])
            self.assertEqual(missing_symbols, [])
            universe = load_daily_reference_universe(target_source)
            self.assertEqual(list(universe["requested_symbol"]), ["AIG.US", "DELL.US"])
            self.assertEqual(resolve_daily_reference_file_symbol(target_source, "DELL.US"), "DELL.US")


if __name__ == "__main__":
    unittest.main()
