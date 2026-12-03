"""Download daily OHLCV history for a point-in-time stock universe."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trend_regime_detection.daily_data_ingestion import download_daily_universe_history


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the ingestion job."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--universe-csv",
        required=True,
        help="CSV with at least a symbol column, optionally rank, for the universe to download.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parent / "data" / "raw"),
        help="Directory where timestamped raw-data runs are written.",
    )
    parser.add_argument(
        "--start-date",
        default="2006-01-01",
        help="Start date in YYYY-MM-DD format. Defaults to 2006-01-01.",
    )
    parser.add_argument(
        "--end-date",
        default=date.today().isoformat(),
        help="End date in YYYY-MM-DD format. Defaults to today.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=1000,
        help="Maximum number of symbols to ingest from the universe CSV.",
    )
    parser.add_argument(
        "--source",
        default="yahoo",
        choices=["yahoo", "stooq"],
        help="Daily price source to use. Defaults to Yahoo Finance.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if the target CSV already exists.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Run the ingestion job and print a short timing line."""

    args = parse_args(argv)
    start = time.perf_counter()
    summary = download_daily_universe_history(
        universe_csv=Path(args.universe_csv),
        output_root=Path(args.output_root),
        start_date=datetime.fromisoformat(args.start_date),
        end_date=datetime.fromisoformat(args.end_date),
        top_n=args.top_n,
        source_name=args.source,
        overwrite=args.overwrite,
    )
    elapsed = time.perf_counter() - start
    run_dir = Path(summary.iloc[0]["run_dir"])
    print(f"\nrun_daily_data_ingestion.py completed in {elapsed:.1f}s")
    print(f"Daily data written to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
