"""Build a historical market-cap universe and download daily OHLCV history."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trend_regime_detection.daily_data_ingestion import download_daily_universe_history
from trend_regime_detection.ft_global500_universe import (
    build_company_code_lookup,
    build_reference_universe,
    fetch_ft_snapshot_ranking,
    save_reference_universe,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the reference-universe workflow."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot-year",
        type=int,
        default=2005,
        choices=[2005, 2015],
        help="Historical market-cap snapshot year to use. Supported values are 2005 and 2015.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=500,
        help="Number of ranked companies to keep from the historical snapshot.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parent / "data" / "raw"),
        help="Directory where timestamped runs are written.",
    )
    parser.add_argument(
        "--start-date",
        help="Start date in YYYY-MM-DD format. Defaults to the snapshot date.",
    )
    parser.add_argument(
        "--end-date",
        default=date.today().isoformat(),
        help="End date in YYYY-MM-DD format. Defaults to today.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if the target CSV already exists.",
    )
    parser.add_argument(
        "--current-ranking-pages",
        type=int,
        default=10,
        help="Maximum CompaniesMarketCap pages to use for ticker lookup.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Build the reference universe and download daily history."""

    args = parse_args(argv)
    start = time.perf_counter()

    snapshot_frame = fetch_ft_snapshot_ranking(snapshot_year=args.snapshot_year)
    company_code_lookup = build_company_code_lookup(max_pages=args.current_ranking_pages)
    universe = build_reference_universe(
        snapshot_frame=snapshot_frame,
        company_code_lookup=company_code_lookup,
        top_n=args.top_n,
    )

    output_root = Path(args.output_root)
    run_dir = output_root / f"historical_reference_{args.snapshot_year}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)

    universe_csv = run_dir / "historical_reference_universe.csv"
    save_reference_universe(universe, universe_csv)

    start_date = (
        datetime.fromisoformat(args.start_date)
        if args.start_date is not None
        else datetime.fromisoformat(f"{args.snapshot_year}-03-31")
    )
    summary = download_daily_universe_history(
        universe_csv=universe_csv,
        output_root=run_dir,
        start_date=start_date,
        end_date=datetime.fromisoformat(args.end_date),
        top_n=None,
        source_name="yahoo",
        overwrite=args.overwrite,
    )

    elapsed = time.perf_counter() - start
    download_run_dir = Path(summary.iloc[0]["run_dir"])
    print(f"\nrun_reference_universe_download.py completed in {elapsed:.1f}s")
    print(f"Reference universe saved to {universe_csv}")
    print(f"Daily data written to {download_run_dir}")
    return download_run_dir


if __name__ == "__main__":
    main()
