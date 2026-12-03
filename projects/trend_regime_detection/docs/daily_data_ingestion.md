# Daily Stock Data Ingestion

This project downloads daily OHLCV history into a local raw-data folder
from Yahoo Finance via the `yfinance` Python library. The fetch path
uses `yf.Ticker(symbol).history(...)` under the hood.

## What it does

- reads a universe CSV with at least a `symbol` column
- optionally sorts by `rank`
- uses `source_symbol` when present, which is useful if the downloaded symbol
  format differs from the display symbol
- downloads daily OHLCV rows for each symbol
- trims the data to the requested date window
- writes one CSV per symbol plus a run manifest

## What it does not do

Daily price downloads do not reconstruct historical index membership or market-cap rankings. Supply a point-in-time universe file for the chosen snapshot date. The historical study uses FT Global 500 snapshots.

Recommended universe file columns:

- `rank`
- `symbol`
- `name`
- `market_cap`
- `source_date`

## Example

```bash
cd projects/trend_regime_detection
uv run --with yfinance python run_daily_data_ingestion.py \
  --universe-csv /path/to/reference_universe.csv \
  --start-date 2006-01-01 \
  --end-date 2026-07-17 \
  --top-n 500 \
  --source yahoo
```

If you want a historical market-cap reference universe built for you first,
use the one-shot runner:

```bash
uv run --with pypdf --with yfinance python run_reference_universe_download.py \
  --snapshot-year 2005 \
  --top-n 500 \
  --current-ranking-pages 10
```

## Output

Each run writes a timestamped folder under `projects/trend_regime_detection/data/raw/`.

The folder contains:

- `raw/` with one CSV per symbol
- `download_manifest.csv`
- `run_summary.csv`
