# Trend regime detection engine

The Python package implements moving-average signal generation, next-open execution, leveraged long-trade analysis, finite-cash portfolio accounting, simplified taxation, data ingestion and report generation.

For the published historical experiment, follow the [main README](../../README.md) and [reproduction guide](../../docs/historical-reproduction.md). The configurable entry points also support other datasets and strategy parameters; their defaults are not necessarily those of the published study.

- `run_backtest.py`: configurable backtest.
- `run_reference_universe_download.py`: historical universe construction and price downloads.
- `run_daily_data_ingestion.py`: daily price ingestion.
- `src/trend_regime_detection/`: implementation.
- `tests/`: unit tests.

See the [data ingestion guide](docs/daily_data_ingestion.md) and [universe selection guide](docs/universe_selection.md) for input formats. Simulation outputs are written to timestamped directories under `data/processed/`.
