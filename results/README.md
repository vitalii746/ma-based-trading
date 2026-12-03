# Historical experiment artifacts

The primary optimization grid contains 120 eligible configurations. The complete historical experiment was numerically reproduced from a fresh repository clone on 3 December 2026. Results are aggregate simulation metrics; no raw market prices or individual trade records are distributed.

| File | Content |
|---|---|
| [training_parameter_grid.csv](training_parameter_grid.csv) | 120 configurations in the primary selection grid |
| [best_by_ma_and_timeframe.csv](best_by_ma_and_timeframe.csv) | Five best configurations grouped by MA and timeframe |
| [validation_strategy.csv](validation_strategy.csv) | Selected daily MA200 strategy |
| [benchmark_comparison.csv](benchmark_comparison.csv) | Training and validation terminal benchmark values |
| [validation_annual_realized_pnl.csv](validation_annual_realized_pnl.csv) | Annual realized P&L, modeled tax and net P&L |
| [supplementary_training_configurations.csv](supplementary_training_configurations.csv) | 24 additional exploratory configurations outside the selection grid |
| [provenance.json](provenance.json) | Source report hashes and row counts |

The primary selection grid comprises 120 configurations; a further 24 supplementary sensitivity configurations are outside the selection grid.

![Training comparison](moving_average_comparison.svg)

![Validation benchmarks](validation_benchmarks.png)

The benchmark comparison concerns terminal values, not mark-to-market equity curves. The [annual realized P&L chart](validation_annual_pnl.png) is not a drawdown series. The [research report](../docs/research-results.md) and [verification record](../docs/verification-record.md) document limitations and reproducibility.

To regenerate these artifacts from compatible simulation reports, run `python scripts/export_portfolio_results.py /path/to/training_reports /path/to/validation_reports --output /path/to/results`.
