# Quantitative Trading Research
### Moving-average trend detection and systematic backtesting

Independent quantitative data science project exploring how moving-average windows, signal thresholds and trading frequency affect the historical performance of trend-following strategies.

[![Research code checks](https://github.com/vitalii746/ma-based-trading/actions/workflows/tests.yml/badge.svg)](https://github.com/vitalii746/ma-based-trading/actions/workflows/tests.yml)

**Historical reproduction verified:** A complete historical backtest run from a fresh clone on 3 December 2026 reproduced all reported headline metrics and 212 deterministic output CSVs within numerical precision.

## What this project demonstrates

- Time-series preprocessing, OHLCV aggregation and rolling feature engineering.
- Modular Python simulation with next-open signal execution, transaction costs, finite capital and leveraged position modelling.
- Parameter grid search over MA windows (50, 100, 200), thresholds, timeframes and allocation fractions.
- Chronological train/validation splits and historical point-in-time market-cap universes to reduce look-ahead and universe-selection bias.
- Benchmark comparisons, trade-level diagnostics and automated unit tests.

## Research design

Historical price data → feature engineering → signal generation → parameter search on training data → fixed-parameter historical validation → baseline and risk comparison.

### Strategy definition

The strategy follows upward price trends in individual stocks. It opens leveraged long positions when a stock breaks above a moving-average boundary and closes them when the trend reverses or a knockout occurs. It never opens short positions.

**1. Calculate the trading signals**

For each stock, calculate the simple moving average (SMA) of the most recent daily or weekly closing prices. Use a percentage threshold to create two boundaries around that average:

| Boundary | Calculation | Example: SMA = $100, threshold = 10% |
|---|---|---:|
| Upper | SMA multiplied by (1 + threshold) | $110.00 |
| Lower | SMA divided by (1 + threshold) | $90.91 |

The threshold is expressed as a decimal in these calculations (10% = 0.10). The moving average and both boundaries are updated after each candle closes.

- **Buy:** the closing price crosses from at or below the upper boundary to strictly above it. Open a long position at the next candle's opening price if no position in that stock is already open.
- **Sell:** the closing price crosses from at or above the lower boundary to strictly below it. Close the existing position at the next candle's opening price.
- **Otherwise:** keep the existing position or remain in cash. The two separate boundaries help avoid repeated trading around the moving average.

**2. Size and manage positions**

Each new trade receives a fixed percentage of the portfolio's currently available cash, not its total value including open positions. Several stocks can be held simultaneously. Cash committed to open positions cannot be used for new entries until those positions close.

Leverage multiplies the percentage change in the underlying stock price. The simulator also assigns a fixed knockout level below the entry price. Its distance from the entry price is 100% divided by the leverage factor: with 10x leverage, a 10% decline from entry triggers a knockout.

If the low of a candle reaches that level while the position is open, the entire allocated capital is lost. A scheduled sell executes at the candle's open before that candle's knockout check. Positions still open at the end of the simulation are closed at the final closing price.

**3. Account for costs and reinvestment**

The proceeds of closed trades return to the available cash balance and can be reinvested. The model deducts a fee of 1% of the allocated capital on entry and another 1% on exit. Annual realized net profits are subject to a simplified 26.375% tax model with loss carryforward and no annual allowance. Financing costs are set to zero in this experiment.

#### Example: the selected strategy

The optimization selected a 200-day SMA, a 10% signal threshold, a 3% cash allocation per trade and 10x leverage.

Suppose a stock closes above its upper boundary after previously closing at or below that boundary. The portfolio has $1,000 in available cash.

| Step | Example |
|---|---|
| Capital allocated | $30 (3% of available cash) |
| Modeled underlying exposure | $300 (10x leverage) |
| Entry at next opening price | $112.00 |
| Fixed knockout level | $100.80 |
| Normal exit | Next opening price after a downward crossing of the lower boundary |
| Knockout exit | Entire $30 allocation lost if the price reaches the knockout level |

This example illustrates the rules rather than a historical trade.

Implementation: [signal generation](projects/trend_regime_detection/src/trend_regime_detection/signals.py) · [trade execution and portfolio simulation](projects/trend_regime_detection/src/trend_regime_detection/trade_analysis.py)

### Hyperparameter optimization

The primary selection grid comprises 120 configurations evaluated on the training period (31 March 2005–30 March 2015).

**Why these moving averages?** The grid focuses on commonly followed moving-average horizons in technical trading, including the 50-, 100- and 200-day and 50- and 100-week averages. The research hypothesis is that widely monitored technical levels may attract similar trading decisions, creating a self-fulfilling-prophecy effect that could strengthen trend-following signals. This mechanism is a motivation for the parameter choices, not a separately established causal effect.

The 200-week moving average is outside the primary selection grid: crossings of its threshold bands by large-cap stocks tend to be infrequent, making this horizon less suitable for a strategy designed to capture repeated leveraged trading opportunities.

| Hyperparameter | Tested values |
|---|---|
| Daily moving-average windows | 50, 100, 200 |
| Weekly moving-average windows | 50, 100 |
| Signal threshold | 5%, 7%, 10%, 15% |
| Capital allocation per opportunity | 3%, 5%, 7%, 10%, 15%, 20% |
| **Total** | **(3 + 2) × 4 × 6 = 120 configurations** |

Leverage was fixed at 10x, initial capital at $1,000, and transaction fees at 1% per side. The configuration maximizing final simulated after-tax capital within this selection grid was evaluated unchanged on the separate validation universe. Additional exploratory configurations are documented separately in the [research artifacts](results/README.md).

[Training parameter grid (CSV)](results/training_parameter_grid.csv) · [Best configurations (CSV)](results/best_by_ma_and_timeframe.csv)

### Selected historical experiment

The study uses distinct point-in-time top-50 equity universes for training (2005–2015) and validation (2015–2026). The training period deliberately includes the Great Recession and the 2008 global financial crisis so that parameter selection takes account of severe market downturns as well as recoveries. Including a major crisis in training is intended to improve resilience, but does not by itself establish robustness to future crises.

The selected daily MA200 configuration uses a 10% signal threshold and 3% position allocation at 10x leverage.

| Validation metric | Reported historical result |
|---|---:|
| Initial capital | $1,000 |
| Simulated final capital, after simplified tax | $13,436.07 |
| Equal-weight buy-and-hold final capital | $3,093.90 |
| 10% CAGR reference final capital | $2,934.86 |
| Completed trades | 297 |
| Winning trades | 38.38% |
| Maximum concurrent positions | 40 |
| Knockout rate | 47.81% |

![Validation terminal portfolio values versus benchmarks](results/validation_benchmarks.png)

[Validation metrics (CSV)](results/validation_strategy.csv) · [Training and validation benchmarks (CSV)](results/benchmark_comparison.csv)

[All calculated result artifacts](results/) · [Detailed research report](docs/research-results.md)

## Quick start (offline demonstration)

Python 3.11+ is required. From the repository root:

```bash
python -m pip install -e .
python examples/synthetic_demo.py
python -m unittest discover -s projects/trend_regime_detection/tests -p "test_*.py"
```

The first command installs the project and dependencies; the second runs a deterministic demonstration using synthetic OHLCV data, and the third runs unit tests. The demo is illustrative and does not reproduce historical performance. It writes results to the ignored `outputs/` directory.

## Repository structure

- `projects/trend_regime_detection/src/trend_regime_detection/`: signals, execution, portfolio simulation, data ingestion and reporting.
- `projects/trend_regime_detection/tests/`: automated unit tests.
- `projects/trend_regime_detection/run_backtest.py`: configurable backtesting entry point.
- `projects/trend_regime_detection/run_point_in_time_market_cap_walkforward.py`: configurable historical split-universe research runner.
- `examples/synthetic_demo.py`: offline reproducible demonstration.
- `results/`: actual aggregate historical result CSVs, charts and source-report SHA-256 provenance.
- `scripts/reproduce_top50.py`: reproduce the historical study and verify the published metrics and result tables.
- `scripts/export_portfolio_results.py`: generate aggregate artifacts from backtest reports.
- `docs/research-results.md`: historical results and limitations.
- `docs/data.md`: dataset provenance and reproduction limitations.

## Verification and reproducibility

The complete historical experiment was rerun from a fresh clone of this repository using Python 3.11.3 on 3 December 2026. All headline metrics and 212 deterministic output CSVs matched the reference results within numerical precision.

Automated tests on Python 3.11 and 3.12 cover signal generation, trade execution, portfolio accounting, data ingestion, report generation and published-result consistency. The offline demonstration requires no external data.

The [reproduction guide](docs/historical-reproduction.md) explains how to execute the experiment with compatible historical datasets and verify the calculated results. Historical source data are not distributed here; exact replication depends on obtaining matching input snapshots.

## Limitations

This is research software, not a production trading system or investment advice. The reported strategy has high knockout risk. The simulation assumes zero ongoing financing costs. It does not model variable funding payments between long and short positions (as in perpetual futures), or the financing charges and adjustments to knockout levels that may apply to real leveraged certificates. These effects could materially change historical results, especially for long holding periods. Data availability, corporate actions, historical constituent mapping, repeated validation selection, intrabar fills, product availability, issuer spreads and taxes also require further investigation. Historical datasets and complete trade-level reports are not included; the published aggregate artifacts are derived from the simulation outputs. Full historical reproduction requires separately obtained inputs.

