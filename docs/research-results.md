# Research results

## Question

How do moving-average windows and signal thresholds affect the historical performance and robustness of low-frequency trend-following strategies?

## Method

The point-in-time top-50 experiment used FT Global 500 snapshots dated 31 March 2005 and 31 March 2015. The training period was 31 March 2005–30 March 2015; the validation period was 31 March 2015–17 July 2026. The final selection grid comprised daily MA50/100/200 and weekly MA50/100, 5/7/10/15% thresholds and 3/5/7/10/15/20% allocations (120 configurations), with 10x leverage fixed. The 200-week horizon is outside the primary grid because infrequent price crossings by large-cap stocks are less suitable for repeated leveraged trading. A further 24 configurations are reported separately as supplementary sensitivity results. The chosen moving-average horizons are intended to capture widely monitored technical levels and a possible self-fulfilling-prophecy effect, which is a research hypothesis rather than a demonstrated causal mechanism. The training period includes the Great Recession, exposing parameter selection to a severe downturn without proving future crisis robustness. The selected daily configuration was MA200, 10% threshold, 3% allocation.

The simulator models next-open execution, a simplified knockout barrier, finite capital allocation, fees and a simplified German private-investor tax model. These approximations do not represent actual broker execution or tax advice.

## Historical results and supplementary universe comparisons

| Experiment | Selected MA/timeframe | Training final value | Validation final value | Validation buy-and-hold |
|---|---|---:|---:|---:|
| Top 50 point-in-time | MA200 / daily | $1,698.73 | $13,436.07 | $3,093.90 |
| Top 100 point-in-time | MA50 / weekly | $1,335.32 | $6,328.26 | $2,657.95 |
| Top 500 point-in-time | MA100 / daily | $1,775.87 | $1,468.78 | $2,724.09 |

All strategy values are simulated after simplified tax. Baselines and tax treatment should be checked for comparability before drawing conclusions. Top-100 and top-500 data availability was incomplete; the usable validation universes were 84 and 384 assets, respectively. The top-50 selected strategy completed 297 validation trades, with a 47.81% knockout rate. The broader top-500 result failed to beat either benchmark.

## Published calculated artifacts

The [results directory](../results/) contains the 120-row primary training grid, 24 supplementary configurations, selected validation summary, benchmark comparison, annual realized P&L and three charts generated from simulation reports. The source-report hashes are recorded in [provenance.json](../results/provenance.json). The selected strategy had a 38.38% win rate and up to 40 concurrent positions; approximately 84% of the net realized profit arose in the partial 2026 calendar year. These comparisons are not risk-matched and do not establish robust future performance.

## Interpretation and limitations

Results are sensitive to universe selection and parameter specification. Chronological separation and historical snapshots reduce certain biases but do not guarantee their elimination: selection among multiple experiments using validation outcomes means these are exploratory historical results, not a pristine final holdout. The selected configuration underperformed the 10% CAGR reference in training. A further untouched test period, multiple walk-forward folds, drawdown and risk-adjusted metrics, transaction-cost sensitivity, data quality and corporate-action audits are needed before stronger claims. No live performance is claimed.

The top-50 experiment was reproduced from a fresh clone on 3 December 2026: all headline metrics and 212 deterministic CSV outputs matched at the stated tolerances. The supplementary top-100 and top-500 comparisons were not independently rerun. Historical inputs and full trade-level reports are not distributed. See the [verification record](verification-record.md).
