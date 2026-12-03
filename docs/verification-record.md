# Historical verification

**Date:** 3 December 2026  
**Environment:** CPython 3.11.3, local execution from a fresh repository clone, matching historical input snapshots.

| Check | Result |
|---|---:|
| Training headline metrics and selected parameters | Pass |
| Validation headline metrics and selected parameters | Pass |
| Deterministic training CSVs | 103/103 matched |
| Deterministic validation CSVs | 109/109 matched |
| Total deterministic CSVs | 212/212 matched |

The historical report comparison uses absolute tolerance 1e-8 and relative tolerance 1e-12 and excludes runtime measurements and run timestamps.

## Automated checks

The test suite covers signal generation, execution, data ingestion, portfolio accounting, report equivalence, aggregate export and consistency of the published grid. GitHub Actions executes the tests and offline demonstration on Python 3.11 and 3.12.

The reproduction interface accepts explicit dataset paths. Optional reference-report directories permit full report comparison; the runner also checks the published aggregate CSV tables. The verification above records the completed fresh-clone run; the updated interface does not change the simulation algorithm.

This verification is a historical numerical reproduction, not a fresh holdout or an independent external audit. The historical input data and complete trade-level reports are not included.

See the [reproduction guide](historical-reproduction.md).
