# Historical reproduction guide

## Inputs

Use the two compatible historical snapshot directories specified in [Data](data.md). Keep the study windows, historical universe memberships, execution assumptions and data versions consistent. Exact replication requires matching price histories and symbol mappings; freshly downloaded data may differ.

## Run the experiment

From the repository root, install the package with Python 3.11 or newer:

```bash
python -m pip install -e .
python scripts/reproduce_top50.py /path/to/training_snapshot /path/to/validation_snapshot
```

The runner evaluates the primary 120-configuration selection grid and 24 supplementary configurations. It selects the maximum final after-tax capital within the primary grid, then evaluates that setup unchanged on the separate validation universe. It checks the reference headline metrics and regenerates aggregate tables for numerical comparison against the published CSVs.

For a more comprehensive numerical comparison, optionally provide both directories of reference backtest reports:

```bash
python scripts/reproduce_top50.py /path/to/training_snapshot /path/to/validation_snapshot \
  --reference-training-reports /path/to/training_reports \
  --reference-validation-reports /path/to/validation_reports
```

This additionally compares every deterministic CSV report by logical report name, excluding runtime measurements and generated timestamps. Absolute tolerance is 1e-8 and relative tolerance is 1e-12.

To regenerate the aggregate charts and tables from compatible backtest reports, use:

```bash
python scripts/export_portfolio_results.py /path/to/training_reports /path/to/validation_reports --output /path/to/results
```

## Verification

A fresh-clone historical run on Python 3.11.3 on 3 December 2026 reproduced all headline metrics and 212 deterministic output CSVs. The independent automated software checks and offline synthetic demonstration run on Python 3.11 and 3.12. See the [verification record](verification-record.md).

Matching historical results demonstrates reproducibility under the tested assumptions, not an independent audit or predictive validity.
