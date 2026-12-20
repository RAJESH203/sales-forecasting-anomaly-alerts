# Data Provenance

## Source
This project uses the **same synthetic dataset** as the Automated KPI Reporting & Data Quality Pipeline project - generated in code with a fixed seed (`numpy.random.default_rng(42)`), not real customer, employer or commercial data.

## Files
- `data/transactions_clean.csv` - 19,940 cleaned synthetic transactions.
  SHA-256: `05a0a5aa45283e2ccc4d0fc973d3dddd00ba0e836ac601d288cee1ddaf807e5e`
- `data/kpi_monthly.csv` - 23 monthly KPI rows (Jan 2025-Nov 2026) aggregated from the clean transactions.
  SHA-256: `3ebc0a54f33559897b24916d551919fa82cb28646ac1ed18376c748979bff06f`

`forecast.py` reconciles the monthly KPIs back to transaction level at runtime and stops if they do not match, so the forecast inputs are provably derived from the committed dataset.

## Reproduce it
```bash
pip install pandas numpy scipy matplotlib
python forecast.py
```
Outputs: backtest metrics/detail, 6-month forecast with prediction intervals, anomaly alerts and charts in `output/`.

Full generation method and data dictionary: see the companion repository
https://github.com/RAJESH203/automated-kpi-reporting-pipeline (DATA_PROVENANCE.md, data_dictionary.csv).
