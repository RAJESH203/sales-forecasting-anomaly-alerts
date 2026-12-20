# Sales Forecasting & Anomaly Alerts

**Rajesh Reddy - Data Analyst portfolio project 2**
Python (numpy, pandas, matplotlib, scipy) · SQL-equivalent queries · synthetic data only

## Business problem

Finance and operations teams plan stock, staffing and cash flow from monthly
sales, but two questions come up every month:

1. **What should we expect next month - and how uncertain is that?**
   A single-point forecast with no range invites false confidence.
2. **Is this month's result genuinely unusual, or normal variation?**
   Without an expected range, every dip becomes a fire drill and real
   problems hide in the noise.

This project answers both: a 6-month forecast with prediction intervals,
validated by backtesting, plus anomaly alerts when actuals fall outside
the expected range.

## Data

Synthetic transactions generated for portfolio project 1
(*Automated KPI Reporting & Data Quality Pipeline*) - no employer or
customer data. The monthly KPI layer (Jan 2025-Nov 2026, 23 months) is
reconciled back to the transaction-level clean file inside `forecast.py`
before modelling; the run stops if orders or revenue do not match.

## Method

- **Calendar normalisation first.** February looks like a sales collapse
  in raw monthly totals, but it is mostly a short month. The model fits
  revenue/orders **per day**, then multiplies by days in month to
  forecast. This one analyst decision removes the biggest fake
  "seasonality" in the series.
- **Linear trend (OLS) on the per-day rate.** With only 23 months of
  history, seasonal models overfit: Holt-Winters and trend + Fourier
  terms were prototyped and backtested worse than the simple trend
  model, so they were rejected. Simpler and explainable beats fancy
  and fragile.
- **Prediction intervals** (80% and 95%) from residual variance with the
  standard OLS leverage adjustment and Student-t critical values - the
  range widens as the forecast horizon extends.
- **Backtesting before trusting:** fit on Jan 2025-May 2026 only,
  predict the held-out Jun-Nov 2026, and compare against seasonal-naive
  (same month last year) and mean-per-day benchmarks.
- **Anomaly alerts:** any month where the actual falls outside the 95%
  prediction interval is flagged for investigation.

Equivalent SQL for the monthly aggregation, per-day normalisation,
rolling averages, seasonal-naive benchmark and a warehouse-schedulable
anomaly first pass is in `sql/forecast_queries.sql`.

## Verified results (from the actual run, 20 Dec 2026)

### Backtest - Jun-Nov 2026 held out

| Target | Method | MAPE | RMSE | MAE |
|---|---|---:|---:|---:|
| Revenue | **Trend per day (model)** | **3.3%** | **£7,152** | £5,452 |
| Revenue | Seasonal naive | 6.2% | £11,982 | £10,293 |
| Revenue | Mean per day | 4.5% | £8,537 | £7,284 |
| Orders | **Trend per day (model)** | **3.7%** | 35.5 | **27.9** |
| Orders | Seasonal naive | 4.4% | **34.7** | 33.8 |
| Orders | Mean per day | 4.3% | 39.3 | 31.8 |

The model roughly halves the seasonal-naive revenue error. On orders it
wins on MAPE/MAE while seasonal-naive is marginally better on RMSE -
reported as-is rather than cherry-picked. All 6 held-out revenue actuals
fell inside the model's 95% interval; 5 of 6 order actuals did
(Sep 2026 fell below - see alerts).

Fitted trend (full history): revenue £5,705/day declining by £12.19/day
per month (R² = 0.09); orders 26.16/day declining by 0.044/day per month
(R² = 0.10). The low R² is the honest story: this synthetic series is
mostly month-to-month noise around a gently declining rate, which is
exactly why intervals matter more than point forecasts here.

### Forecast - Dec 2026 to May 2027

| Month | Revenue forecast | 95% interval | Orders forecast | 95% interval |
|---|---:|---:|---:|---:|
| Dec 2026 | £168,177 | £149,715-£186,639 | 780 | 716-844 |
| Jan 2027 | £167,799 | £149,146-£186,452 | 778 | 714-843 |
| Feb 2027 | £151,219 | £134,187-£168,252 | 702 | 643-761 |
| Mar 2027 | £167,043 | £147,969-£186,118 | 776 | 710-842 |
| Apr 2027 | £161,289 | £142,608-£179,971 | 749 | 685-814 |
| May 2027 | £166,288 | £146,742-£185,833 | 773 | 705-841 |

Six-month totals: **£981,816 revenue, ~4,558 orders**. February's lower
forecast is the calendar effect (28 days), not predicted weak trading.

### Anomaly alerts (23 months scanned)

| Month | Target | Actual | Expected | Deviation | Alert |
|---|---|---:|---:|---:|---|
| Nov 2025 | Revenue | £185,149 | £167,506 | +10.5% | Above 95% interval |
| Sep 2026 | Orders | 696 | 759 | −8.3% | Below 95% interval |

2 alerts from 46 month-target checks - close to the ~5% false-alert rate
a 95% interval implies, which is a sanity check the alerting threshold
is calibrated rather than crying wolf.

## How an analyst would use this

- **Planning:** budget on the forecast, stress-test on the interval
  bounds. "Expect ~£168k in December; plan cash for £150k-£187k" is a
  decision-ready statement; "£168,177" alone is not.
- **Monthly review:** if the actual lands inside the interval, it is
  normal variation - no escalation, however it compares with last month.
  Outside the interval, investigate with a head start: Nov 2025's
  revenue spike would prompt checks for a promotion, bulk order or data
  issue; Sep 2026's order drop would prompt channel/region drill-down
  and a data-completeness check before any commercial conclusion.
- **Automation:** the SQL rolling-baseline query can run in the
  warehouse on a schedule as a first-pass alert; the Python model
  refines it monthly and the forecast table is Power BI-ready.

## Limitations

- 23 months is short: genuine annual seasonality cannot be estimated
  reliably, which is why seasonal models were rejected here. With 3+
  years of data I would re-test Holt-Winters/Prophet-style models.
- The trend is assumed linear and the residuals roughly normal;
  structural breaks (price changes, new channels, marketing pushes)
  are not modelled and would need analyst judgement or extra features.
- Synthetic data: patterns are illustrative, not evidence about any
  real business.
- In-sample anomaly scanning reuses the fitted data, so alert
  calibration is indicative; the held-out backtest is the stronger test.

## Files

- `forecast.py` - reconciliation, model, backtest, forecast, anomaly
  scan and charts; run with `python3 forecast.py`
- `sql/forecast_queries.sql` - equivalent SQL (PostgreSQL dialect)
- `output/forecast.csv` - 6-month forecast with 80%/95% intervals
- `output/backtest_metrics.csv`, `output/backtest_detail.csv`
- `output/anomaly_alerts.csv`, `output/anomaly_scan.csv`
- `output/summary.json` - machine-readable run summary
- `output/linkedin-forecast.png`, `output/linkedin-backtest.png`,
  `output/linkedin-anomaly-alerts.png` - charts

## AI-assistance note

Built with AI assistance for code drafting and documentation, as with
project 1. The verification stayed human-led: monthly KPIs reconciled to
transaction level, model choices settled by backtest evidence rather
than assertion, and every number above taken from the actual run output.
