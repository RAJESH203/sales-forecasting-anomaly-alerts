-- Sales Forecasting & Anomaly Alerts — equivalent SQL
-- Rajesh Reddy, portfolio project 2
--
-- The Python model (forecast.py) works on a monthly KPI layer.
-- These queries show how that layer, the calendar normalisation and
-- the rolling baselines are produced in SQL (PostgreSQL dialect;
-- DATE_TRUNC / EXTRACT adapt easily to SQL Server, Snowflake, BigQuery).
-- Source table: transactions_clean from portfolio project 1.

-- 1. Monthly KPI aggregation (completed orders only) -----------------
-- This is the exact aggregation forecast.py reconciles against.
SELECT
    DATE_TRUNC('month', order_date)::date      AS month,
    COUNT(*)                                   AS orders,
    SUM(quantity * unit_price)                 AS revenue,
    SUM(quantity * unit_price) / COUNT(*)      AS avg_order_value
FROM transactions_clean
WHERE status = 'Completed'
GROUP BY DATE_TRUNC('month', order_date)
ORDER BY month;

-- 2. Calendar normalisation: per-day rates ---------------------------
-- February has fewer trading days; modelling raw monthly totals would
-- treat the short month as weak trading. The model fits per-day rates
-- and multiplies back by days in month when forecasting.
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', order_date)::date AS month,
        COUNT(*)                              AS orders,
        SUM(quantity * unit_price)            AS revenue
    FROM transactions_clean
    WHERE status = 'Completed'
    GROUP BY DATE_TRUNC('month', order_date)
)
SELECT
    month,
    orders,
    revenue,
    EXTRACT(DAY FROM (month + INTERVAL '1 month' - INTERVAL '1 day'))
        AS days_in_month,
    revenue / EXTRACT(DAY FROM (month + INTERVAL '1 month' - INTERVAL '1 day'))
        AS revenue_per_day,
    orders::numeric
        / EXTRACT(DAY FROM (month + INTERVAL '1 month' - INTERVAL '1 day'))
        AS orders_per_day
FROM monthly
ORDER BY month;

-- 3. Rolling averages and month-on-month change ----------------------
-- The analyst's quick-look baselines alongside the model forecast.
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', order_date)::date AS month,
        COUNT(*)                              AS orders,
        SUM(quantity * unit_price)            AS revenue
    FROM transactions_clean
    WHERE status = 'Completed'
    GROUP BY DATE_TRUNC('month', order_date)
)
SELECT
    month,
    revenue,
    AVG(revenue) OVER (
        ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS revenue_3m_rolling_avg,
    AVG(revenue) OVER (
        ORDER BY month ROWS BETWEEN 5 PRECEDING AND CURRENT ROW
    ) AS revenue_6m_rolling_avg,
    LAG(revenue) OVER (ORDER BY month)        AS revenue_prev_month,
    LAG(revenue, 12) OVER (ORDER BY month)    AS revenue_same_month_last_year,
    100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
        / LAG(revenue) OVER (ORDER BY month)  AS revenue_mom_pct
FROM monthly
ORDER BY month;

-- 4. Seasonal-naive benchmark ----------------------------------------
-- "Same month last year" — the benchmark the trend model must beat in
-- backtesting before it earns trust.
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', order_date)::date AS month,
        SUM(quantity * unit_price)            AS revenue
    FROM transactions_clean
    WHERE status = 'Completed'
    GROUP BY DATE_TRUNC('month', order_date)
)
SELECT
    month,
    revenue                                 AS actual_revenue,
    LAG(revenue, 12) OVER (ORDER BY month)  AS seasonal_naive_forecast,
    ABS(revenue - LAG(revenue, 12) OVER (ORDER BY month))
        / revenue * 100                     AS abs_pct_error
FROM monthly
ORDER BY month;

-- 5. Anomaly candidates vs rolling baseline --------------------------
-- A SQL-only first pass: flag months more than 2 rolling standard
-- deviations from the trailing 6-month mean. The Python model refines
-- this with proper prediction intervals; the SQL version is what an
-- analyst can schedule in the warehouse for a daily/weekly alert.
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', order_date)::date AS month,
        SUM(quantity * unit_price)            AS revenue
    FROM transactions_clean
    WHERE status = 'Completed'
    GROUP BY DATE_TRUNC('month', order_date)
),
stats AS (
    SELECT
        month,
        revenue,
        AVG(revenue) OVER w     AS trailing_mean,
        STDDEV(revenue) OVER w  AS trailing_sd
    FROM monthly
    WINDOW w AS (ORDER BY month ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING)
)
SELECT
    month,
    revenue,
    trailing_mean,
    (revenue - trailing_mean) / NULLIF(trailing_sd, 0) AS z_score,
    CASE
        WHEN ABS((revenue - trailing_mean) / NULLIF(trailing_sd, 0)) > 2
        THEN 'INVESTIGATE'
        ELSE ''
    END AS alert
FROM stats
ORDER BY month;
