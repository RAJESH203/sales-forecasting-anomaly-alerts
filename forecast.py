"""
Sales Forecasting & Anomaly Alerts
Rajesh Reddy - portfolio project 2

Forecasts monthly revenue and orders 6 months ahead with prediction
intervals, backtests the model on the last 6 months against benchmarks,
and flags months where actuals fall outside the 95% prediction interval.

Data: synthetic transactions from portfolio project 1
(Automated KPI Reporting & Data Quality Pipeline). No employer or
customer data. Monthly KPIs are reconciled back to the transaction-level
clean file before modelling.

Method (deliberately simple and explainable):
  * Calendar normalisation: model revenue/orders PER DAY, then multiply
    by days in month. February's dip is mostly a short month, not weak
    trading - modelling raw monthly totals would bake that artefact in.
  * Linear trend (OLS) on the per-day rate. With only 23 months of
    history, seasonal models (Holt-Winters, Fourier terms) overfit:
    they were tested and backtested worse than the trend model, so they
    were rejected. See README.
  * Prediction intervals from residual variance with the standard OLS
    leverage adjustment, using Student-t critical values.
  * Backtest: fit on Jan 2025-May 2026, predict Jun-Nov 2026, compare
    MAPE/RMSE against seasonal-naive (same month last year) and a
    mean-per-day benchmark.
  * Anomaly alerts: actual outside the 95% prediction interval.

Dependencies: numpy, pandas, matplotlib, scipy (all preinstalled).
No scikit-learn / statsmodels required.
"""

import calendar
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
PROJECT1_OUTPUT = BASE.parent / "ai-reporting-automation-project" / "output"
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

HORIZON = 6          # months forecast ahead
BACKTEST_MONTHS = 6  # held-out months for backtesting

NAVY = "#0f2a4a"
BLUE = "#0f4c81"
TEAL = "#14b8a6"
RED = "#dc2626"
GREY = "#64748b"


# ----------------------------------------------------------------------
# Data loading and reconciliation
# ----------------------------------------------------------------------
def load_monthly() -> pd.DataFrame:
    kpi = pd.read_csv(PROJECT1_OUTPUT / "kpi_monthly.csv", parse_dates=["month"])
    kpi = kpi.sort_values("month").reset_index(drop=True)

    # Reconcile the KPI layer back to transaction level: completed orders
    # only, grouped by month. Any mismatch stops the run.
    tx = pd.read_csv(
        PROJECT1_OUTPUT / "transactions_clean.csv", parse_dates=["order_date"]
    )
    completed = tx[tx["status"] == "Completed"].copy()
    completed["month"] = completed["order_date"].dt.to_period("M").dt.to_timestamp()
    agg = (
        completed.groupby("month")
        .agg(orders_check=("order_id", "count"), revenue_check=("revenue", "sum"))
        .reset_index()
    )
    merged = kpi.merge(agg, on="month", how="left")
    assert (merged["orders"] == merged["orders_check"]).all(), "Order counts do not reconcile"
    assert np.allclose(merged["revenue"], merged["revenue_check"], atol=0.01), (
        "Revenue does not reconcile"
    )

    kpi["days_in_month"] = [
        calendar.monthrange(d.year, d.month)[1] for d in kpi["month"]
    ]
    kpi["revenue_per_day"] = kpi["revenue"] / kpi["days_in_month"]
    kpi["orders_per_day"] = kpi["orders"] / kpi["days_in_month"]
    return kpi


# ----------------------------------------------------------------------
# Trend model on per-day rate (OLS) with prediction intervals
# ----------------------------------------------------------------------
class TrendPerDayModel:
    """y_per_day = intercept + slope * t, fit by least squares."""

    def fit(self, t: np.ndarray, y_per_day: np.ndarray) -> "TrendPerDayModel":
        self.t_ = t.astype(float)
        self.n_ = len(t)
        X = np.column_stack([np.ones(self.n_), self.t_])
        self.beta_, *_ = np.linalg.lstsq(X, y_per_day, rcond=None)
        fitted = X @ self.beta_
        resid = y_per_day - fitted
        self.sigma_ = float(np.sqrt(np.sum(resid**2) / (self.n_ - 2)))
        ss_tot = np.sum((y_per_day - y_per_day.mean()) ** 2)
        self.r2_ = float(1 - np.sum(resid**2) / ss_tot) if ss_tot else 0.0
        self.t_mean_ = self.t_.mean()
        self.sxx_ = float(np.sum((self.t_ - self.t_mean_) ** 2))
        return self

    def predict_per_day(self, t: np.ndarray) -> np.ndarray:
        return self.beta_[0] + self.beta_[1] * np.asarray(t, dtype=float)

    def prediction_interval_per_day(self, t: np.ndarray, level: float):
        """OLS prediction interval for a new observation at time t."""
        t = np.asarray(t, dtype=float)
        centre = self.predict_per_day(t)
        leverage = 1 + 1 / self.n_ + (t - self.t_mean_) ** 2 / self.sxx_
        crit = stats.t.ppf(0.5 + level / 2, df=self.n_ - 2)
        half = crit * self.sigma_ * np.sqrt(leverage)
        return centre - half, centre + half


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    err = actual - predicted
    return {
        "mape_pct": float(np.mean(np.abs(err) / actual) * 100),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias_pct": float(np.mean(err / actual) * 100),
    }


# ----------------------------------------------------------------------
# Backtest: last 6 months held out
# ----------------------------------------------------------------------
def backtest(kpi: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_day_col = f"{target}_per_day"
    train = kpi.iloc[:-BACKTEST_MONTHS]
    test = kpi.iloc[-BACKTEST_MONTHS:].copy()
    t_train = np.arange(len(train))
    t_test = np.arange(len(train), len(kpi))

    model = TrendPerDayModel().fit(t_train, train[per_day_col].values)
    test["model_forecast"] = model.predict_per_day(t_test) * test["days_in_month"]
    lo95, hi95 = model.prediction_interval_per_day(t_test, 0.95)
    test["model_lo95"] = lo95 * test["days_in_month"]
    test["model_hi95"] = hi95 * test["days_in_month"]

    # Benchmarks: seasonal naive (same month last year) and mean per day.
    test["seasonal_naive"] = kpi[target].values[-BACKTEST_MONTHS - 12 : -12]
    test["mean_per_day"] = train[per_day_col].mean() * test["days_in_month"]

    rows = []
    for name, col in [
        ("Trend per day (model)", "model_forecast"),
        ("Seasonal naive", "seasonal_naive"),
        ("Mean per day", "mean_per_day"),
    ]:
        m = metrics(test[target].values.astype(float), test[col].values.astype(float))
        rows.append({"target": target, "method": name, **m})
    detail = test[
        ["month", target, "model_forecast", "model_lo95", "model_hi95",
         "seasonal_naive", "mean_per_day"]
    ].rename(columns={target: "actual"})
    detail.insert(0, "target", target)
    return pd.DataFrame(rows), detail


# ----------------------------------------------------------------------
# Final forecast + anomaly scan
# ----------------------------------------------------------------------
def forecast(kpi: pd.DataFrame, target: str) -> tuple[pd.DataFrame, TrendPerDayModel]:
    per_day_col = f"{target}_per_day"
    t = np.arange(len(kpi))
    model = TrendPerDayModel().fit(t, kpi[per_day_col].values)

    future_months = pd.date_range(
        kpi["month"].iloc[-1] + pd.offsets.MonthBegin(1),
        periods=HORIZON,
        freq="MS",
    )
    days = np.array([calendar.monthrange(d.year, d.month)[1] for d in future_months])
    t_future = np.arange(len(kpi), len(kpi) + HORIZON)
    centre = model.predict_per_day(t_future) * days
    lo80, hi80 = model.prediction_interval_per_day(t_future, 0.80)
    lo95, hi95 = model.prediction_interval_per_day(t_future, 0.95)

    out = pd.DataFrame(
        {
            "month": future_months,
            f"{target}_forecast": centre,
            f"{target}_lo80": lo80 * days,
            f"{target}_hi80": hi80 * days,
            f"{target}_lo95": lo95 * days,
            f"{target}_hi95": hi95 * days,
        }
    )
    return out, model


def anomaly_scan(kpi: pd.DataFrame, target: str) -> pd.DataFrame:
    """Flag historical months outside the model's 95% prediction interval."""
    per_day_col = f"{target}_per_day"
    t = np.arange(len(kpi))
    model = TrendPerDayModel().fit(t, kpi[per_day_col].values)
    fitted = model.predict_per_day(t) * kpi["days_in_month"]
    lo95, hi95 = model.prediction_interval_per_day(t, 0.95)
    scan = pd.DataFrame(
        {
            "target": target,
            "month": kpi["month"],
            "actual": kpi[target].astype(float),
            "fitted": fitted,
            "lo95": lo95 * kpi["days_in_month"],
            "hi95": hi95 * kpi["days_in_month"],
        }
    )
    scan["deviation_pct"] = (scan["actual"] - scan["fitted"]) / scan["fitted"] * 100
    scan["alert"] = np.where(
        scan["actual"] > scan["hi95"],
        "ABOVE 95% interval",
        np.where(scan["actual"] < scan["lo95"], "BELOW 95% interval", ""),
    )
    return scan


# ----------------------------------------------------------------------
# Charts (navy/teal style matching project 1)
# ----------------------------------------------------------------------
def style_ax(ax):
    ax.grid(axis="y", color="#e2e8f0")
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def chart_forecast(kpi: pd.DataFrame, fc: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.27), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.bar(kpi["month"], kpi["revenue"] / 1000, width=22, color=BLUE,
           alpha=0.9, label="Actual revenue")
    ax.bar(fc["month"], fc["revenue_forecast"] / 1000, width=22, color=TEAL,
           alpha=0.9, label="Forecast (next 6 months)")
    ax.errorbar(
        fc["month"], fc["revenue_forecast"] / 1000,
        yerr=[(fc["revenue_forecast"] - fc["revenue_lo95"]) / 1000,
              (fc["revenue_hi95"] - fc["revenue_forecast"]) / 1000],
        fmt="none", ecolor=NAVY, elinewidth=1.6, capsize=4,
        label="95% prediction interval",
    )
    ax.set_title(
        "Sales Forecast - Monthly Revenue, Next 6 Months\n"
        "Synthetic data · calendar-normalised trend model · backtested",
        loc="left", fontsize=17, fontweight="bold", color=NAVY, pad=18,
    )
    ax.set_ylabel("Revenue (£k)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"£{x:,.0f}k"))
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    style_ax(ax)
    fig.text(0.07, 0.04,
             "Rajesh Reddy · Data Analyst · February dip = fewer trading days, modelled per day",
             fontsize=10, color=GREY)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(OUTPUT / "linkedin-forecast.png", bbox_inches="tight")
    plt.close(fig)


def chart_backtest(detail: pd.DataFrame, metric_rows: pd.DataFrame) -> None:
    rev = detail[detail["target"] == "revenue"]
    m = metric_rows[metric_rows["target"] == "revenue"].set_index("method")
    fig, ax = plt.subplots(figsize=(12, 6.27), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(rev["month"], rev["actual"] / 1000, color=NAVY, lw=3, marker="o",
            label="Actual")
    ax.plot(rev["month"], rev["model_forecast"] / 1000, color=TEAL, lw=3,
            marker="s", label=f"Trend model (MAPE {m.loc['Trend per day (model)', 'mape_pct']:.1f}%)")
    ax.plot(rev["month"], rev["seasonal_naive"] / 1000, color=GREY, lw=2.5,
            marker="^", linestyle="--",
            label=f"Seasonal naive (MAPE {m.loc['Seasonal naive', 'mape_pct']:.1f}%)")
    ax.fill_between(rev["month"], rev["model_lo95"] / 1000, rev["model_hi95"] / 1000,
                    color=TEAL, alpha=0.15, label="Model 95% interval")
    ax.set_title(
        "Backtest - Last 6 Months Held Out, Revenue\n"
        "Model trained only on data before Jun 2026 · no peeking",
        loc="left", fontsize=17, fontweight="bold", color=NAVY, pad=18,
    )
    ax.set_ylabel("Revenue (£k)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"£{x:,.0f}k"))
    ax.legend(frameon=False, loc="best", fontsize=10)
    style_ax(ax)
    fig.text(0.07, 0.04,
             "Rajesh Reddy · Data Analyst · simple model beats seasonal benchmark on short history",
             fontsize=10, color=GREY)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(OUTPUT / "linkedin-backtest.png", bbox_inches="tight")
    plt.close(fig)


def chart_anomalies(scans: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.27), dpi=150, sharex=True)
    fig.patch.set_facecolor("white")
    for ax, target, label, fmt in [
        (axes[0], "revenue", "Revenue (£k)", lambda x, p: f"£{x:,.0f}k"),
        (axes[1], "orders", "Orders", lambda x, p: f"{x:,.0f}"),
    ]:
        s = scans[scans["target"] == target]
        scale = 1000 if target == "revenue" else 1
        ax.set_facecolor("white")
        ax.fill_between(s["month"], s["lo95"] / scale, s["hi95"] / scale,
                        color=TEAL, alpha=0.18, label="95% prediction interval")
        ax.plot(s["month"], s["fitted"] / scale, color=TEAL, lw=2,
                label="Expected (model)")
        ax.plot(s["month"], s["actual"] / scale, color=NAVY, lw=2.5,
                marker="o", ms=4, label="Actual")
        flagged = s[s["alert"] != ""]
        ax.scatter(flagged["month"], flagged["actual"] / scale, s=180,
                   facecolors="none", edgecolors=RED, linewidths=2.5, zorder=5,
                   label="Anomaly alert")
        for _, row in flagged.iterrows():
            ax.annotate(
                f"{row['month']:%b %Y} {row['deviation_pct']:+.1f}%",
                (row["month"], row["actual"] / scale),
                textcoords="offset points", xytext=(0, 12), ha="center",
                fontsize=10, fontweight="bold", color=RED,
            )
        ax.set_ylabel(label)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt))
        style_ax(ax)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9, ncol=4)
    fig.suptitle(
        "Anomaly Alerts - Actuals Outside the 95% Prediction Interval\n"
        "Synthetic data · alerts trigger investigation, not automatic conclusions",
        x=0.07, ha="left", fontsize=17, fontweight="bold", color=NAVY,
    )
    fig.text(0.07, 0.02,
             "Rajesh Reddy · Data Analyst · expected range from calendar-normalised trend model",
             fontsize=10, color=GREY)
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    fig.savefig(OUTPUT / "linkedin-anomaly-alerts.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": NAVY,
            "xtick.color": "#475569",
            "ytick.color": "#475569",
        }
    )
    kpi = load_monthly()

    metric_frames, detail_frames = [], []
    for target in ["revenue", "orders"]:
        m, d = backtest(kpi, target)
        metric_frames.append(m)
        detail_frames.append(d)
    backtest_metrics = pd.concat(metric_frames, ignore_index=True)
    backtest_detail = pd.concat(detail_frames, ignore_index=True)

    fc_rev, model_rev = forecast(kpi, "revenue")
    fc_ord, model_ord = forecast(kpi, "orders")
    forecast_out = fc_rev.merge(fc_ord, on="month")
    forecast_out["month"] = forecast_out["month"].dt.strftime("%Y-%m")

    scans = pd.concat(
        [anomaly_scan(kpi, "revenue"), anomaly_scan(kpi, "orders")],
        ignore_index=True,
    )
    alerts = scans[scans["alert"] != ""].copy()

    backtest_metrics.round(4).to_csv(OUTPUT / "backtest_metrics.csv", index=False)
    detail_out = backtest_detail.copy()
    detail_out["month"] = detail_out["month"].dt.strftime("%Y-%m")
    detail_out.round(2).to_csv(OUTPUT / "backtest_detail.csv", index=False)
    forecast_out.round(2).to_csv(OUTPUT / "forecast.csv", index=False)
    alerts_out = alerts.copy()
    alerts_out["month"] = alerts_out["month"].dt.strftime("%Y-%m")
    alerts_out.round(2).to_csv(OUTPUT / "anomaly_alerts.csv", index=False)
    scans_out = scans.copy()
    scans_out["month"] = scans_out["month"].dt.strftime("%Y-%m")
    scans_out.round(2).to_csv(OUTPUT / "anomaly_scan.csv", index=False)

    chart_forecast(kpi, fc_rev)
    chart_backtest(backtest_detail, backtest_metrics)
    chart_anomalies(scans)

    summary = {
        "history_months": len(kpi),
        "history": [str(kpi["month"].min().date()), str(kpi["month"].max().date())],
        "backtest_months": [
            str(kpi["month"].iloc[-BACKTEST_MONTHS].date()),
            str(kpi["month"].iloc[-1].date()),
        ],
        "revenue_model": {
            "intercept_per_day": round(float(model_rev.beta_[0]), 2),
            "slope_per_day_per_month": round(float(model_rev.beta_[1]), 3),
            "sigma_per_day": round(model_rev.sigma_, 2),
            "r2": round(model_rev.r2_, 3),
        },
        "orders_model": {
            "intercept_per_day": round(float(model_ord.beta_[0]), 3),
            "slope_per_day_per_month": round(float(model_ord.beta_[1]), 4),
            "sigma_per_day": round(model_ord.sigma_, 3),
            "r2": round(model_ord.r2_, 3),
        },
        "backtest_metrics": backtest_metrics.round(3).to_dict("records"),
        "forecast": forecast_out.round(2).to_dict("records"),
        "forecast_revenue_total_6m": round(float(fc_rev["revenue_forecast"].sum()), 2),
        "forecast_orders_total_6m": round(float(fc_ord["orders_forecast"].sum()), 1),
        "anomaly_alerts": alerts_out.round(2).to_dict("records"),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
