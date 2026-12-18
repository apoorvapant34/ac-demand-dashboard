"""
Forecasting engine for the AC Demand dashboard.

The model specifications, train/test split, metrics, prediction interval,
trigger rule and webhook payload are the same as in AC_Demand_Forecasting.ipynb,
so the dashboard shows the same numbers that Colab sends to Make.com.
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.api import ExponentialSmoothing, Holt, SimpleExpSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller

warnings.filterwarnings("ignore")

HW = "Triple Exp Smoothing (HW)"
SARIMA = "SARIMA (1,1,1)x(1,1,0,52)"
SARIMAX = "SARIMAX with Fourier & Month Exog"
SES = "Simple Exp Smoothing"
HOLT = "Double Exp Smoothing"
SNAIVE = "Seasonal Naive (Baseline)"

QUARTERS = {
    "Q1 (Jan-Mar)": [1, 2, 3],
    "Q2 (Apr-Jun)": [4, 5, 6],
    "Q3 (Jul-Sep)": [7, 8, 9],
    "Q4 (Oct-Dec)": [10, 11, 12],
}


# ---------------------------------------------------------------- helpers
def generate_exog_features(index):
    exog = pd.DataFrame(index=index)
    exog["month"] = index.month
    doy = index.dayofyear
    exog["fourier_sin"] = np.sin(2 * np.pi * doy / 365.25)
    exog["fourier_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return exog


def evaluate_forecast(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    denom = np.where(actual == 0, 1, actual)
    mae = np.mean(np.abs(actual - pred))
    rmse = np.sqrt(np.mean((actual - pred) ** 2))
    mape = np.mean(np.abs((actual - pred) / denom)) * 100
    return mae, rmse, mape


def load_series(df):
    """Accepts a dataframe with a date column (or index) and one value column."""
    df = df.copy()
    date_col = next((c for c in df.columns if c.lower() in ("date", "week", "ds")), None)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
    df.index = pd.to_datetime(df.index)
    df = df.drop(columns=[c for c in df.columns if c.lower() == "ispartial"], errors="ignore")
    value_col = "AC" if "AC" in df.columns else df.select_dtypes("number").columns[0]
    s = df[value_col].astype(float).sort_index()
    s = s.asfreq("W-SUN").interpolate(method="time")
    s.name = value_col
    return s


# ---------------------------------------------------------------- analysis
def time_series_diagnostics(s, period=52):
    dec = seasonal_decompose(s, model="additive", period=period)
    adf = adfuller(s)
    acf_vals = acf(s, nlags=min(period, len(s) // 2 - 1))
    monthly = s.groupby(s.index.month).mean()
    return {
        "trend": dec.trend,
        "seasonal": dec.seasonal,
        "resid": dec.resid,
        "adf_stat": float(adf[0]),
        "adf_p": float(adf[1]),
        "adf_crit": {k: float(v) for k, v in adf[4].items()},
        "acf": acf_vals,
        "conf": 1.96 / np.sqrt(len(s)),
        "monthly": monthly,
    }


def _fit_all(train, horizon, future_index, include_sarima, arima_order=None):
    """Fit every model on `train` and forecast `horizon` steps."""
    preds, info = {}, {}
    preds[SES] = SimpleExpSmoothing(train, initialization_method="estimated").fit(optimized=True).forecast(horizon)
    preds[HOLT] = Holt(train, initialization_method="estimated").fit(optimized=True).forecast(horizon)
    preds[HW] = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=52, initialization_method="estimated"
    ).fit().forecast(horizon)

    if arima_order is None:  # grid search by AIC, as in the notebook
        best_aic, arima_order = np.inf, (2, 1, 0)
        for p, d, q in itertools.product(range(3), range(2), range(3)):
            try:
                r = ARIMA(train, order=(p, d, q)).fit()
                if r.aic < best_aic:
                    best_aic, arima_order = r.aic, (p, d, q)
            except Exception:
                continue
    arima_name = f"ARIMA {arima_order}"
    preds[arima_name] = ARIMA(train, order=arima_order).fit().forecast(horizon)
    info["arima_order"] = arima_order

    if include_sarima:
        preds[SARIMA] = ARIMA(train, order=(1, 1, 1), seasonal_order=(1, 1, 0, 52)).fit().forecast(horizon)

    exog_tr = generate_exog_features(train.index)
    exog_fu = generate_exog_features(future_index)
    preds[SARIMAX] = ARIMA(train, order=(1, 1, 1), exog=exog_tr).fit().forecast(horizon, exog=exog_fu)

    # Seasonal naive: same week last year
    preds[SNAIVE] = pd.Series(np.resize(train.iloc[-52:].values, horizon), index=future_index)

    for k in preds:
        preds[k] = pd.Series(np.asarray(preds[k], float), index=future_index)
    return preds, info


def run_pipeline(s, test_weeks=26, horizon=52, include_sarima=True):
    train, test = s.iloc[:-test_weeks], s.iloc[-test_weeks:]

    # 1) Back-test on the hold-out period
    test_preds, info = _fit_all(train, test_weeks, test.index, include_sarima)
    rows = []
    for name, p in test_preds.items():
        mae, rmse, mape = evaluate_forecast(test, p)
        rows.append({"Model": name, "MAE": mae, "RMSE": rmse, "MAPE": mape})
    comparison = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

    # 2) Refit on the full history and forecast ahead
    future_index = pd.date_range(s.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="W-SUN")
    fut_preds, _ = _fit_all(s, horizon, future_index, include_sarima, arima_order=info["arima_order"])
    forecast_df = pd.DataFrame(fut_preds, index=future_index)

    return {
        "train": train,
        "test": test,
        "test_preds": pd.DataFrame(test_preds, index=test.index),
        "comparison": comparison,
        "forecast": forecast_df,
        "arima_order": info["arima_order"],
    }


# ---------------------------------------------------------------- decision layer
def prediction_interval(forecast, rmse, z=1.96):
    lower = np.clip(forecast - z * rmse, 0, 100)
    upper = np.clip(forecast + z * rmse, 0, 100)
    return lower, upper


def trigger_check(s, fc, surge_pct=20.0, decline_pct=-15.0, window=4):
    last = float(s.iloc[-window:].mean())
    nxt = float(fc.iloc[:window].mean())
    pct = (nxt - last) / last * 100
    flag = "SURGE" if pct >= surge_pct else "DECLINE" if pct <= decline_pct else "NORMAL"
    return last, nxt, pct, flag


def trigger_calendar(s, fc, surge_pct, decline_pct, window=4):
    """Rolls the same trigger rule forward week by week over the forecast horizon,
    so managers can see when the rule is expected to fire next."""
    combined = pd.concat([s, fc])
    n_hist = len(s)
    rows = []
    for i in range(len(fc) - window + 1):
        pos = n_hist + i
        prev = combined.iloc[pos - window:pos].mean()
        nxt = combined.iloc[pos:pos + window].mean()
        pct = (nxt - prev) / prev * 100
        flag = "SURGE" if pct >= surge_pct else "DECLINE" if pct <= decline_pct else "NORMAL"
        rows.append({"Week starting": fc.index[i], "Prior 4-wk avg": prev,
                     "Next 4-wk avg": nxt, "% change": pct, "Flag": flag})
    return pd.DataFrame(rows)


def quarterly_avg(fc):
    return {q: float(fc[fc.index.month.isin(m)].mean()) for q, m in QUARTERS.items()}


def build_payload(s, res, champion, surge_pct, decline_pct, keyword="AC", geo="IN",
                  test_weeks=26, horizon=52, exclude_baseline=True):
    """Same structure as the payload built in the Colab notebook."""
    comp = res["comparison"]
    if exclude_baseline:
        comp = comp[comp["Model"] != SNAIVE]
    best = comp[comp["Model"] == champion].iloc[0]
    fc = res["forecast"][champion]
    lower, upper = prediction_interval(fc, float(best["RMSE"]))
    last, nxt, pct, flag = trigger_check(s, fc, surge_pct, decline_pct)
    return {
        "project_name": "AC Search Demand Forecasting",
        "keyword": keyword,
        "geo": geo,
        "run_date": s.index[-1].strftime("%Y-%m-%d"),
        "data_points": int(len(s)),
        "test_weeks": int(test_weeks),
        "forecast_horizon_weeks": int(horizon),
        "best_model": {"name": champion, "MAE": float(best["MAE"]),
                       "RMSE": float(best["RMSE"]), "MAPE": float(best["MAPE"])},
        "model_comparison": [{k: (float(v) if k != "Model" else v) for k, v in r.items()}
                             for r in comp.to_dict(orient="records")],
        "last_4wk_actual_avg": last,
        "next_4wk_forecast_avg": nxt,
        "pct_change": pct,
        "thresholds": {"surge_pct": float(surge_pct), "decline_pct": float(decline_pct),
                       "trigger_flag": flag},
        "peak_week": fc.idxmax().strftime("%Y-%m-%d"),
        "peak_value": float(fc.max()),
        "quarterly_average_forecast": quarterly_avg(fc),
        "first_12_weeks_forecast": [
            {"week": fc.index[i].strftime("%Y-%m-%d"), "value": float(fc.iloc[i]),
             "lower_bound": float(lower.iloc[i]), "upper_bound": float(upper.iloc[i])}
            for i in range(min(12, len(fc)))
        ],
    }
