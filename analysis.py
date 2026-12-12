"""Core logic for the Smart Household Energy Analyzer (no Streamlit code here)."""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

SM_NAMES = {"sm1": "Kitchen", "sm2": "Laundry", "sm3": "Water heater / AC", "other": "Other appliances"}


# ---------------------------------------------------------------- 1. LOADING
def load_hourly(source):
    """Read the UCI household file (';' separated, '?' = missing) and return hourly kWh.

    Columns returned: kwh, sm1, sm2, sm3, other  (all in kWh per hour).
    """
    df = pd.read_csv(source, sep=";", na_values=["?", ""], low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    needed = {"date", "time", "global_active_power", "sub_metering_1", "sub_metering_2", "sub_metering_3"}
    if not needed.issubset(df.columns):
        raise ValueError(f"File must contain columns: {sorted(needed)}")
    df.index = pd.to_datetime(df["date"] + " " + df["time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df = df[df.index.notna()].sort_index()
    cols = ["global_active_power", "sub_metering_1", "sub_metering_2", "sub_metering_3"]
    df = df[cols].apply(pd.to_numeric, errors="coerce")
    # kW averaged over an hour equals kWh; sub-meters are Wh per minute -> mean*60/1000 = kWh per hour
    hourly = pd.DataFrame({
        "kwh": df["global_active_power"].resample("h").mean(),
        "sm1": df["sub_metering_1"].resample("h").mean() * 0.06,
        "sm2": df["sub_metering_2"].resample("h").mean() * 0.06,
        "sm3": df["sub_metering_3"].resample("h").mean() * 0.06,
    })
    hourly["other"] = (hourly.kwh - hourly[["sm1", "sm2", "sm3"]].sum(axis=1)).clip(lower=0)
    return hourly


def to_daily(hourly, max_gap_days=7):
    """Sum hourly to daily. Days with any missing hour become NaN, then short gaps are interpolated."""
    ok = hourly.notna().all(axis=1).resample("D").sum() == 24
    daily = hourly.resample("D").sum(min_count=1)
    daily[~ok] = np.nan
    daily = daily.interpolate(limit=max_gap_days, limit_area="inside").dropna()
    daily.index.name = "date"
    return daily.asfreq("D").interpolate(limit=max_gap_days).dropna()


def data_quality(hourly):
    return {
        "hours": len(hourly),
        "missing_pct": float(hourly["kwh"].isna().mean() * 100),
        "start": hourly.index.min(),
        "end": hourly.index.max(),
    }


# ---------------------------------------------------------------- 2. PATTERNS
def hour_weekday_matrix(hourly):
    h = hourly["kwh"].dropna().to_frame()
    h["dow"], h["hour"] = h.index.dayofweek, h.index.hour
    m = h.pivot_table(index="dow", columns="hour", values="kwh", aggfunc="mean")
    m.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return m


def monthly_table(daily):
    m = daily.resample("MS").sum()
    m["days"] = daily["kwh"].resample("MS").count()
    return m


# ---------------------------------------------------------------- 3. ANOMALIES
def detect_anomalies(daily, contamination=0.02, seed=42):
    """Isolation Forest on kWh + appliance split, plus a weekday-adjusted z-score for explanation."""
    X = daily[["kwh", "sm1", "sm2", "sm3", "other"]]
    iso = IsolationForest(contamination=contamination, random_state=seed).fit(X)
    out = daily[["kwh"]].copy()
    out["anomaly"] = iso.predict(X) == -1
    out["score"] = -iso.score_samples(X)
    base = daily["kwh"].groupby(daily.index.dayofweek).transform("mean")
    sd = daily["kwh"].groupby(daily.index.dayofweek).transform("std")
    out["z_vs_weekday"] = ((daily["kwh"] - base) / sd).round(2)
    out["direction"] = np.where(out.z_vs_weekday >= 0, "High", "Low")
    return out


# ---------------------------------------------------------------- 4. FORECASTING
def calendar_features(idx, t0):
    t = (idx - t0).days.values
    doy = 2 * np.pi * idx.dayofyear.values / 365.25
    dow = 2 * np.pi * idx.dayofweek.values / 7
    return np.column_stack([t, np.sin(doy), np.cos(doy), np.sin(dow), np.cos(dow),
                            (idx.dayofweek.values >= 5).astype(int)])


def _metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAPE %": float(np.mean(np.abs((y - p) / y)) * 100)}


def _predict(name, train, future_idx):
    """Fit one model on `train` (a daily kWh Series) and predict `future_idx`."""
    if name == "SARIMA":
        res = SARIMAX(train.iloc[-365:], order=(1, 0, 1), seasonal_order=(1, 1, 1, 7)).fit(disp=False, maxiter=50)
        return np.asarray(res.forecast(len(future_idx)))
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    t0 = train.index[0]
    m = models[name].fit(calendar_features(train.index, t0), train.values)
    return m.predict(calendar_features(future_idx, t0))


MODEL_NAMES = ["Linear Regression", "Random Forest", "Gradient Boosting", "SARIMA"]


def compare_models(daily, horizon=30, names=MODEL_NAMES):
    """Hold out the last `horizon` days, score every model, return metrics + holdout predictions."""
    y = daily["kwh"]
    if len(y) < 200:
        raise ValueError("Need at least 200 days of data for model comparison.")
    train, test = y.iloc[:-horizon], y.iloc[-horizon:]
    rows, preds = [], {}
    for n in names:
        try:
            p = np.maximum(0, _predict(n, train, test.index))
            preds[n] = pd.Series(p, index=test.index)
            rows.append({"Model": n, **_metrics(test, p)})
        except Exception as exc:  # keep going if one model fails
            rows.append({"Model": n, "MAE": np.nan, "RMSE": np.nan, "MAPE %": np.nan})
    table = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return table, preds, test


def forecast_future(daily, model_name, horizon=30):
    y = daily["kwh"]
    idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.DataFrame({"date": idx, "kwh": np.maximum(0, _predict(model_name, y, idx)).round(2)})


# ---------------------------------------------------------------- 5. BILL, CO2, TIPS
DEFAULT_SLABS = pd.DataFrame({"Up to (kWh)": [100.0, 200.0, 400.0, 1e9], "Rate (INR/kWh)": [3.0, 5.0, 7.0, 9.0]})


def slab_bill(kwh, slabs, fixed=0.0):
    """Progressive slab billing: each block of units is charged at its own rate."""
    bill, prev = 0.0, 0.0
    for upto, rate in zip(slabs.iloc[:, 0], slabs.iloc[:, 1]):
        if kwh > prev:
            bill += (min(kwh, upto) - prev) * rate
        prev = upto
    return round(bill + fixed, 2)


def co2_kg(kwh, factor=0.82):
    return kwh * factor


def saving_tips(daily, hourly, anomalies):
    tips = []
    share = daily[["sm1", "sm2", "sm3", "other"]].sum()
    share = share / share.sum() * 100
    top = share.idxmax()
    tips.append(f"{SM_NAMES[top]} is your biggest consumer ({share[top]:.0f}% of energy). Start savings there.")
    if share["sm3"] > 25:
        tips.append("Water heater / AC uses over a quarter of energy: lower the thermostat, insulate the tank, or use a timer.")
    hrs = hourly["kwh"].groupby(hourly.index.hour).mean()
    peak = int(hrs.idxmax())
    tips.append(f"Usage peaks around {peak:02d}:00. Shifting heavy appliances (washer, iron) away from this hour can cut peak load.")
    wk = daily["kwh"].groupby(daily.index.dayofweek >= 5).mean()
    if wk.get(True, 0) > wk.get(False, 1) * 1.1:
        tips.append("Weekends use noticeably more than weekdays: check for appliances left running at home.")
    n_hi = int(((anomalies.anomaly) & (anomalies.direction == "High")).sum())
    if n_hi:
        tips.append(f"{n_hi} unusually HIGH days were flagged. Review them in the Anomalies tab for causes (guests, heating, faulty appliance).")
    return tips