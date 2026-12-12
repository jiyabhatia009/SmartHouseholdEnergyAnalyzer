from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import analysis as an

st.set_page_config(page_title="Smart Household Energy Analyzer", layout="wide")
st.title("Smart Household Energy Analyzer")
st.caption("Pattern analysis, anomaly detection, multi-model forecasting and slab-based billing")

DEFAULT_FILE = Path(__file__).parent / "data" / "household_power_consumption.txt"


@st.cache_data(show_spinner="Reading and cleaning the dataset (first run takes ~20-60 s)...")
def load(src):
    hourly = an.load_hourly(src)
    return hourly, an.to_daily(hourly)


@st.cache_data(show_spinner="Training four models...")
def run_models(daily, horizon):
    return an.compare_models(daily, horizon)


# ------------------------------------------------------------------ sidebar
up = st.sidebar.file_uploader("Upload dataset (UCI format)", type=["txt", "csv"])
horizon = st.sidebar.slider("Forecast days", 7, 60, 30)
contamination = st.sidebar.slider("Anomaly sensitivity", 0.005, 0.10, 0.02, 0.005,
                                  help="Expected share of unusual days")
co2_factor = st.sidebar.number_input("CO2 factor (kg per kWh)", 0.0, 2.0, 0.82, 0.01)
fixed = st.sidebar.number_input("Fixed monthly charge (INR)", 0.0, value=100.0)

src = up if up else (DEFAULT_FILE if DEFAULT_FILE.exists() else None)
if src is None:
    st.warning("Dataset not found. Download 'Individual household electric power consumption' from the UCI "
               "repository, extract it, and place household_power_consumption.txt inside the data/ folder "
               "(or upload it from the sidebar). See README.md.")
    st.stop()
try:
    hourly, daily = load(src)
except Exception as exc:
    st.error(f"Could not read file: {exc}")
    st.stop()

anom = an.detect_anomalies(daily, contamination)
tabs = st.tabs(["Overview", "Patterns", "Anomalies", "Forecast", "Bill & Savings"])

# ------------------------------------------------------------------ Overview
with tabs[0]:
    q = an.data_quality(hourly)
    c = st.columns(4)
    c[0].metric("Period", f"{q['start']:%b %Y} to {q['end']:%b %Y}")
    c[1].metric("Daily average", f"{daily.kwh.mean():.1f} kWh")
    c[2].metric("Peak day", f"{daily.kwh.max():.1f} kWh", f"{daily.kwh.idxmax():%d %b %Y}", delta_color="off")
    c[3].metric("Missing raw data", f"{q['missing_pct']:.1f}%")
    st.plotly_chart(px.line(daily.reset_index(), x="date", y="kwh", title="Daily consumption (kWh)"),
                    use_container_width=True)
    mon = an.monthly_table(daily).reset_index()
    st.plotly_chart(px.bar(mon, x="date", y="kwh", title="Monthly consumption (kWh)"), use_container_width=True)
    split = daily[["sm1", "sm2", "sm3", "other"]].sum().rename(index=an.SM_NAMES)
    st.plotly_chart(px.pie(values=split.values, names=split.index, hole=0.45, title="Where the energy goes"),
                    use_container_width=True)

# ------------------------------------------------------------------ Patterns
with tabs[1]:
    hm = an.hour_weekday_matrix(hourly)
    st.plotly_chart(px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd",
                              labels=dict(x="Hour of day", y="", color="kWh"),
                              title="Average hourly consumption: weekday x hour"), use_container_width=True)
    a, b = st.columns(2)
    dow = daily.kwh.groupby(daily.index.day_name()).mean().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    a.plotly_chart(px.bar(dow, title="Average by day of week", labels={"value": "kWh", "date": ""}),
                   use_container_width=True)
    mo = daily.kwh.groupby(daily.index.month).mean()
    b.plotly_chart(px.line(mo, markers=True, title="Seasonality: average by month",
                           labels={"value": "kWh", "date": "Month"}), use_container_width=True)

# ------------------------------------------------------------------ Anomalies
with tabs[2]:
    flagged = anom[anom.anomaly]
    st.write(f"**{len(flagged)}** unusual days flagged out of {len(anom)} (Isolation Forest).")
    fig = px.line(anom.reset_index(), x="date", y="kwh", title="Daily consumption with anomalies")
    fig.add_trace(go.Scatter(x=flagged.index, y=flagged.kwh, mode="markers", name="Anomaly",
                             marker=dict(color="red", size=8)))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(flagged.sort_values("score", ascending=False)[["kwh", "direction", "z_vs_weekday", "score"]]
                 .round(2).rename(columns={"z_vs_weekday": "z-score vs same weekday", "score": "anomaly score"}),
                 use_container_width=True)

# ------------------------------------------------------------------ Forecast
with tabs[3]:
    table, preds, test = run_models(daily, 30)
    best = table.iloc[0]["Model"]
    st.subheader("Model comparison (hold-out: last 30 days)")
    st.dataframe(table.round(3), hide_index=True, use_container_width=True)
    st.success(f"Best model by RMSE: **{best}**")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test.index, y=test, name="Actual", line=dict(color="black", width=3)))
    for n, p in preds.items():
        fig.add_trace(go.Scatter(x=p.index, y=p, name=n, line=dict(dash="dot")))
    fig.update_layout(title="Hold-out predictions vs actual", yaxis_title="kWh")
    st.plotly_chart(fig, use_container_width=True)

    choice = st.selectbox("Model for the future forecast", table.Model.tolist(), index=0)
    fut = an.forecast_future(daily, choice, horizon)
    hist = daily.kwh.iloc[-90:].reset_index()
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=hist.date, y=hist.kwh, name="Last 90 days"))
    fig2.add_trace(go.Scatter(x=fut.date, y=fut.kwh, name=f"Forecast ({choice})"))
    fig2.update_layout(title=f"Next {horizon} days", yaxis_title="kWh")
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(fut, hide_index=True)
    st.download_button("Download forecast CSV", fut.to_csv(index=False), "forecast.csv", "text/csv")
    st.session_state["fut"] = fut

# ------------------------------------------------------------------ Bill & Savings
with tabs[4]:
    st.subheader("Tariff slabs (editable)")
    slabs = st.data_editor(an.DEFAULT_SLABS, hide_index=True, num_rows="fixed")
    mon = an.monthly_table(daily)
    full = mon[mon.days >= 28]
    pick = st.selectbox("Month to bill", full.index.strftime("%b %Y").tolist()[::-1])
    kwh = float(full.loc[pd.to_datetime(pick, format="%b %Y"), "kwh"])
    b1, b2, b3 = st.columns(3)
    b1.metric("Consumption", f"{kwh:,.0f} kWh")
    b2.metric("Slab bill", f"INR {an.slab_bill(kwh, slabs, fixed):,.0f}")
    b3.metric("CO2 emitted", f"{an.co2_kg(kwh, co2_factor):,.0f} kg")
    fut = st.session_state.get("fut")
    if fut is not None:
        tot = fut.kwh.sum()
        st.info(f"Forecast for the next {len(fut)} days: **{tot:,.0f} kWh**, estimated bill "
                f"**INR {an.slab_bill(tot * 30 / len(fut), slabs, fixed):,.0f}** (scaled to 30 days), "
                f"about **{an.co2_kg(tot, co2_factor):,.0f} kg CO2**.")
    st.subheader("Saving tips from your data")
    for t in an.saving_tips(daily, hourly, anom):
        st.write("- " + t)
    st.caption("Bills are indicative: taxes and surcharges are excluded.")