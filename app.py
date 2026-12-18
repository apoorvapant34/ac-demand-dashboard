"""
AC Demand Intelligence Dashboard
Interactive GUI for the AC search-demand forecasting + Make.com AI Agent project.

Run locally:   streamlit run app.py
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

import forecasting as F

st.set_page_config(page_title="AC Demand Intelligence", page_icon="❄️", layout="wide")

# ------------------------------------------------------------------ style
NAVY, GREEN, BLUE, ORANGE, RED, GREY = "#1F2A44", "#16A34A", "#2563EB", "#EA580C", "#DC2626", "#94A3B8"
MODEL_COLORS = {
    F.HW: GREEN, F.SARIMA: "#0F766E", F.SARIMAX: BLUE, F.SNAIVE: GREY,
    F.SES: ORANGE, F.HOLT: RED,
}
FLAG_STYLE = {"SURGE": ("#16A34A", "▲"), "DECLINE": ("#DC2626", "▼"), "NORMAL": ("#64748B", "●")}


def color_for(model):
    return MODEL_COLORS.get(model, "#7C3AED")  # ARIMA → purple


def base_layout(fig, title=None, height=420, y_title="Search interest index (0–100)", index_axis=None):
    fig.update_layout(
        title=dict(text=title, x=0, y=0.98, yanchor="top", font=dict(size=15)) if title else None,
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=90 if title else 40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F7")
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2F7", title=y_title)
    if index_axis if index_axis is not None else (y_title or "").startswith("Search interest"):
        fig.update_yaxes(range=[0, 105])
    return fig


st.markdown("""
<style>
  .block-container {padding-top: 1.6rem;}
  div[data-testid="stMetric"] {background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:10px 14px;}
  .flag {display:inline-block;padding:6px 14px;border-radius:999px;color:white;font-weight:600;font-size:0.95rem;}
  .note {background:#F1F5F9;border-left:4px solid #64748B;padding:10px 14px;border-radius:6px;font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("❄️ AC Demand Intelligence")
st.sidebar.caption("Google Trends · India · keyword “AC”")

st.sidebar.subheader("1 · Data")
source = st.sidebar.radio("Data source", ["Bundled dataset (Colab run)", "Upload CSV", "Live Google Trends"],
                          help="The bundled dataset is the exact 261-week series used in the Colab notebook.")


@st.cache_data(show_spinner=False)
def load_bundled():
    return F.load_series(pd.read_csv("data/ac_trends_history.csv"))


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_live(keyword, geo):
    from pytrends.request import TrendReq
    py = TrendReq(hl="en-US", tz=330)
    py.build_payload([keyword], timeframe="today 5-y", geo=geo)
    df = py.interest_over_time()
    if "isPartial" in df.columns:
        df = df[df["isPartial"] != True]  # noqa: E712
    return F.load_series(df[[keyword]].rename(columns={keyword: "AC"}))


series = None
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV with a date column and a value column", type="csv")
    if up is not None:
        series = F.load_series(pd.read_csv(up))
elif source == "Live Google Trends":
    kw = st.sidebar.text_input("Keyword", "AC")
    geo = st.sidebar.text_input("Region code", "IN")
    try:
        with st.spinner("Fetching Google Trends…"):
            series = load_live(kw, geo)
    except Exception as e:
        st.sidebar.error(f"Google Trends request failed ({e.__class__.__name__}). Using bundled data.")
if series is None:
    series = load_bundled()

st.sidebar.subheader("2 · Modelling")
test_weeks = st.sidebar.slider("Hold-out test period (weeks)", 13, 52, 26, step=1)
horizon = st.sidebar.slider("Forecast horizon (weeks)", 12, 52, 52, step=4)
include_sarima = st.sidebar.checkbox("Include SARIMA", True)
st.sidebar.caption("Default settings load saved results instantly. Changing them refits every model, "
                   "which can take a minute on the free Streamlit server.")


@st.cache_data(show_spinner=False)
def cached_pipeline(values, index, test_weeks, horizon, include_sarima):
    s = pd.Series(list(values), index=pd.DatetimeIndex(pd.to_datetime(list(index)), freq="W-SUN"), name="AC", dtype=float)
    pre = load_precomputed(s, test_weeks, horizon, include_sarima)
    if pre is not None:
        return pre
    return F.run_pipeline(s, test_weeks, horizon, include_sarima)


def load_precomputed(s, test_weeks, horizon, include_sarima, folder="data/precomputed"):
    """Results saved by precompute.py. Used only when the data and settings match exactly,
    so the dashboard opens instantly without refitting every model on start-up."""
    try:
        meta = json.load(open(f"{folder}/meta.json"))
        if (meta["test_weeks"], meta["horizon"], meta["include_sarima"]) != (test_weeks, horizon, include_sarima):
            return None
        if meta["n_obs"] != len(s) or meta["last_date"] != s.index[-1].strftime("%Y-%m-%d") \
                or abs(meta["checksum"] - float(s.sum())) > 1e-6:
            return None
        read = lambda f: pd.read_csv(f"{folder}/{f}", index_col="date", parse_dates=["date"])
        test_preds, forecast = read("test_preds.csv"), read("forecast.csv")
        test_preds.index.freq = forecast.index.freq = "W-SUN"
        return {
            "train": s.iloc[:-test_weeks],
            "test": s.iloc[-test_weeks:],
            "test_preds": test_preds,
            "comparison": pd.read_csv(f"{folder}/comparison.csv"),
            "forecast": forecast,
            "arima_order": tuple(meta["arima_order"]),
        }
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def cached_diag(values, index):
    s = pd.Series(list(values), index=pd.DatetimeIndex(pd.to_datetime(list(index)), freq="W-SUN"), dtype=float)
    return F.time_series_diagnostics(s)


with st.spinner("Fitting forecasting models…"):
    res = cached_pipeline(tuple(series.values.tolist()), tuple(series.index.strftime("%Y-%m-%d")), test_weeks, horizon, include_sarima)
diag = cached_diag(tuple(series.values.tolist()), tuple(series.index.strftime("%Y-%m-%d")))

comp = res["comparison"]
models = list(comp["Model"])
candidate_models = [m for m in models if m != F.SNAIVE]
default_champ = F.HW if F.HW in candidate_models else candidate_models[0]
champion = st.sidebar.selectbox("Champion model (sent to Make.com)", candidate_models,
                                index=candidate_models.index(default_champ))
lowest_rmse = candidate_models[0]

st.sidebar.subheader("3 · Trigger rules")
surge_pct = st.sidebar.number_input("SURGE if 4-wk change ≥ (%)", value=20.0, step=1.0)
decline_pct = st.sidebar.number_input("DECLINE if 4-wk change ≤ (%)", value=-15.0, step=1.0)

# ------------------------------------------------------------------ core numbers
champ_row = comp[comp["Model"] == champion].iloc[0]
fc = res["forecast"][champion]
lower, upper = F.prediction_interval(fc, float(champ_row["RMSE"]))
last4, next4, pct, flag = F.trigger_check(series, fc, surge_pct, decline_pct)
payload = F.build_payload(series, res, champion, surge_pct, decline_pct,
                          test_weeks=test_weeks, horizon=horizon)

# ------------------------------------------------------------------ header
c1, c2 = st.columns([3, 1])
with c1:
    st.title("AC Search-Demand Forecast & AI Agent Monitor")
    st.caption(f"Data through **{series.index[-1]:%d %b %Y}** · {len(series)} weekly observations · "
               f"champion model **{champion}**")
with c2:
    colr, icon = FLAG_STYLE[flag]
    st.markdown(f"<div style='text-align:right;margin-top:28px'><span class='flag' style='background:{colr}'>"
                f"{icon} Trigger: {flag}</span></div>", unsafe_allow_html=True)

tabs = st.tabs(["📊 Overview", "📈 Trend & Seasonality", "⚖️ Model Comparison",
                "🔮 Forecast", "🚦 Trigger Monitor", "🤖 AI Agent & Webhook"])

# ================================================================== 1 OVERVIEW
with tabs[0]:
    k = st.columns(5)
    yoy = (series.iloc[-52:].mean() / series.iloc[-104:-52].mean() - 1) * 100
    k[0].metric("Latest week index", f"{series.iloc[-1]:.0f}",
                f"{series.iloc[-1] - series.iloc[-2]:+.0f} vs prior week")
    k[1].metric("Last 52-wk average", f"{series.iloc[-52:].mean():.1f}", f"{yoy:+.1f}% YoY")
    k[2].metric("Next 4-wk forecast avg", f"{next4:.1f}", f"{pct:+.1f}% vs last 4 wks")
    k[3].metric("Forecast peak", f"{fc.max():.1f}", f"week of {fc.idxmax():%d %b %Y}", delta_color="off")
    k[4].metric(f"Champion test MAPE", f"{champ_row['MAPE']:.1f}%", f"RMSE {champ_row['RMSE']:.2f}",
                delta_color="off")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series, mode="markers", name="Weekly search interest",
                             marker=dict(color=BLUE, size=5, opacity=0.55)))
    fig.add_trace(go.Scatter(x=series.index, y=series.rolling(13, min_periods=1).mean(),
                             name="13-week rolling mean", line=dict(color=ORANGE, width=3)))
    fig.add_trace(go.Scatter(x=fc.index, y=fc, name=f"Forecast ({champion})",
                             line=dict(color=GREEN, width=3, dash="dot")))
    base_layout(fig, "Five years of history and the next forecast horizon", 440)
    st.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    with a:
        st.markdown("**Descriptive statistics**")
        st.dataframe(series.describe().to_frame("Search index").T.round(2), width="stretch")
    with b:
        st.markdown("**What this dashboard answers**")
        st.markdown(
            "- When does AC search demand peak, and how strong is the seasonal cycle?\n"
            "- Which forecasting model is most accurate on unseen weeks?\n"
            "- What demand is expected over the coming year, with what uncertainty?\n"
            "- Has the trigger rule fired, and what did the AI Agent recommend?")
    with st.expander("Raw weekly data"):
        st.dataframe(series.to_frame().sort_index(ascending=False), width="stretch", height=260)
        st.download_button("Download history CSV", series.to_csv().encode(), "ac_history.csv", "text/csv")

# ================================================================== 2 TREND & SEASONALITY
with tabs[1]:
    years = sorted(series.index.year.unique())
    sel_years = st.multiselect("Years to overlay", years, default=years[-4:])
    left, right = st.columns([3, 2])
    with left:
        yo = series.to_frame("v")
        yo["year"], yo["week"] = yo.index.year, yo.index.isocalendar().week.astype(int)
        fig = go.Figure()
        palette = ["#CBD5E1", "#94A3B8", "#64748B", BLUE, GREEN, ORANGE]
        for i, y in enumerate(sel_years):
            d = yo[yo["year"] == y].sort_values("week")
            fig.add_trace(go.Scatter(x=d["week"], y=d["v"], name=str(y),
                                     line=dict(width=3 if y == years[-1] else 2,
                                               color=palette[-len(sel_years):][i] if len(sel_years) <= 6 else None)))
        fig.add_vrect(x0=14, x1=22, fillcolor=ORANGE, opacity=0.08, line_width=0,
                      annotation_text="Peak window (Apr–Jun)", annotation_position="top left")
        base_layout(fig, "Year-over-year seasonal cycle", 420)
        fig.update_xaxes(title="ISO week of year")
        fig.update_layout(hovermode="x")
        st.plotly_chart(fig, width="stretch")
    with right:
        m = diag["monthly"]
        names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig = go.Figure(go.Bar(x=[names[i - 1] for i in m.index], y=m.values,
                               marker_color=[ORANGE if v > m.mean() else "#93C5FD" for v in m.values],
                               text=[f"{v:.0f}" for v in m.values], textposition="outside"))
        fig.add_hline(y=m.mean(), line_dash="dash", line_color=RED,
                      annotation_text=f"Mean {m.mean():.1f}", annotation_position="top right")
        base_layout(fig, "Average interest by month", 420)
        fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Additive seasonal decomposition (period = 52 weeks)**")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=("Observed", "Trend", "Seasonal", "Residual"))
    fig.add_trace(go.Scatter(x=series.index, y=series, line=dict(color=NAVY)), 1, 1)
    fig.add_trace(go.Scatter(x=series.index, y=diag["trend"], line=dict(color=ORANGE, width=3)), 2, 1)
    fig.add_trace(go.Scatter(x=series.index, y=diag["seasonal"], line=dict(color=GREEN)), 3, 1)
    fig.add_trace(go.Scatter(x=series.index, y=diag["resid"], mode="markers",
                             marker=dict(color=GREY, size=4)), 4, 1)
    fig.update_layout(height=640, showlegend=False, plot_bgcolor="white", margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F7")
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2F7")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**Augmented Dickey-Fuller test**")
        stationary = diag["adf_p"] < 0.05
        st.metric("ADF statistic", f"{diag['adf_stat']:.3f}", f"p-value {diag['adf_p']:.4f}", delta_color="off")
        st.markdown(f"Critical values: " + ", ".join(f"{k} = {v:.2f}" for k, v in diag["adf_crit"].items()))
        st.markdown(f"<div class='note'>{'Stationary at the 5% level: the series reverts to a stable mean, '
                    'with variation driven mainly by the annual cycle.' if stationary else
                    'Non-stationary at the 5% level: differencing is needed before ARIMA modelling.'}</div>",
                    unsafe_allow_html=True)
    with c2:
        a = diag["acf"]
        fig = go.Figure(go.Bar(x=list(range(len(a))), y=a, marker_color=BLUE))
        fig.add_hrect(y0=-diag["conf"], y1=diag["conf"], fillcolor=GREY, opacity=0.2, line_width=0)
        base_layout(fig, "Autocorrelation (ACF) up to lag 52", 300, "ACF")
        fig.update_xaxes(title="Lag (weeks)")
        fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, width="stretch")

# ================================================================== 3 MODEL COMPARISON
with tabs[2]:
    st.markdown(f"Time-based split: trained on **{len(res['train'])} weeks** "
                f"({res['train'].index[0]:%b %Y} – {res['train'].index[-1]:%b %Y}), "
                f"tested on the last **{len(res['test'])} weeks** "
                f"({res['test'].index[0]:%b %Y} – {res['test'].index[-1]:%b %Y}). No shuffling.")
    if champion != lowest_rmse:
        st.info(f"On this split, **{lowest_rmse}** has the lowest RMSE "
                f"({comp.loc[comp.Model == lowest_rmse, 'RMSE'].iloc[0]:.2f}). The selected champion, "
                f"**{champion}**, is within "
                f"{champ_row['RMSE'] - comp.loc[comp.Model == lowest_rmse, 'RMSE'].iloc[0]:.2f} RMSE points. "
                "You can change the champion in the sidebar.")

    show = comp.copy()
    show.insert(0, "Rank", range(1, len(show) + 1))
    show["Seasonal?"] = show["Model"].isin([F.HW, F.SARIMA, F.SARIMAX, F.SNAIVE]).map({True: "Yes", False: "No"})
    show["Beats naive?"] = np.where(show["RMSE"] < comp.loc[comp.Model == F.SNAIVE, "RMSE"].iloc[0], "✅", "—")
    st.dataframe(
        show.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE": "{:.1f}%"})
            .background_gradient(subset=["MAE", "RMSE", "MAPE"], cmap="RdYlGn_r")
            .apply(lambda r: ["font-weight:700" if r["Model"] == champion else "" for _ in r], axis=1),
        width="stretch", hide_index=True)

    metric = st.radio("Error metric", ["RMSE", "MAE", "MAPE"], horizontal=True)
    d = comp.sort_values(metric)
    fig = go.Figure(go.Bar(y=d["Model"], x=d[metric], orientation="h",
                           marker_color=[color_for(mm) for mm in d["Model"]],
                           text=[f"{v:.2f}{'%' if metric == 'MAPE' else ''}" for v in d[metric]],
                           textposition="outside"))
    base_layout(fig, f"{metric} on the hold-out period (lower is better)", 360, None)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")

    chosen = st.multiselect("Models to plot against actuals", models,
                            default=[mm for mm in [F.HW, F.SARIMA, F.SARIMAX, F.SNAIVE] if mm in models])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["train"].index[-26:], y=res["train"].iloc[-26:], name="Training data",
                             line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=res["test"].index, y=res["test"], name="Actual (test)",
                             line=dict(color=NAVY, width=4)))
    for mm in chosen:
        fig.add_trace(go.Scatter(x=res["test"].index, y=res["test_preds"][mm], name=mm,
                                 line=dict(color=color_for(mm), width=2,
                                           dash="solid" if mm == champion else "dash")))
    fig.add_vline(x=res["test"].index[0], line_dash="dot", line_color=GREY)
    base_layout(fig, "Back-test: forecasts vs actual values on unseen weeks", 440)
    st.plotly_chart(fig, width="stretch")

    resid = res["test"] - res["test_preds"][champion]
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Residuals over time — {champion}", "Residual distribution"))
    fig.add_trace(go.Scatter(x=resid.index, y=resid, mode="lines+markers", line=dict(color=RED)), 1, 1)
    fig.add_hline(y=0, line_dash="dash", line_color=NAVY, row=1, col=1)
    fig.add_trace(go.Histogram(x=resid, marker_color=NAVY, nbinsx=12), 1, 2)
    fig.update_layout(height=320, showlegend=False, plot_bgcolor="white", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    bias = "over-forecast" if resid.mean() < 0 else "under-forecast"
    st.caption(f"Mean residual {resid.mean():+.2f}: on average the champion {bias} the test weeks by "
               f"{abs(resid.mean()):.2f} index points. Non-seasonal models (SES, Holt, ARIMA) produce flat "
               f"lines and miss the seasonal pattern.")

# ================================================================== 4 FORECAST
with tabs[3]:
    compare = st.multiselect("Overlay other models", [mm for mm in models if mm != champion],
                             default=[mm for mm in [F.SARIMA, F.SNAIVE] if mm in models and mm != champion])
    hist_weeks = st.slider("History shown (weeks)", 26, len(series), 104, step=13)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index[-hist_weeks:], y=series.iloc[-hist_weeks:], name="Actual",
                             line=dict(color=NAVY, width=3)))
    fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]),
                             y=list(upper) + list(lower[::-1]), fill="toself",
                             fillcolor="rgba(22,163,74,0.13)", line=dict(width=0),
                             name="95% prediction interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc, name=f"{champion} (champion)", line=dict(color=GREEN, width=4)))
    for mm in compare:
        fig.add_trace(go.Scatter(x=fc.index, y=res["forecast"][mm], name=mm,
                                 line=dict(color=color_for(mm), width=2, dash="dash")))
    fig.add_annotation(x=fc.idxmax(), y=fc.max(), text=f"Peak {fc.max():.1f}<br>{fc.idxmax():%d %b %Y}",
                       showarrow=True, arrowhead=2, ay=-40, bgcolor="white")
    base_layout(fig, f"{horizon}-week forecast with uncertainty band (±1.96 × test RMSE)", 480)
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Quarterly average forecast**")
        q = pd.DataFrame({mm: F.quarterly_avg(res["forecast"][mm]) for mm in [champion] + compare}).round(1)
        st.dataframe(q, width="stretch")
    with c2:
        st.markdown("**Forecast peak by model**")
        pk = pd.DataFrame([{"Model": mm, "Peak week": res["forecast"][mm].idxmax().strftime("%d %b %Y"),
                            "Peak value": round(res["forecast"][mm].max(), 1),
                            "52-wk total vs prior 52 wks": f"{(res['forecast'][mm].sum() / series.iloc[-len(fc):].sum() - 1) * 100:+.1f}%"}
                           for mm in models])
        st.dataframe(pk, width="stretch", hide_index=True)

    table = pd.DataFrame({"Week": fc.index.strftime("%Y-%m-%d"), "Forecast": fc.values.round(2),
                          "Lower 95%": lower.values.round(2), "Upper 95%": upper.values.round(2)})
    with st.expander("Weekly forecast table"):
        st.dataframe(table, width="stretch", hide_index=True, height=300)
    st.download_button("Download all model forecasts (CSV)", res["forecast"].round(3).to_csv().encode(),
                       "ac_demand_forecast.csv", "text/csv")
    st.markdown("<div class='note'>The index is a relative measure of search interest (100 = the busiest week "
                "in the 5-year window), used as a proxy for consumer demand. It is not unit sales.</div>",
                unsafe_allow_html=True)

# ================================================================== 5 TRIGGER MONITOR
with tabs[4]:
    st.markdown("The same objective rule used in the Colab payload and in the Make.com router: compare the "
                "**next 4 forecast weeks** with the **last 4 actual weeks**.")
    c1, c2 = st.columns([2, 3])
    with c1:
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=pct, number=dict(suffix="%", valueformat="+.1f"),
            title=dict(text="4-week forecast change"),
            gauge=dict(axis=dict(range=[min(-50, decline_pct - 10, pct - 5), max(60, surge_pct + 10, pct + 5)]),
                       bar=dict(color=NAVY),
                       steps=[dict(range=[-100, decline_pct], color="#FECACA"),
                              dict(range=[decline_pct, surge_pct], color="#E2E8F0"),
                              dict(range=[surge_pct, 200], color="#BBF7D0")])))
        g.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(g, width="stretch")
    with c2:
        m = st.columns(3)
        m[0].metric("Last 4 weeks (actual)", f"{last4:.2f}")
        m[1].metric("Next 4 weeks (forecast)", f"{next4:.2f}")
        m[2].metric("Change", f"{pct:+.2f}%")
        colr, icon = FLAG_STYLE[flag]
        route = {"SURGE": "Router → SURGE path: AI Agent drafts a scale-up plan (marketing + inventory) for approval.",
                 "DECLINE": "Router → DECLINE path: AI Agent drafts a cost-control / promotion plan for approval.",
                 "NORMAL": "Router → NORMAL path: no escalation; the run is logged for monitoring."}[flag]
        st.markdown(f"<span class='flag' style='background:{colr}'>{icon} {flag}</span>", unsafe_allow_html=True)
        st.markdown(f"**Rule:** SURGE if change ≥ {surge_pct:+.0f}% · DECLINE if change ≤ {decline_pct:+.0f}% · otherwise NORMAL")
        st.markdown(f"**Expected workflow:** {route}")

    st.markdown("#### When is the rule expected to fire next?")
    cal = F.trigger_calendar(series, fc, surge_pct, decline_pct)
    fig = go.Figure(go.Bar(x=cal["Week starting"], y=cal["% change"],
                           marker_color=[FLAG_STYLE[f][0] for f in cal["Flag"]],
                           customdata=cal[["Prior 4-wk avg", "Next 4-wk avg", "Flag"]],
                           hovertemplate="%{x|%d %b %Y}<br>Change %{y:+.1f}%<br>Prior %{customdata[0]:.1f} → "
                                         "Next %{customdata[1]:.1f}<br>%{customdata[2]}<extra></extra>"))
    fig.add_hline(y=surge_pct, line_dash="dash", line_color=GREEN, annotation_text="Surge threshold")
    fig.add_hline(y=decline_pct, line_dash="dash", line_color=RED, annotation_text="Decline threshold")
    base_layout(fig, "Rolling 4-week change across the forecast horizon", 360, "% change")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    events = cal[cal["Flag"] != "NORMAL"]
    if len(events):
        first = {f: events[events.Flag == f]["Week starting"].min() for f in ["SURGE", "DECLINE"]}
        msg = " · ".join(f"first projected **{f}**: {d:%d %b %Y}" for f, d in first.items() if pd.notna(d))
        st.markdown(f"Projection, assuming the forecast holds: {msg}.")
        st.dataframe(events.assign(**{"Week starting": events["Week starting"].dt.strftime("%Y-%m-%d")})
                     .round(2), width="stretch", hide_index=True, height=220)
    else:
        st.markdown("No SURGE or DECLINE projected within the horizon under the current thresholds.")

# ================================================================== 6 AI AGENT & WEBHOOK
with tabs[5]:
    st.markdown("Colab (or this dashboard) sends the forecast to Make.com through a webhook. The Make.com router "
                "checks `trigger_flag`; the AI Agent reads the actual forecast values and metrics, writes the "
                "recommendation, and the action waits for human approval.")

    st.markdown("""
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0 18px 0;font-size:0.88rem">
      <span style="background:#E0E7FF;padding:8px 12px;border-radius:8px">🐍 Colab: forecast + metrics</span>→
      <span style="background:#E0E7FF;padding:8px 12px;border-radius:8px">🔗 Webhook (JSON payload)</span>→
      <span style="background:#FEF3C7;padding:8px 12px;border-radius:8px">🔀 Router: SURGE / DECLINE / NORMAL</span>→
      <span style="background:#DCFCE7;padding:8px 12px;border-radius:8px">🤖 AI Agent: interpret + recommend</span>→
      <span style="background:#FCE7F3;padding:8px 12px;border-radius:8px">🧑‍💼 Human approval</span>→
      <span style="background:#F1F5F9;padding:8px 12px;border-radius:8px">📧 Email · 📄 Sheet log</span>
    </div>""", unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Webhook payload (live)")
        st.caption("Same JSON structure as the Colab notebook. It updates when you change the sidebar settings.")
        st.json(payload, expanded=1)
        st.download_button("Download payload.json", json.dumps(payload, indent=2).encode(),
                           f"payload_{datetime.now():%Y%m%d_%H%M%S}.json", "application/json")

    with right:
        st.markdown("#### Send to Make.com")
        default_url = ""
        try:
            default_url = st.secrets.get("MAKE_WEBHOOK_URL", "")
        except Exception:
            pass
        url = st.text_input("Webhook URL", value=default_url, type="password",
                            help="Stored in .streamlit/secrets.toml as MAKE_WEBHOOK_URL, or paste it here.")
        test_mode = st.selectbox("Routing test (optional)", ["Use real result", "Force SURGE", "Force DECLINE",
                                                             "Force NORMAL"])
        approve = st.checkbox("I have reviewed the forecast and approve sending it to the AI Agent")
        send_payload = json.loads(json.dumps(payload))
        if test_mode != "Use real result":
            send_payload["thresholds"]["trigger_flag"] = test_mode.split()[-1]
            send_payload["test_mode"] = True
        if st.button("🚀 Send forecast to Make.com", type="primary", disabled=not (approve and url)):
            try:
                r = requests.post(url, json=send_payload, timeout=60)
                st.session_state["last_response"] = {"status": r.status_code, "body": r.text,
                                                     "sent_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                     "flag": send_payload["thresholds"]["trigger_flag"]}
            except requests.RequestException as e:
                st.session_state["last_response"] = {"status": "error", "body": str(e),
                                                     "sent_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                     "flag": send_payload["thresholds"]["trigger_flag"]}
        lr = st.session_state.get("last_response")
        if lr:
            ok = lr["status"] == 200
            (st.success if ok else st.error)(f"{lr['sent_at']} · flag {lr['flag']} · HTTP {lr['status']}")
            body = lr["body"]
            try:
                parsed = json.loads(body)
                rec = parsed.get("recommendation") or parsed.get("agent_output") or parsed.get("output")
                if rec:
                    st.markdown("**AI Agent response**")
                    st.markdown(rec)
                st.json(parsed, expanded=False)
            except (ValueError, AttributeError):
                if body and body.strip().lower() != "accepted":
                    st.markdown("**AI Agent response**")
                    st.markdown(body)
                else:
                    st.caption("Make.com returned “Accepted”. To show the agent's text here, end the scenario with a "
                               "Webhook response module that returns the agent output.")

    st.divider()
    st.markdown("#### AI Agent outputs log")
    st.caption("Recommendations written by the Make.com AI Agent. Publish the Google Sheet that the scenario writes "
               "to (File → Share → Publish to web → CSV) and paste the link, or upload an export.")
    log_url = ""
    try:
        log_url = st.secrets.get("AGENT_LOG_CSV_URL", "")
    except Exception:
        pass
    lc1, lc2 = st.columns(2)
    log_url = lc1.text_input("Published Google Sheet CSV link", value=log_url)
    log_file = lc2.file_uploader("…or upload the log as CSV", type="csv", key="log")
    log_df = None
    try:
        if log_file is not None:
            log_df = pd.read_csv(log_file)
        elif log_url:
            log_df = pd.read_csv(log_url)
    except Exception as e:
        st.warning(f"Could not read the log: {e}")
    if log_df is not None and len(log_df):
        flag_col = next((c for c in log_df.columns if "flag" in c.lower() or "trigger" in c.lower()), None)
        if flag_col:
            pick = st.multiselect("Filter by flag", sorted(log_df[flag_col].dropna().unique()))
            if pick:
                log_df = log_df[log_df[flag_col].isin(pick)]
        st.dataframe(log_df, width="stretch", hide_index=True, height=260)
        text_col = next((c for c in log_df.columns if any(w in c.lower() for w in
                                                          ["recommend", "agent", "summary", "output", "message"])), None)
        if text_col:
            st.markdown("**Latest recommendation**")
            st.markdown(f"<div class='note'>{log_df[text_col].dropna().iloc[-1]}</div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("#### Guardrails")
    g1, g2, g3 = st.columns(3)
    g1.markdown("**Numbers come from models.** The agent receives the forecast, interval and metrics in the "
                "payload and is told not to invent figures.")
    g2.markdown("**Rules are objective.** SURGE / DECLINE / NORMAL is decided by the threshold rule before the "
                "agent runs.")
    g3.markdown(f"**Humans decide.** Every recommendation needs approval. Forecast uncertainty is "
                f"±{1.96 * champ_row['RMSE']:.1f} index points (95%).")
