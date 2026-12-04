"""Market Overview - the market monitor."""

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analytics as A
import ui

DF = ui.load()
thr = ui.threshold()

ui.page_header("Market monitor", "Market Overview",
               "Houston Hub real-time prices against ERCOT system fundamentals. Net load (demand minus "
               "wind and solar) is the load left for dispatchable generation, and it is the quantity that "
               "tracks price most closely.")

c_period, _ = st.columns([1, 3])
with c_period:
    d = ui.date_range("ov_period", DF)
if d.empty:
    st.warning("No data in the selected period.")
    st.stop()

s = A.flag_spikes(d, thr)
m = A.market_statistics(d)
ui.kpis([
    ("Average RT price", f"{ui.usd(m['mean_rt'])}<small>/MWh</small>", f"median {ui.usd(m['median_rt'])}"),
    ("Highest hourly RT", ui.usd(m["max_rt"]), f"15-min high {ui.usd(d['rt_price_max_15min'].max())}"),
    ("Spike hours", f"{int(s.sum())}", f"{ui.pct(s.mean())} of {len(d):,} hours ≥ ${thr:,.0f}"),
    ("Day-ahead premium", f"{ui.usd(m['mean_da_rt_spread'])}<small>/MWh</small>", "mean DA − RT"),
    ("Average demand", ui.gw(d["demand_mw"].mean()), f"peak {ui.gw(d['demand_mw'].max())}"),
    ("Peak net load", ui.gw(d["net_load_mw"].max()), f"average {ui.gw(d['net_load_mw'].mean())}"),
    ("Wind + solar share", ui.pct(m["wind_share"] + m["solar_share"]),
     f"wind {ui.pct(m['wind_share'])} · solar {ui.pct(m['solar_share'])}"),
])

# ---------------------------------------------------------------- dominant chart
fig = go.Figure()
fig.add_trace(go.Scatter(x=d["local_time"], y=d["da_price"], name="Day-ahead", mode="lines",
                         line=dict(color=ui.SERIES["da_price"], width=1),
                         hovertemplate="DA $%{y:,.2f}<extra></extra>"))
fig.add_trace(go.Scatter(x=d["local_time"], y=d["rt_price"], name="Real-time", mode="lines",
                         line=dict(color=ui.SERIES["rt_price"], width=1.4),
                         hovertemplate="RT $%{y:,.2f}<extra></extra>"))
sp = d[s]
fig.add_trace(go.Scatter(x=sp["local_time"], y=sp["rt_price"], name=f"Spike ≥ ${thr:,.0f}", mode="markers",
                         marker=dict(color=ui.RED, size=5), hoverinfo="skip"))
fig.add_hline(y=thr, line=dict(color=ui.RED, width=1, dash="dot"))
fig.update_yaxes(title="$/MWh", **ui.MONEY)
fig.update_xaxes(rangeselector=dict(
    buttons=[dict(count=7, label="1W", step="day", stepmode="backward"),
             dict(count=14, label="2W", step="day", stepmode="backward"),
             dict(count=1, label="1M", step="month", stepmode="backward"),
             dict(step="all", label="All")],
    x=1, xanchor="right", y=1.02, yanchor="bottom", bgcolor=ui.SURFACE, activecolor=ui.ACCENT_SOFT,
    bordercolor=ui.BORDER, borderwidth=1, font=dict(size=11, color=ui.TEXT2)))
ui.chart(ui.timeseries(ui.style(fig, 430)), "HB_HOUSTON settlement point price",
         "Hourly, Central Prevailing Time. Red markers are hours at or above the spike threshold.")

# ---------------------------------------------------------------- fundamentals + insight
ui.section("System fundamentals", "ERCOT-wide, hourly averages in GW")
left, right = st.columns([2.6, 1], gap="large")
with left:
    fig = go.Figure()
    for col, name in [("demand_mw", "Demand"), ("net_load_mw", "Net load"), ("wind_mw", "Wind"), ("solar_mw", "Solar")]:
        fig.add_trace(go.Scatter(x=d["local_time"], y=d[col] / 1e3, name=name, mode="lines",
                                 line=dict(color=ui.SERIES[col], width=1.6 if col == "net_load_mw" else 1.1),
                                 hovertemplate=name + " %{y:,.1f} GW<extra></extra>"))
    fig.update_yaxes(title="GW")
    ui.chart(ui.timeseries(ui.style(fig, 340)))
with right:
    shape = d.groupby("hour")[["rt_price", "net_load_mw", "solar_mw", "demand_mw"]].mean()
    ui.insight("Finding", f"Price peaks with net load at {int(shape['rt_price'].idxmax()):02d}:00, not with demand",
               f"Average demand peaks at <b>{int(shape['demand_mw'].idxmax()):02d}:00</b>, but net load and price "
               f"peak at <b>{int(shape['net_load_mw'].idxmax()):02d}:00</b> and "
               f"<b>{int(shape['rt_price'].idxmax()):02d}:00</b> CPT, after solar output (peak "
               f"{int(shape['solar_mw'].idxmax()):02d}:00) falls away. Across all hours, net load has a rank "
               f"correlation of <b>{d['net_load_mw'].corr(d['rt_price'], method='spearman'):.2f}</b> with price; "
               f"demand alone has <b>{d['demand_mw'].corr(d['rt_price'], method='spearman'):.2f}</b>.")
    ui.note("Correlations describe co-movement in this sample, not causation.")

# ---------------------------------------------------------------- secondary grid
ui.section("Price structure")
g1, g2, g3 = st.columns([1.15, 1.15, 1], gap="large")
with g1:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for col, name in [("net_load_mw", "Net load"), ("solar_mw", "Solar"), ("wind_mw", "Wind")]:
        fig.add_trace(go.Scatter(x=shape.index, y=d.groupby("hour")[col].mean() / 1e3, name=name,
                                 line=dict(color=ui.SERIES[col], width=1.4),
                                 hovertemplate=name + " %{y:,.1f} GW<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=shape.index, y=shape["rt_price"], name="RT price",
                             line=dict(color=ui.ACCENT, width=2.2),
                             hovertemplate="$%{y:,.2f}/MWh<extra></extra>"), secondary_y=True)
    fig.update_yaxes(title_text="GW", secondary_y=False)
    fig.update_yaxes(title_text="$/MWh", secondary_y=True, showgrid=False, **ui.MONEY)
    fig.update_xaxes(title="Hour starting (CPT)", dtick=3)
    ui.chart(ui.timeseries(ui.style(fig, 300)), "Average daily profile")
with g2:
    daily = d.groupby("date").agg(mean=("rt_price", "mean"), max=("rt_price", "max"))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=daily.index, y=daily["max"], name="Daily max", marker_color="#D6DBE4",
                         hovertemplate="max $%{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=daily.index, y=daily["mean"], name="Daily average", mode="lines",
                             line=dict(color=ui.ACCENT, width=1.8), hovertemplate="avg $%{y:,.2f}<extra></extra>"))
    fig.update_yaxes(title="$/MWh (log scale)", type="log", **ui.LOG_TICKS)
    ui.chart(ui.timeseries(ui.style(fig, 300)), "Daily average vs daily maximum")
with g3:
    st.html('<div class="gs-chart-title">Distribution</div>'
            '<dl class="gs-dl">'
            f'<dt>Mean RT</dt><dd>{ui.usd(m["mean_rt"])}</dd>'
            f'<dt>Median RT</dt><dd>{ui.usd(m["median_rt"])}</dd>'
            f'<dt>95th percentile</dt><dd>{ui.usd(m["p95_rt"])}</dd>'
            f'<dt>99th percentile</dt><dd>{ui.usd(m["p99_rt"])}</dd>'
            f'<dt>Mean DA</dt><dd>{ui.usd(m["mean_da"])}</dd>'
            f'<dt>Std of hourly change</dt><dd>{ui.usd(m["std_hourly_change"])}</dd>'
            f'<dt>Mean |hourly change|</dt><dd>{ui.usd(m["mean_abs_hourly_change"])}</dd>'
            f'<dt>Peak demand</dt><dd>{ui.gw(m["peak_demand_gw"] * 1e3)}</dd>'
            '</dl>')
    ui.note("All prices in $/MWh. Mean above median reflects a right-skewed distribution: a few scarcity "
            "hours carry a disproportionate share of cost. A positive DA − RT spread means day-ahead "
            "purchases cost more on average in this period.")

ui.methodology()
