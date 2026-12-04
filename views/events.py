"""Event Explorer - the scarcity event tape."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analytics as A
import ui

DF = ui.load()
thr = ui.threshold()

ui.page_header("Event tape", "Event Explorer",
               f"Every episode of consecutive hours at or above ${thr:,.0f}/MWh, ranked by peak hourly price. "
               "Select an episode to see prices, system conditions and weather around it.")

eps = A.spike_episodes(DF, thr)
if eps.empty:
    st.info(f"No hours at or above ${thr:,.0f}/MWh. Choose a lower spike threshold in the top bar.")
    st.stop()

kpi_slot = st.container()
left, right = st.columns([1.25, 2.5], gap="large")
with left:
    st.html(f'<div class="gs-chart-title">{len(eps)} episodes</div>'
            '<div class="gs-chart-sub">Click a row to inspect it</div>')
    table = eps[["start_he_cpt", "hours", "peak_price", "avg_net_load_mw"]].copy()
    table["avg_net_load_mw"] = table["avg_net_load_mw"] / 1e3
    sel = st.dataframe(table, hide_index=True, width="stretch", height=560, on_select="rerun",
                       selection_mode="single-row", key="episode_table", column_config={
                           "start_he_cpt": st.column_config.TextColumn("Start (HE, CPT)"),
                           "hours": st.column_config.NumberColumn("Hrs", width=40),
                           "peak_price": st.column_config.NumberColumn("Peak $/MWh", format="$%.2f", width=90),
                           "avg_net_load_mw": st.column_config.NumberColumn("NL GW", format="%.1f", width=60)})
rows = sel.selection.rows if sel is not None and hasattr(sel, "selection") else []
ep = eps.iloc[rows[0] if rows else 0]

start_idx = DF.index[DF["hour_ending_cpt"] == ep["start_he_cpt"]][0]
span = DF.loc[start_idx:start_idx + pd.Timedelta(hours=int(ep["hours"]) - 1)]
peak_idx = span["rt_price"].idxmax()
p = DF.loc[peak_idx]
w = DF.loc[peak_idx - pd.Timedelta(hours=24):peak_idx + pd.Timedelta(hours=12)]


def pctile(col: str) -> float:
    return float((DF[col] <= p[col]).mean())


with kpi_slot:
    ui.kpis([
        ("Peak hour", p["hour_ending_cpt"].split(" ")[1], p["hour_ending_cpt"].split(" ")[0]),
        ("Hourly RT", ui.usd(p["rt_price"]), f"15-min high {ui.usd(p['rt_price_max_15min'])}"),
        ("Day-ahead", ui.usd(p["da_price"]), f"DA − RT {ui.usd(p['da_price'] - p['rt_price'])}"),
        ("Net load", ui.gw(p["net_load_mw"]), f"{pctile('net_load_mw') * 100:.0f}th percentile"),
        ("Demand", ui.gw(p["demand_mw"]), f"{pctile('demand_mw') * 100:.0f}th percentile"),
        ("Wind / Solar", f"{p['wind_mw'] / 1e3:.1f}<small> / </small>{p['solar_mw'] / 1e3:.1f}<small>GW</small>",
         f"wind {pctile('wind_mw') * 100:.0f}th percentile"),
        ("Houston", f"{p['temp_f']:.0f}<small>°F</small>", f"RH {p['rel_humidity_pct']:.0f}% · "
                                                           f"3h ramp {p['net_load_ramp_3h'] / 1e3:+.1f} GW"),
    ])

with right:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.46, 0.34, 0.2])
    fig.add_trace(go.Scatter(x=w["local_time"], y=w["rt_price_max_15min"], name="15-min high",
                             line=dict(color=ui.RED, width=1, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=w["local_time"], y=w["rt_price"], name="Real-time",
                             line=dict(color=ui.SERIES["rt_price"], width=2.2)), 1, 1)
    fig.add_trace(go.Scatter(x=w["local_time"], y=w["da_price"], name="Day-ahead",
                             line=dict(color=ui.SERIES["da_price"], width=1.4)), 1, 1)
    for col, name in [("demand_mw", "Demand"), ("net_load_mw", "Net load"), ("wind_mw", "Wind"), ("solar_mw", "Solar")]:
        fig.add_trace(go.Scatter(x=w["local_time"], y=w[col] / 1e3, name=name,
                                 line=dict(color=ui.SERIES[col], width=1.8 if col == "net_load_mw" else 1.3,
                                           dash="dash" if col == "demand_mw" else "solid")), 2, 1)
    fig.add_trace(go.Scatter(x=w["local_time"], y=w["temp_f"], name="Temperature",
                             line=dict(color=ui.SERIES["temp_f"], width=1.4)), 3, 1)
    fig.add_vrect(x0=span["local_time"].iloc[0], x1=span["local_time"].iloc[-1] + pd.Timedelta(minutes=59),
                  fillcolor="rgba(200,55,45,0.07)", line_width=0)
    fig.add_hline(y=thr, line=dict(color=ui.RED, width=1, dash="dot"), row=1, col=1)
    fig.update_traces(hovertemplate="%{y:,.1f}")
    fig.update_yaxes(title_text="$/MWh", row=1, col=1, **ui.MONEY)
    fig.update_yaxes(title_text="GW", row=2, col=1)
    fig.update_yaxes(title_text="°F", row=3, col=1)
    ui.style(fig, 600)
    ui.timeseries(fig)
    ui.chart(fig, f"Episode starting {ep['start_he_cpt']}",
             "24 hours before to 12 hours after the peak hour (CPT). Shaded band = spike episode.")

# ---------------------------------------------------------------- context
c1, c2 = st.columns([1, 1], gap="large")
with c1:
    anticipated = p["da_price"] >= thr
    typical = pctile("net_load_mw") >= 0.9
    ui.insight("Context",
               "Consistent with tight net load" if typical else "Not explained by net load alone",
               f"Net load at the peak hour was {ui.gw(p['net_load_mw'])}, the "
               f"<b>{pctile('net_load_mw') * 100:.0f}th percentile</b> of the summer. The day-ahead price for the "
               f"same hour was {ui.usd(p['da_price'])}, so the day-ahead market "
               f"<b>{'did' if anticipated else 'did not'}</b> price it at spike levels."
               + ("" if typical else " Drivers absent from this dataset, such as generator outages, transmission "
                  "constraints or reserve shortfalls, are plausible explanations, but this data cannot confirm them."))
with c2:
    st.html('<div class="gs-chart-title">Episode summary</div><dl class="gs-dl">'
            f'<dt>Duration</dt><dd>{int(ep["hours"])} h</dd>'
            f'<dt>Average price over episode</dt><dd>{ui.usd(ep["avg_price"])}/MWh</dd>'
            f'<dt>Highest 15-min price</dt><dd>{ui.usd(ep["peak_15min"])}/MWh</dd>'
            f'<dt>Average net load</dt><dd>{ui.gw(ep["avg_net_load_mw"])}</dd>'
            f'<dt>Average temperature</dt><dd>{ep["avg_temp_f"]:.1f} °F</dd>'
            '</dl>')

ui.methodology()
