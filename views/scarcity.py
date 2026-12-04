"""Scarcity Intelligence - the research workbench."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analytics as A
import risk_model as R
import ui

DF = ui.load()
thr = ui.threshold()
ss = A.spike_summary(DF, thr)
ev = A.evening_ramp_analysis(DF, thr)

ui.page_header("Research", "Scarcity Intelligence",
               f"When did HB_HOUSTON real-time prices reach ${thr:,.0f}/MWh or more, and which system "
               "conditions were present? Every figure below is a historical frequency or association from "
               "June–August 2025, shown with its sample size where it matters.")

ui.kpis([
    ("Spike hours", f"{ss['spike_hours']}", f"{ui.pct(ss['spike_hour_rate'])} of {ss['hours']:,} hours"),
    ("Spike days", f"{ss['spike_days']}<small>/ {ss['days']}</small>", f"{ui.pct(ss['spike_day_rate'])} of market days"),
    ("Spikes in 17:00–22:59", ui.pct(ev["share_of_spikes_in_evening"], 0) if ss["spike_hours"] else "n/a",
     f"those hours are {ui.pct(ev['evening_share_of_hours'], 0)} of the day"),
    ("Cost in spike hours", ui.pct(ss["cost_share_in_spike_hours"]), "share of flat-load energy cost"),
    ("Price peaks at", f"{ev['price_peak_hour']:02d}:00",
     f"net load {ev['net_load_peak_hour']:02d}:00 · solar {ev['solar_peak_hour']:02d}:00"),
])

tabs = st.tabs(["Timing", "Net load & evening ramp", "Conditional risk", "Temperature", "Negative prices", "Correlations"])

# ---------------------------------------------------------------- timing (dominant heatmap)
with tabs[0]:
    main, side = st.columns([3, 1], gap="large")
    with main:
        hm = A.spike_heatmap(DF, thr)
        zmax = max(thr * 2, 200)
        fig = go.Figure(go.Heatmap(
            z=hm.values, x=list(hm.columns), y=hm.index,
            colorscale=[[0, "#F3F5FA"], [0.12, "#D5DDF5"], [0.3, "#8FA4EA"], [0.55, ui.ACCENT], [1, "#14245F"]],
            zmin=0, zmax=zmax, xgap=1, ygap=1,
            colorbar=dict(title=dict(text="$/MWh", font=dict(size=11)), tickformat="$,.0f", thickness=10,
                          outlinewidth=0, len=0.6, y=0.5),
            hovertemplate="%{y|%a %b %d}, %{x}:00 CPT<br>RT $%{z:,.2f}/MWh<extra></extra>"))
        spk = DF[A.flag_spikes(DF, thr)]
        fig.add_trace(go.Scatter(x=spk["hour"], y=spk["date"], mode="markers", name=f"≥ ${thr:,.0f}",
                                 marker=dict(symbol="square-open", size=9, color=ui.RED, line=dict(width=1.6)),
                                 hoverinfo="skip"))
        fig.update_yaxes(autorange="reversed", showgrid=False, dtick=7 * 24 * 3600 * 1000, tickformat="%b %d")
        fig.update_xaxes(title="Hour starting (CPT)", dtick=1, showgrid=False)
        ui.chart(ui.style(fig, 640), "Hourly real-time price by market day",
                 f"Colour capped at ${zmax:,.0f}/MWh. Red outlines mark spike hours.")
    with side:
        hf = A.hourly_spike_frequency(DF, thr)
        top = hf["spike_rate"].idxmax() if hf["spikes"].sum() else None
        share = ev["share_of_spikes_in_evening"]
        ui.insight("Finding", "Spikes cluster in the early evening" if share >= 0.5 else
                   "Spikes are not concentrated in the evening at this threshold",
                   (f"<b>{ui.pct(ev['share_of_spikes_in_evening'], 0)}</b> of spike hours start between 17:00 and "
                    f"22:59 CPT, a window covering {ui.pct(ev['evening_share_of_hours'], 0)} of hours. The single most "
                    f"spike-prone hour is <b>{top:02d}:00</b> ({ui.pct(hf.loc[top, 'spike_rate'])} of days)."
                    if top is not None else "No spike hours at this threshold."))
        fig = go.Figure(go.Bar(x=hf["spike_rate"], y=hf.index, orientation="h",
                               marker_color=[ui.RED if v > 0 else "#D6DBE4" for v in hf["spikes"]],
                               customdata=np.c_[hf["spikes"], hf["hours"]],
                               hovertemplate="%{y}:00 · %{x:.1%} (%{customdata[0]} of %{customdata[1]})<extra></extra>"))
        fig.update_yaxes(autorange="reversed", dtick=2, title="Hour (CPT)", showgrid=False)
        fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=ui.GRID)
        ui.chart(ui.style(fig, 430, legend=False), "Spike frequency by hour")
    dd = A.daily_spike_frequency(DF, thr)
    fig = go.Figure(go.Bar(x=dd.index, y=dd["spike_hours"], marker_color=ui.RED,
                           customdata=np.c_[dd["max_price"], dd["max_temp_f"]],
                           hovertemplate="%{x|%a %b %d}: %{y} spike hours · max $%{customdata[0]:,.2f}"
                                         " · %{customdata[1]:.0f} °F<extra></extra>"))
    fig.update_yaxes(title="Spike hours", dtick=2)
    ui.chart(ui.style(fig, 200, legend=False), "Spike hours per market day")

# ---------------------------------------------------------------- net load & ramp
with tabs[1]:
    sens = A.price_sensitivity(DF, "net_load_mw", bins=[15, 25, 35, 45, 50, 55, 60, 65, 70],
                               threshold=thr, scale=1e3, unit="GW")
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        evening = DF["hour"].isin(A.EVENING_HOURS)
        fig = go.Figure()
        for mask, name, color, size in [(~evening, "Other hours", "#C3C9D3", 4), (evening, "17:00–22:59 CPT", ui.ACCENT, 5)]:
            sub = DF[mask]
            fig.add_trace(go.Scattergl(x=sub["net_load_mw"] / 1e3, y=sub["rt_price"], mode="markers", name=name,
                                       marker=dict(color=color, size=size, opacity=0.75),
                                       customdata=sub["hour_ending_cpt"],
                                       hovertemplate="%{customdata}<br>%{x:,.1f} GW · $%{y:,.2f}/MWh<extra></extra>"))
        fig.add_hline(y=thr, line=dict(color=ui.RED, dash="dot", width=1))
        fig.update_yaxes(title="RT price, $/MWh (log scale)", type="log", **ui.LOG_TICKS)
        fig.update_xaxes(title="Net load (GW)")
        ui.chart(ui.style(fig, 420), "Price against net load", "Each point is one hour. The relationship is convex.")
    with side:
        b = sens.binned.reset_index()
        b["bin"] = [f"{iv.left:.0f}–{iv.right:.0f}" for iv in b["net_load_mw"]]
        ui.insight("Finding", "Spike risk is convex in net load",
                   f"Rank correlation with price: <b>{sens.spearman:.2f}</b> (Pearson {sens.pearson:.2f}). "
                   f"The spike rate is {ui.pct(b['spike_rate'].iloc[4])} at {b['bin'].iloc[4]} GW, "
                   f"<b>{ui.pct(b['spike_rate'].iloc[-2])}</b> at {b['bin'].iloc[-2]} GW and "
                   f"<b>{ui.pct(b['spike_rate'].iloc[-1])}</b> at {b['bin'].iloc[-1]} GW "
                   f"(n = {int(b['hours'].iloc[-1])} hours).")
        fig = go.Figure(go.Bar(x=b["bin"], y=b["spike_rate"], marker_color=ui.RED,
                               customdata=np.c_[b["hours"], b["median_price"]],
                               hovertemplate="%{x} GW · %{y:.1%} spiked<br>n=%{customdata[0]} · median "
                                             "$%{customdata[1]:,.2f}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(title="Net load (GW)", tickangle=0, tickfont=dict(size=10))
        ui.chart(ui.style(fig, 250, legend=False), "Spike rate by net-load band")

    ui.section("Solar decline and the evening ramp", "Evening hours = 17:00–22:59 CPT")
    c1, c2, c3 = st.columns([1.3, 1.1, 0.9], gap="large")
    shape = ev["diurnal_shape"]
    with c1:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        cnt = ev["spike_hour_counts"].reindex(range(24), fill_value=0)
        fig.add_trace(go.Bar(x=cnt.index, y=cnt.values, name="Spike hours", marker_color="rgba(200,55,45,0.25)",
                             hovertemplate="%{x}:00 · %{y} spikes<extra></extra>"), secondary_y=True)
        fig.add_trace(go.Scatter(x=shape.index, y=shape["solar_mw"] / 1e3, name="Solar",
                                 line=dict(color=ui.SERIES["solar_mw"], width=2),
                                 hovertemplate="Solar %{y:,.1f} GW<extra></extra>"))
        fig.add_trace(go.Scatter(x=shape.index, y=shape["net_load_mw"] / 1e3, name="Net load",
                                 line=dict(color=ui.SERIES["net_load_mw"], width=2),
                                 hovertemplate="Net load %{y:,.1f} GW<extra></extra>"))
        fig.update_yaxes(title_text="GW (average)", secondary_y=False)
        fig.update_yaxes(title_text="Spike hours", secondary_y=True, showgrid=False, rangemode="tozero")
        fig.update_xaxes(title="Hour starting (CPT)", dtick=3)
        ui.chart(ui.style(fig, 320), "Solar, net load and spike count by hour")
    with c2:
        t = ev["by_ramp_tercile"].reset_index()
        fig = go.Figure(go.Bar(
            x=[f"{r.ramp_tercile.title()}<br><span style='font-size:10px'>{r.ramp_gw_min:+.1f} to {r.ramp_gw_max:+.1f} GW</span>"
               for r in t.itertuples()],
            y=t["spike_rate"], marker_color=["#D6DBE4", "#E5A39E", ui.RED],
            customdata=np.c_[t["spikes"], t["hours"], t["mean_price"]],
            hovertemplate="%{y:.1%} spiked (%{customdata[0]} of %{customdata[1]})"
                          "<br>mean $%{customdata[2]:,.2f}/MWh<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", title="Spike rate")
        fig.update_xaxes(title="Preceding 3-hour net-load ramp (tercile)")
        ui.chart(ui.style(fig, 320, legend=False), "Evening spike rate by ramp size")
    with c3:
        sd = ev["by_solar_drop_tercile"]
        ui.insight("Finding", "Larger evening ramps, more spikes",
                   f"When the 3-hour net-load ramp was in the top third, the evening spike rate was "
                   f"<b>{ui.pct(t['spike_rate'].iloc[-1])}</b>, against <b>{ui.pct(t['spike_rate'].iloc[0])}</b> "
                   f"in the bottom third. For the largest vs smallest 3-hour solar declines: "
                   f"{ui.pct(sd['spike_rate'].iloc[-1])} vs {ui.pct(sd['spike_rate'].iloc[0])}. Day by day, the "
                   f"largest evening ramp and evening maximum price have a rank correlation of only "
                   f"{ev['daily_ramp_price_spearman']:.2f}.")
        ui.note("Ramps coincide with falling solar, high demand and the hours when spikes cluster; this data "
                "cannot separate those effects causally.")

# ---------------------------------------------------------------- conditional risk
with tabs[2]:
    main, side = st.columns([2.2, 1], gap="large")
    cond = A.conditional_spike_frequency(DF, A.standard_conditions(DF), thr).reset_index()
    with main:
        fig = go.Figure(go.Bar(
            y=cond["condition"], x=cond["spike_rate"], orientation="h",
            marker_color=[ui.INK if c == "All hours" else ui.ACCENT for c in cond["condition"]],
            error_x=dict(type="data", symmetric=False, array=cond["ci_high"] - cond["spike_rate"],
                         arrayminus=cond["spike_rate"] - cond["ci_low"], color=ui.MUTED, thickness=1, width=3),
            customdata=np.c_[cond["spike_hours"], cond["hours"], cond["lift_vs_base"]],
            hovertemplate="%{y}<br>%{x:.1%} spiked (%{customdata[0]} of %{customdata[1]} hours)"
                          "<br>%{customdata[2]:.1f}× the all-hours rate<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=ui.GRID, title="P(spike | condition), 95% Wilson interval")
        ui.chart(ui.style(fig, 440, legend=False), "Spike frequency under different market conditions")
    with side:
        best = cond.iloc[-1]
        ui.insight("Finding", "Conditions compound",
                   f"Across all hours, {ui.pct(cond['spike_rate'].iloc[0])} spiked. With evening hours, net load "
                   f"in the top decile and wind in the bottom quartile together, the rate was "
                   f"<b>{ui.pct(best['spike_rate'])}</b> ({int(best['spike_hours'])} of {int(best['hours'])} hours; "
                   f"95% CI {ui.pct(best['ci_low'], 0)}–{ui.pct(best['ci_high'], 0)}).")
        ui.note("Quantile cut-offs come from this sample. Conditions overlap and are not independent; cells "
                "with fewer than ~60 hours are indicative only.")
    st.dataframe(cond, hide_index=True, width="stretch", column_config={
        "condition": "Condition", "hours": "Hours", "spike_hours": "Spike hours",
        "spike_rate": st.column_config.NumberColumn("Spike rate", format="percent"),
        "ci_low": st.column_config.NumberColumn("95% CI low", format="percent"),
        "ci_high": st.column_config.NumberColumn("95% CI high", format="percent"),
        "lift_vs_base": st.column_config.NumberColumn("vs all hours", format="%.1f×")})
    ui.section("Empirical spike risk by net load and time of day", "Used by the Risk Simulator as a transparent fallback")
    emp = R.empirical_conditional_risk(DF, thr).reset_index()
    st.dataframe(emp, hide_index=True, width="stretch", column_config={
        "period": "Hours", "net_load_gw": "Net load (GW)", "hours": "Hours observed", "spikes": "Spike hours",
        "spike_rate": st.column_config.NumberColumn("Spike rate", format="percent"),
        "ci_low": st.column_config.NumberColumn("95% CI low", format="percent"),
        "ci_high": st.column_config.NumberColumn("95% CI high", format="percent")})

# ---------------------------------------------------------------- temperature
with tabs[3]:
    sens_t = A.price_sensitivity(DF, "temp_f", bins=[70, 75, 80, 85, 90, 95, 100], threshold=thr, unit="°F")
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        fig = go.Figure(go.Scattergl(
            x=DF["temp_f"], y=DF["rt_price"], mode="markers",
            marker=dict(color=DF["hour"], colorscale=[[0, "#D6DBE4"], [0.7, "#8FA4EA"], [1, ui.ACCENT]], size=4.5,
                        opacity=0.8, colorbar=dict(title=dict(text="Hour", font=dict(size=11)), thickness=10,
                                                   outlinewidth=0, len=0.6)),
            customdata=DF["hour_ending_cpt"],
            hovertemplate="%{customdata}<br>%{x:.1f} °F · $%{y:,.2f}/MWh<extra></extra>"))
        fig.update_yaxes(title="RT price, $/MWh (log scale)", type="log", **ui.LOG_TICKS)
        fig.update_xaxes(title="Houston temperature (°F)")
        ui.chart(ui.style(fig, 400, legend=False), "Price against Houston temperature", "Colour = hour of day")
    with side:
        ui.insight("Finding", "Heat matters less than net load",
                   f"Temperature's rank correlation with price is <b>{sens_t.spearman:.2f}</b>, against "
                   f"{sens.spearman:.2f} for net load. The hottest hours fall in mid-afternoon, while solar output "
                   "is high, so they are not the scarcest. Temperature acts mainly through demand.")
        b = sens_t.binned.reset_index()
        b["bin"] = [f"{iv.left:.0f}–{iv.right:.0f}" for iv in b["temp_f"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=b["bin"], y=b["median_price"], name="Median", marker_color=ui.ACCENT,
                             customdata=b["hours"], hovertemplate="%{x} °F · median $%{y:,.2f} · n=%{customdata}<extra></extra>"))
        fig.add_trace(go.Bar(x=b["bin"], y=b["mean_price"], name="Mean", marker_color="#C3C9D3",
                             hovertemplate="%{x} °F · mean $%{y:,.2f}<extra></extra>"))
        fig.update_yaxes(**ui.MONEY)
        fig.update_xaxes(title="°F")
        ui.chart(ui.style(fig, 260), "Price by temperature band")

# ---------------------------------------------------------------- negative prices
with tabs[4]:
    neg = A.negative_price_analysis(DF)
    ui.kpis([
        ("Negative hourly prices", f"{neg['negative_hours']}", f"{ui.pct(neg['negative_hour_rate'], 2)} of hours"),
        ("Hours with a negative 15-min price", f"{neg['hours_with_negative_15min']}", f"low {ui.usd(neg['min_15min_price'])}/MWh"),
        ("Hours below $10", f"{neg['hours_below_10']}", "hourly RT"),
        ("Wind + solar / demand", ui.pct(neg.get("renewable_share_when_below_10", np.nan)),
         f"when < $10, vs {ui.pct(neg.get('renewable_share_otherwise', np.nan))} otherwise"),
    ])
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        fig = go.Figure(go.Histogram(x=DF["rt_price"].clip(upper=150), xbins=dict(start=-5, end=155, size=2.5),
                                     marker_color=ui.ACCENT, hovertemplate="$%{x}/MWh · %{y} hours<extra></extra>"))
        fig.update_xaxes(title="Hourly RT price, $/MWh (values above $150 shown at $150)", **ui.MONEY)
        fig.update_yaxes(title="Hours")
        ui.chart(ui.style(fig, 320, legend=False), "Distribution of hourly real-time prices")
    with side:
        days = sorted({str(x)[:10] for x in neg["events"]["hour_ending_cpt"]})
        ui.insight("Finding", "Negative prices were rare at the hub this summer",
                   f"{neg['negative_hours']} negative hourly price and {neg['hours_with_negative_15min']} hours with a "
                   f"negative 15-minute interval ({', '.join(days) if days else 'none'}), during high mid-morning "
                   "wind and solar output. One summer at one hub is too small a sample to characterise negative pricing.")
    st.dataframe(neg["events"].reset_index(drop=True), hide_index=True, width="stretch", column_config={
        "hour_ending_cpt": "Hour ending (CPT)",
        "rt_price": st.column_config.NumberColumn("Hourly RT $/MWh", format="$%.2f"),
        "rt_price_min_15min": st.column_config.NumberColumn("Lowest 15-min $/MWh", format="$%.2f"),
        "net_load_mw": st.column_config.NumberColumn("Net load MW", format="%,.0f"),
        "wind_mw": st.column_config.NumberColumn("Wind MW", format="%,.0f"),
        "solar_mw": st.column_config.NumberColumn("Solar MW", format="%,.0f")})

# ---------------------------------------------------------------- correlations
with tabs[5]:
    main, side = st.columns([2.2, 1], gap="large")
    with side:
        method = st.segmented_control("Method", ["spearman", "pearson"], default="spearman", required=True,
                                      key="corr_method", format_func=str.title) or "spearman"
        ui.insight("Method", "Rank correlation by default",
                   "Spearman correlation is robust to the heavy right tail of prices. Pearson is shown for "
                   "comparison; the gap between them for price shows how much a few extreme hours drive linear "
                   "measures. Correlation measures co-movement in this sample only and does not imply causation.")
    with main:
        cm = A.correlation_matrix(DF, method)
        labels = ["RT price", "DA price", "Demand", "Wind", "Solar", "Net load", "Temp", "Humidity", "Wind speed"]
        fig = go.Figure(go.Heatmap(z=cm.values, x=labels, y=labels, zmin=-1, zmax=1, xgap=2, ygap=2,
                                   colorscale=[[0, "#B7791F"], [0.5, "#F6F7F9"], [1, ui.ACCENT]],
                                   text=np.round(cm.values, 2), texttemplate="%{text:.2f}",
                                   textfont=dict(size=11),
                                   colorbar=dict(thickness=10, outlinewidth=0, len=0.6),
                                   hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False, ticks="")
        ui.chart(ui.style(fig, 500, legend=False), f"{method.title()} correlation matrix", "Hourly, June–August 2025")

ui.methodology()
