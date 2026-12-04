"""Hedging Desk - procurement cost and risk scenario for a Texas data center."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import hedging as H
import ui

DF = ui.load()

ui.page_header("Procurement desk", "Hedging Desk",
               "You manage electricity procurement for a hypothetical Texas data center that buys at the "
               "HB_HOUSTON real-time price. Fix the price on part of the volume and compare the historical "
               "cost and cost risk of each strategy.")

controls, main = st.columns([1, 3], gap="large")
with controls:
    with st.container(key="gs_panel"):
        st.html('<div class="gs-panel-title">Position</div>')
        load_mw = st.number_input("Data center load (MW, constant)", min_value=1.0, max_value=2000.0,
                                  value=100.0, step=5.0)
        ratio = st.slider("Hedge ratio", 0, 100, 60, 5, format="%d%%") / 100
        price = st.number_input("Fixed hedge price ($/MWh)", min_value=0.0, max_value=500.0, value=40.0, step=0.5)
        d = ui.date_range("hd_period", DF, "Historical period")
    ui.note("<b>Assumptions:</b> constant consumption; hedge settles at the same HB_HOUSTON RT price (no basis "
            "risk); no transaction costs, credit, collateral or margin. The hedge price is your input, not a "
            "quoted forward. Historical scenario analysis, not a recommendation.")

if d.empty:
    st.warning("No data in the selected period.")
    st.stop()

comp = H.compare_strategies(d, load_mw, ratio, price)
be = H.breakeven_hedge_price(d)
un, pa, fu = (comp.iloc[i] for i in range(3))
multi_day = d["date"].nunique() > 1
sv = float(pa["savings_vs_unhedged"])

with main:
    ui.kpis([
        ("Unhedged cost", ui.usd_compact(un["total_cost"]), f"{ui.usd(un['effective_price'])}/MWh effective"),
        (f"{ratio:.0%} hedged cost", ui.usd_compact(pa["total_cost"]), f"{ui.usd(pa['effective_price'])}/MWh effective"),
        ("Hedge result", ("+" if sv > 0 else "") + ui.usd_compact(sv),
         "saved" if sv > 0 else "added cost" if sv < 0 else "cost-neutral",
         "pos" if sv > 0 else "neg" if sv < 0 else ""),
        ("Daily cost std", ui.usd_compact(pa["daily_cost_std"]),
         f"−{ui.pct(pa['vol_reduction'], 0)} vs {ui.usd_compact(un['daily_cost_std'])}" if multi_day else "needs ≥ 2 days"),
        ("95% daily CaR", ui.usd_compact(pa["car_95"]), f"unhedged {ui.usd_compact(un['car_95'])}"),
        ("Break-even price", f"{ui.usd(be)}<small>/MWh</small>", "mean RT in period"),
    ])
    fig = go.Figure()
    for r_, name, color, width in [(0.0, "Unhedged", "#9AA3B2", 1.6), (ratio, f"{ratio:.0%} hedged", ui.ACCENT, 2.4),
                                   (1.0, "Fully hedged", ui.INK, 1.4)]:
        cum = H.hourly_costs(d, load_mw, r_, price).cumsum()
        fig.add_trace(go.Scatter(x=d["local_time"], y=cum / 1e6, name=name, mode="lines",
                                 line=dict(color=color, width=width, dash="dot" if r_ == 1.0 else "solid"),
                                 hovertemplate=name + " $%{y:,.3f}M<extra></extra>"))
    fig.update_yaxes(title="Cumulative cost ($M)", tickformat="$,.1f", ticksuffix="M")
    ui.chart(ui.timeseries(ui.style(fig, 400)), "Cumulative procurement cost",
             "Steps in the unhedged line are scarcity hours; the fully hedged line is a straight line at the fixed price.")

# ---------------------------------------------------------------- strategy comparison
ui.section("Strategy comparison", f"{load_mw:,.0f} MW · {d['date'].nunique()} days · hedge at {ui.usd(price)}/MWh")
table = pd.DataFrame({
    "Strategy": list(comp.index),
    "Total cost": comp["total_cost"].astype(float),
    "Effective $/MWh": comp["effective_price"].astype(float),
    "Daily cost std": comp["daily_cost_std"].astype(float),
    "Worst day": comp["worst_daily_cost"].astype(float),
    "Worst day date": ["all days equal" if s_ == 0 and multi_day else pd.Timestamp(x).strftime("%b %d")
                       for x, s_ in zip(comp["worst_day"], comp["daily_cost_std"])],
    "95% daily CaR": comp["car_95"].astype(float),
    "Savings vs unhedged": comp["savings_vs_unhedged"].astype(float),
    "Volatility reduction": comp["vol_reduction"].astype(float),
})
money = {k: st.column_config.NumberColumn(k, format="dollar") for k in
         ["Total cost", "Daily cost std", "Worst day", "95% daily CaR", "Savings vs unhedged"]}
st.dataframe(table, hide_index=True, width="stretch", column_config={
    **money, "Effective $/MWh": st.column_config.NumberColumn(format="$%.2f"),
    "Volatility reduction": st.column_config.NumberColumn(format="percent")})

c1, c2 = st.columns([1.6, 1], gap="large")
with c1:
    fig = go.Figure()
    for r_, name, color in [(0.0, "Unhedged", "#9AA3B2"), (ratio, f"{ratio:.0%} hedged", ui.ACCENT)]:
        dc = H.daily_costs(d, load_mw, r_, price)
        fig.add_trace(go.Bar(x=dc.index, y=dc / 1e3, name=name, marker_color=color,
                             hovertemplate=name + " $%{y:,.1f}k<extra></extra>"))
    fig.add_hline(y=un["car_95"] / 1e3, line=dict(color=ui.RED, dash="dot", width=1),
                  annotation_text="Unhedged 95% CaR", annotation_position="top left",
                  annotation_font=dict(size=11, color=ui.RED))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0)
    fig.update_yaxes(title="Daily cost ($k)", tickformat="$,.0f", ticksuffix="k")
    ui.chart(ui.timeseries(ui.style(fig, 300)), "Daily procurement cost")
with c2:
    dcu = H.daily_costs(d, load_mw, 0.0, price)
    top5 = dcu.nlargest(min(5, len(dcu))).sum() / dcu.sum() if dcu.sum() else np.nan
    ui.insight("Finding", "A few days drive unhedged cost risk",
               f"The five most expensive days were <b>{ui.pct(top5)}</b> of unhedged spend over "
               f"{len(dcu)} days. The worst day ({pd.Timestamp(un['worst_day']):%b %d}) cost "
               f"<b>{ui.usd_compact(un['worst_daily_cost'])}</b>, {un['worst_daily_cost'] / un['mean_daily_cost']:.1f}× "
               "an average day. A hedge removes that tail on the hedged share, at a fixed price that may be above "
               "or below what the market later realizes.")

# ---------------------------------------------------------------- sensitivity
ui.section("Hedge ratio sensitivity", "0% to 100% in 5-point steps, at the selected hedge price")
sens = H.hedge_ratio_sensitivity(d, load_mw, price)
per = H.cost_per_unit_risk_reduction(d, load_mw, price)
c1, c2, c3 = st.columns([1.2, 1.2, 1], gap="large")
with c1:
    fig = go.Figure(go.Scatter(x=sens["daily_cost_std"] / 1e3, y=sens["total_cost"] / 1e6, mode="lines+markers",
                               line=dict(color=ui.INK, width=1.4), marker=dict(size=6, color=ui.INK),
                               customdata=np.c_[sens["hedge_ratio"], sens["car_95"] / 1e3],
                               hovertemplate="hedge %{customdata[0]:.0%}<br>daily std $%{x:,.1f}k"
                                             "<br>total $%{y:,.3f}M<br>95% CaR $%{customdata[1]:,.1f}k<extra></extra>"))
    sel = sens.iloc[(sens["hedge_ratio"] - ratio).abs().argmin()]
    fig.add_trace(go.Scatter(x=[sel["daily_cost_std"] / 1e3], y=[sel["total_cost"] / 1e6], mode="markers",
                             marker=dict(size=13, color=ui.ACCENT, line=dict(color=ui.SURFACE, width=2)),
                             hoverinfo="skip", name="Selected"))
    fig.update_xaxes(title="Daily cost volatility ($k, std dev)", tickformat="$,.0f", ticksuffix="k")
    fig.update_yaxes(title="Total cost ($M)", tickformat="$,.2f", ticksuffix="M")
    ui.chart(ui.style(fig, 320, legend=False), "Cost against risk across hedge ratios")
with c2:
    fig = go.Figure(go.Bar(x=sens["hedge_ratio"], y=sens["savings_vs_unhedged"] / 1e3,
                           marker_color=[ui.GREEN if v > 0 else ui.RED if v < 0 else "#B5BCC8"
                                         for v in sens["savings_vs_unhedged"]],
                           hovertemplate="hedge %{x:.0%}: $%{y:,.1f}k<extra></extra>"))
    fig.update_xaxes(title="Hedge ratio", tickformat=".0%")
    fig.update_yaxes(title="Savings vs unhedged ($k)", tickformat="$,.0f", ticksuffix="k")
    ui.chart(ui.style(fig, 320, legend=False), "Savings (green) or added cost (red)")
with c3:
    step = sens["savings_vs_unhedged"].iloc[2]
    if abs(price - be) < 0.005:
        cost_text = "was approximately cost-neutral"
    else:
        cost_text = f"{'added' if step < 0 else 'saved'} <b>{ui.usd_compact(abs(step))}</b>"
    risk_text = (f"and cut daily cost volatility by 10%. Going from 0% to 100% hedged "
                 f"{'cost' if per > 0 else 'saved'} <b>{ui.usd(abs(per))}</b> per $1 of daily-std reduction."
                 if multi_day and np.isfinite(per) else
                 "(volatility and cost-at-risk need a period of at least two days).")
    ui.insight("Trade-off", f"Hedging at {ui.usd(price)} vs a realized {ui.usd(be)} average",
               f"Each 10 points of hedge {cost_text} over the period {risk_text}")
    ui.note("Under these assumptions cost and risk move exactly linearly with the hedge ratio because the hedged "
            "leg has a fixed cost. Load shape, basis risk and collateral would make the trade-off non-linear.")

with st.expander("Calculation details"):
    st.markdown("""
- Hourly cost = load × [h × hedge price + (1 − h) × RT price]; equivalent to buying all energy at RT plus a swap paying h × load × (RT − K).
- Effective price = total cost ÷ energy consumed (load × hours).
- Daily cost volatility = standard deviation of daily (CPT market-day) cost across the period.
- Worst daily expenditure = maximum daily cost. 95% daily cost-at-risk = the 95th percentile of historical daily cost (exceeded on 5% of days).
- Hedge savings = unhedged total − hedged total (negative = hedging cost more over this period).
- Volatility reduction = 1 − hedged daily std ÷ unhedged daily std.
- The hourly RT price is the mean of four 15-minute settlement prices; with constant load this equals settling each interval.
""")
ui.methodology()
