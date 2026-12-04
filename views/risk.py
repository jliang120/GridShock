"""Risk Simulator - contemporaneous spike-risk scenario tool."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

import risk_model as R
import ui

DF = ui.load()
thr = ui.threshold()

ui.page_header("Scenario tool", "Risk Simulator",
               "Set the conditions for a single hour and see how often comparable historical hours spiked, "
               "alongside two model estimates and their evaluation.")
ui.banner("<b>Contemporaneous risk estimation, not a price forecast.</b> Inputs are treated as the actual "
          "conditions in the hour being assessed. A forecast would have to use load, weather and renewable "
          "forecasts made in advance, and would be less accurate than the evaluation below suggests.")

rep = ui.model_report(thr)
sm = ui.scenario_model(thr)

controls, results = st.columns([1, 2.6], gap="large")
with controls:
    with st.container(key="gs_panel"):
        st.html('<div class="gs-panel-title">Hour conditions</div>')
        temp = st.slider("Houston temperature (°F)", 65.0, 110.0, 86.0, 0.5, format="%.1f")
        demand = st.slider("ERCOT demand (GW)", 40.0, 95.0, 70.0, 0.5, format="%.1f") * 1e3
        wind = st.slider("Wind generation (GW)", 0.0, 30.0, 8.0, 0.5, format="%.1f") * 1e3
        solar = st.slider("Solar generation (GW)", 0.0, 32.0, 6.0, 0.5, format="%.1f") * 1e3
        hour = st.slider("Hour starting (CPT)", 0, 23, 19, format="%d:00")
r = R.estimate_spike_risk(sm, temp, demand, wind, solar, hour)

with results:
    a, b, c = st.columns([1.25, 1, 1], gap="large")
    with a:
        if r["empirical_n"]:
            lo, hi = r["empirical_ci"]
            st.html(f'<div class="gs-readout"><div class="l">Historical spike frequency in comparable hours</div>'
                    f'<div class="v">{ui.pct(r["empirical_rate"])}</div>'
                    f'<div class="s">{r["empirical_spikes"]} of {r["empirical_n"]} hours · 95% CI '
                    f'{ui.pct(lo, 0)}–{ui.pct(hi, 0)}</div></div>')
        else:
            st.html('<div class="gs-readout"><div class="l">Historical spike frequency in comparable hours</div>'
                    '<div class="v">—</div><div class="s">No comparable historical hours</div></div>')
    with b:
        st.html(f'<div class="gs-readout"><div class="l">Logistic regression</div>'
                f'<div class="v" style="font-size:30px">{ui.pct(r["logistic_prob"])}</div>'
                f'<div class="s">prior-corrected probability</div></div>')
    with c:
        st.html(f'<div class="gs-readout"><div class="l">Random forest score</div>'
                f'<div class="v" style="font-size:30px">'
                f'{"n/a" if np.isnan(r["forest_score"]) else format(r["forest_score"], ".2f")}</div>'
                f'<div class="s">relative ranking, not a probability</div></div>')
    st.html(f'<div class="gs-dl" style="max-width:520px;margin-top:1rem">'
            f'<dt>Implied net load (demand − wind − solar)</dt><dd>{ui.gw(r["net_load_mw"])}</dd>'
            f'<dt>Comparable hours definition</dt><dd>net load ±3 GW · hour ±1 · temp ±4 °F</dd></dl>')
    if r["warnings"]:
        for msg in r["warnings"]:
            st.html(f'<div class="gs-flag">{ui.e(msg)}</div>')
    else:
        st.html('<div class="gs-ok">Inputs are within the range of observed June–August 2025 conditions.</div>')
    ui.note("The empirical frequency is the most transparent estimate. The models smooth across nearby "
            "conditions but are trained on the same ~50 spike hours, and their probabilities are not better "
            "calibrated than a simple hour-of-day baseline (see below).")
    if len(r["comparable"]):
        comp = r["comparable"][["hour_ending_cpt", "rt_price", "temp_f", "demand_mw", "wind_mw",
                                "solar_mw", "net_load_mw", "spike"]].head(200)
        st.dataframe(comp, hide_index=True, width="stretch", height=220, column_config={
            "hour_ending_cpt": "Hour ending (CPT)",
            "rt_price": st.column_config.NumberColumn("RT $/MWh", format="$%.2f"),
            "temp_f": st.column_config.NumberColumn("°F", format="%.1f"),
            "demand_mw": st.column_config.NumberColumn("Demand MW", format="%,.0f"),
            "wind_mw": st.column_config.NumberColumn("Wind MW", format="%,.0f"),
            "solar_mw": st.column_config.NumberColumn("Solar MW", format="%,.0f"),
            "net_load_mw": st.column_config.NumberColumn("Net load MW", format="%,.0f"),
            "spike": st.column_config.CheckboxColumn("Spike")})

# ---------------------------------------------------------------- evaluation
ui.section("Model evaluation", f"Chronological split · train Jun–Jul ({rep.n_train:,} h, {rep.train_positives} spikes)"
                               f" · test Aug ({rep.n_test:,} h, {rep.test_positives} spikes)")
for n_ in rep.notes:
    st.info(n_)
if rep.metrics:
    rows = []
    for name, m in rep.metrics.items():
        bs = rep.bootstrap.get(name, {})
        rows.append({"Model": name, "ROC-AUC": m["roc_auc"],
                     "ROC 95% CI": "{:.2f}–{:.2f}".format(*bs.get("roc_auc_ci", (np.nan, np.nan))),
                     "PR-AUC": m["pr_auc"],
                     "PR 95% CI": "{:.2f}–{:.2f}".format(*bs.get("pr_auc_ci", (np.nan, np.nan))),
                     "Precision@k": m["precision_at_k"], "Precision": m["precision"], "Recall": m["recall"],
                     "F1": m["f1"], "Hours flagged": m["flagged"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        k: st.column_config.NumberColumn(k, format="%.3f")
        for k in ["ROC-AUC", "PR-AUC", "Precision@k", "Precision", "Recall", "F1"]})
    ui.note(f"No-skill PR-AUC = test spike rate ({rep.test_positives / rep.n_test:.3f}). Precision, recall and F1: "
            "models use a 0.5 cut-off on class-balanced scores; the baseline flags hours whose training spike rate "
            "exceeds the overall training rate. Precision@k scores the k highest-ranked hours, k = actual spikes "
            "(ties shared). Intervals: 1,000 day-block bootstrap resamples of the test month.")

    g1, g2, g3 = st.columns([1.2, 0.9, 1], gap="large")
    preds = rep.test_predictions
    colmap = {"Hour-of-day baseline": ("baseline", "#B5BCC8"), "Logistic regression": ("logistic", ui.INK),
              "Random forest": ("forest", ui.ACCENT)}
    with g1:
        fig = go.Figure()
        for name in rep.metrics:
            col, color = colmap[name]
            if preds["y"].sum() and col in preds:
                pr, rc, _ = precision_recall_curve(preds["y"], preds[col])
                fig.add_trace(go.Scatter(x=rc, y=pr, name=f"{name.split(' ')[0]} · AP {rep.metrics[name]['pr_auc']:.2f}",
                                         line=dict(color=color, width=1.8, shape="hv"),
                                         hovertemplate="recall %{x:.2f} · precision %{y:.2f}<extra></extra>"))
        fig.add_hline(y=rep.test_positives / rep.n_test, line=dict(color=ui.MUTED, dash="dot", width=1))
        fig.update_xaxes(title="Recall", range=[0, 1.02])
        fig.update_yaxes(title="Precision", range=[0, 1.02])
        ui.chart(ui.style(fig, 320), "Precision–recall, test month")
    with g2:
        name = st.segmented_control("Confusion matrix", list(rep.metrics), default=list(rep.metrics)[min(1, len(rep.metrics) - 1)],
                                    required=True, key="cm_model", label_visibility="collapsed",
                                    format_func=lambda n: n.split(" ")[0])
        cmx = rep.metrics[name]["confusion"]
        fig = go.Figure(go.Heatmap(z=cmx, x=["Predicted: no", "Predicted: spike"], y=["Actual: no", "Actual: spike"],
                                   colorscale=[[0, "#F3F5FA"], [1, "#8FA4EA"]], showscale=False, xgap=2, ygap=2,
                                   text=cmx, texttemplate="%{text}", textfont=dict(size=17, color=ui.INK),
                                   hovertemplate="%{y} · %{x}: %{z} hours<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False, ticks="")
        ui.chart(ui.style(fig, 270, legend=False), f"Confusion matrix · {name}")
    with g3:
        cal = rep.calibration
        if cal:
            k = rep.test_positives
            rf_m = rep.metrics.get("Random forest")
            best, best_m = ("random forest", rf_m) if rf_m else ("logistic model", rep.metrics["Logistic regression"])
            ui.insight("Assessment", "Good at ranking hours, weak on probability levels",
                       f"The {best}'s {k} highest-scored August hours contained "
                       f"<b>{best_m['precision_at_k'] * k:.0f}</b> actual spikes; the hour-of-day baseline's about "
                       f"{rep.metrics['Hour-of-day baseline']['precision_at_k'] * k:.1f}. But the "
                       f"logistic model's probabilities sum to {cal['expected_spikes_calibrated']:.1f} expected spikes vs "
                       f"{cal['observed_spikes']} observed, and its Brier score ({cal['brier_calibrated']:.4f}) is no "
                       f"better than the baseline's ({cal['brier_baseline']:.4f})." if cal['brier_calibrated'] >= cal['brier_baseline']
                       else f"The {best}'s {k} highest-scored August hours contained "
                       f"<b>{best_m['precision_at_k'] * k:.0f}</b> actual spikes; the baseline's about "
                       f"{rep.metrics['Hour-of-day baseline']['precision_at_k'] * k:.1f}. Logistic probabilities sum to "
                       f"{cal['expected_spikes_calibrated']:.1f} expected vs {cal['observed_spikes']} observed spikes "
                       f"(Brier {cal['brier_calibrated']:.4f} vs baseline {cal['brier_baseline']:.4f}).")
        elif rep.metrics:
            ui.note("Calibration is shown when a model can be fitted at this threshold.")

    c1, c2 = st.columns(2, gap="large")
    if rep.lr_coefficients is not None:
        with c1:
            co = rep.lr_coefficients.iloc[::-1]
            fig = go.Figure(go.Bar(x=co["std_coef"], y=co["feature"], orientation="h",
                                   marker_color=[ui.ACCENT if v > 0 else "#B5BCC8" for v in co["std_coef"]],
                                   customdata=co["odds_ratio_per_1sd"],
                                   hovertemplate="%{y}: %{x:.2f} · odds ×%{customdata:.2f} per 1 SD<extra></extra>"))
            fig.update_xaxes(title="Standardized coefficient (log-odds per 1 SD)", showgrid=True, gridcolor=ui.GRID)
            fig.update_yaxes(showgrid=False)
            ui.chart(ui.style(fig, 280, legend=False), "Logistic regression coefficients",
                     "Correlated features: read jointly. Solar's large negative weight largely encodes time of day.")
    if rep.rf_importance is not None:
        with c2:
            im = rep.rf_importance.iloc[::-1]
            fig = go.Figure(go.Bar(x=im["pr_auc_drop_mean"], y=im["feature"], orientation="h", marker_color=ui.ACCENT,
                                   error_x=dict(type="data", array=im["pr_auc_drop_std"], color=ui.MUTED, thickness=1, width=3),
                                   hovertemplate="%{y}: PR-AUC drop %{x:.3f}<extra></extra>"))
            fig.update_xaxes(title="Drop in test PR-AUC when the feature is shuffled", showgrid=True, gridcolor=ui.GRID)
            fig.update_yaxes(showgrid=False)
            ui.chart(ui.style(fig, 280, legend=False), "Random forest permutation importance")

with st.expander("Model methodology and limitations"):
    st.markdown(f"""
- **Label**: hourly HB_HOUSTON RT price ≥ ${thr:,.0f}/MWh.
- **Features**: temperature, demand, wind, solar, net load and hour of day. Logistic regression omits demand because demand = net load + wind + solar exactly, and encodes hour as sine/cosine. No price-derived features.
- **Leakage controls**: chronological split, no shuffling; scaler and models fitted on June–July only; the baseline's hour-of-day rates come from training data only; hyper-parameters fixed in advance, not tuned on August.
- **Imbalance**: class-balanced weights; logistic probabilities are prior-corrected to undo the weighting. Random-forest outputs remain relative scores.
- **Scenario estimates** use models refitted on all three months after evaluation.
- **Limitations**: about {rep.train_positives + rep.test_positives} spike hours on roughly 20 days, so metrics have wide intervals; one summer only; ERCOT-wide features against a Houston hub price; outages, transmission constraints, reserve shortfalls and gas prices are not modelled. Not a trading signal.
""")
