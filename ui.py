"""
GridShock design system: tokens, global CSS, chart styling, layout helpers and cached loaders.

Light, quiet and data-first: off-white canvas, white surfaces only where they group
controls, hairline borders, near-black type, one cobalt accent. Red and green are
reserved for financially meaningful signals (spikes, losses, savings).
"""

from __future__ import annotations

import html as _html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as A
import risk_model as R

# --------------------------------------------------------------------------- tokens
BG = "#F8F9FB"
SURFACE = "#FFFFFF"
INK = "#0E1116"
TEXT2 = "#4A5263"
MUTED = "#8A93A3"
BORDER = "#E3E6EB"
GRID = "#EDEFF2"
ACCENT = "#2F55D4"        # cobalt: the subject series (price) and interactive state
ACCENT_SOFT = "#E9EEFB"
RED = "#C8372D"           # spikes, scarcity, losses
GREEN = "#178A55"         # savings
SERIES = {                # one colour per quantity, used on every page
    "rt_price": ACCENT,
    "da_price": "#9AA3B2",
    "net_load_mw": INK,
    "demand_mw": "#9AA3B2",
    "wind_mw": "#5E7194",
    "solar_mw": "#C08A1E",
    "temp_f": "#7A5C3E",
}
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"
THRESHOLDS = [50, 75, 100, 150, 200, 300]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, .stApp {{ background: {BG}; color: {INK}; font-feature-settings: "tnum" 1, "cv11" 1; }}
[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
.block-container {{ padding: 0 2.25rem 3rem 2.25rem !important; max-width: 100% !important; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 0 !important; }}

/* ---- top bar ---------------------------------------------------------- */
.st-key-gs_topbar {{ position: sticky; top: 0; z-index: 990; background: {BG};
   border-bottom: 1px solid {BORDER}; margin: 0 -2.25rem; padding: 0.55rem 2.25rem !important; }}
.gs-word {{ display: flex; align-items: center; gap: 9px; font-weight: 600; font-size: 15px;
   letter-spacing: -0.01em; color: {INK}; white-space: nowrap; margin-right: 1.25rem; }}
.gs-word img {{ display: block; }}
.gs-word .sub {{ color: {MUTED}; font-weight: 400; font-size: 13px; padding-left: 9px;
   border-left: 1px solid {BORDER}; }}
.st-key-gs_topbar [data-testid="stPageLink"] a {{ padding: 4px 10px; border-radius: 4px; }}
.st-key-gs_topbar [data-testid="stPageLink"] a p,
.st-key-gs_topbar [data-testid="stPageLink"] a span {{ font-size: 13.5px !important; color: {TEXT2}; font-weight: 500; }}
.st-key-gs_topbar [data-testid="stPageLink"] a:hover {{ background: #EEF0F4; }}
.st-key-gs_topbar [data-testid="stPageLink"] a[aria-current="page"],
.st-key-gs_topbar [data-testid="stPageLink"] a[data-active="true"] {{ background: {SURFACE};
   box-shadow: inset 0 0 0 1px {BORDER}; }}
.st-key-gs_topbar [data-testid="stPageLink"] a[aria-current="page"] p,
.st-key-gs_topbar [data-testid="stPageLink"] a[aria-current="page"] span {{ color: {INK}; }}
.st-key-gs_topbar label p {{ font-size: 12px !important; color: {MUTED}; }}
.st-key-gs_topbar [data-testid="stButtonGroup"] button {{ min-height: 28px; padding: 0 9px; font-size: 12.5px; }}
.gs-context {{ display: flex; flex-wrap: wrap; gap: 0 22px; font-size: 12.5px; color: {MUTED};
   padding: 9px 0 0 0; }}
.gs-context b {{ color: {TEXT2}; font-weight: 500; }}

/* ---- page header ------------------------------------------------------ */
.gs-page {{ padding: 1.6rem 0 0.4rem 0; }}
.gs-eyebrow {{ font-size: 11.5px; letter-spacing: 0.08em; text-transform: uppercase; color: {ACCENT};
   font-weight: 600; margin-bottom: 6px; }}
.gs-page h1 {{ font-size: 26px !important; font-weight: 600; letter-spacing: -0.02em; margin: 0 !important;
   padding: 0 !important; color: {INK}; line-height: 1.2; }}
.gs-page p {{ color: {TEXT2}; font-size: 14px; margin: 6px 0 0 0; max-width: 880px; }}

/* ---- KPI strip -------------------------------------------------------- */
.gs-kpis {{ display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr);
   border-top: 1px solid {BORDER}; border-bottom: 1px solid {BORDER}; margin: 1rem 0 1.4rem 0; }}
.gs-kpi {{ padding: 14px 18px 14px 0; }}
.gs-kpi + .gs-kpi {{ padding-left: 18px; border-left: 1px solid {BORDER}; }}
.gs-kpi .l {{ font-size: 12px; color: {MUTED}; font-weight: 500; white-space: nowrap; overflow: hidden;
   text-overflow: ellipsis; }}
.gs-kpi .v {{ font-size: 28px; font-weight: 600; letter-spacing: -0.02em; color: {INK}; line-height: 1.25;
   margin-top: 4px; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.gs-kpi .v small {{ font-size: 15px; font-weight: 500; color: {TEXT2}; margin-left: 3px; }}
.gs-kpi .s {{ font-size: 12.5px; color: {TEXT2}; margin-top: 2px; }}
.gs-kpi .v.neg {{ color: {RED}; }} .gs-kpi .v.pos {{ color: {GREEN}; }}

/* ---- sections, charts, insights -------------------------------------- */
.gs-section {{ display: flex; align-items: baseline; gap: 12px; margin: 1.6rem 0 0.2rem 0;
   padding-bottom: 8px; border-bottom: 1px solid {BORDER}; }}
.gs-section h2 {{ font-size: 15px !important; font-weight: 600; margin: 0 !important; padding: 0 !important; }}
.gs-section span {{ font-size: 12.5px; color: {MUTED}; }}
.gs-chart-title {{ font-size: 13.5px; font-weight: 600; color: {INK}; margin: 0.6rem 0 0 0; }}
.gs-chart-sub {{ font-size: 12.5px; color: {MUTED}; margin: 1px 0 0 0; }}
.gs-insight {{ border-left: 2px solid {INK}; padding: 2px 0 2px 14px; margin: 0.8rem 0 1rem 0; }}
.gs-insight .k {{ font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED};
   font-weight: 600; }}
.gs-insight .h {{ font-size: 15px; font-weight: 600; color: {INK}; margin: 4px 0 4px 0; line-height: 1.35; }}
.gs-insight .b {{ font-size: 13.5px; color: {TEXT2}; line-height: 1.55; }}
.gs-insight .b b {{ color: {INK}; font-weight: 600; }}
.gs-note {{ font-size: 12.5px; color: {MUTED}; line-height: 1.5; margin: 0.3rem 0 0.8rem 0; }}
.gs-banner {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 4px; padding: 10px 14px;
   font-size: 13px; color: {TEXT2}; margin: 0.8rem 0 0 0; }}
.gs-banner b {{ color: {INK}; }}
.gs-flag {{ font-size: 13px; color: {INK}; padding: 7px 0 7px 12px; border-left: 2px solid {RED}; margin: 6px 0; }}
.gs-ok {{ font-size: 13px; color: {TEXT2}; padding: 7px 0 7px 12px; border-left: 2px solid {BORDER}; margin: 6px 0; }}
.gs-readout .l {{ font-size: 12px; color: {MUTED}; font-weight: 500; }}
.gs-readout .v {{ font-size: 44px; font-weight: 600; letter-spacing: -0.03em; line-height: 1.1; color: {INK};
   font-variant-numeric: tabular-nums; }}
.gs-readout .s {{ font-size: 13px; color: {TEXT2}; }}
.gs-dl {{ display: grid; grid-template-columns: auto 1fr; gap: 6px 18px; font-size: 13px; margin: 0.6rem 0; }}
.gs-dl dt {{ color: {MUTED}; }} .gs-dl dd {{ margin: 0; color: {INK}; font-variant-numeric: tabular-nums; text-align: right; }}

/* ---- controls panel --------------------------------------------------- */
.st-key-gs_panel {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 4px;
   padding: 16px 18px 6px 18px !important; }}
.gs-panel-title {{ font-size: 12px; letter-spacing: 0.06em; text-transform: uppercase; color: {MUTED};
   font-weight: 600; margin-bottom: 2px; }}
[data-testid="stWidgetLabel"] p {{ font-size: 12.5px !important; color: {TEXT2} !important; font-weight: 500; }}

/* ---- tabs as sub-navigation ------------------------------------------ */
.stTabs [data-baseweb="tab-list"] {{ gap: 22px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: 8px 0; background: transparent; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 13.5px; font-weight: 500; color: {TEXT2}; }}
.stTabs [aria-selected="true"] p {{ color: {INK}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {INK}; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* ---- misc native components ------------------------------------------ */
[data-testid="stExpander"] details {{ border: none; border-top: 1px solid {BORDER}; border-radius: 0; }}
[data-testid="stExpander"] summary p {{ font-size: 13px; color: {TEXT2}; font-weight: 500; }}
[data-testid="stDataFrame"] {{ font-size: 12.5px; }}
hr {{ border-color: {BORDER} !important; }}
</style>
"""

_MARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="18" viewBox="0 0 22 18">'
    f'<path d="M1 13.5 H6 L8.2 10.5 L10.6 15 L13.4 2 L15.8 13.5 H21" fill="none" stroke="{INK}" '
    'stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>'
    f'<circle cx="13.4" cy="2.4" r="1.6" fill="{ACCENT}"/></svg>'
)
# st.html sanitizes inline <svg>, so the mark is embedded as a data-URI image.
_MARK_URI = "data:image/svg+xml;base64," + __import__("base64").b64encode(_MARK_SVG.encode()).decode()
WORDMARK = (f'<div class="gs-word"><img src="{_MARK_URI}" width="22" height="18" alt="">'
            '<span>GridShock</span><span class="sub">ERCOT research</span></div>')


def inject_css() -> None:
    st.html(CSS)


# --------------------------------------------------------------------------- formatting
def usd(v: float, d: int = 2) -> str:
    return f"-${abs(v):,.{d}f}" if v < 0 else f"${v:,.{d}f}"


def usd0(v: float) -> str:
    return usd(v, 0)


def usd_compact(v: float) -> str:
    a = abs(v)
    s = f"${a / 1e6:,.2f}M" if a >= 1e6 else f"${a / 1e3:,.1f}k" if a >= 1e4 else f"${a:,.0f}"
    return "-" + s if v < 0 else s


def gw(mw: float, d: int = 1) -> str:
    return f"{mw / 1e3:,.{d}f} GW"


def pct(v: float, d: int = 1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:.{d}f}%"


e = _html.escape


# --------------------------------------------------------------------------- layout blocks
def page_header(eyebrow: str, title: str, lede: str) -> None:
    st.html(f'<div class="gs-page"><div class="gs-eyebrow">{e(eyebrow)}</div>'
            f'<h1>{e(title)}</h1><p>{lede}</p></div>')


def kpis(items: list[tuple]) -> None:
    """items: (label, value, sub[, tone]) where tone in {'', 'neg', 'pos'}; value may contain <small>."""
    cells = []
    for it in items:
        label, value, sub = it[:3]
        tone = it[3] if len(it) > 3 else ""
        cells.append(f'<div class="gs-kpi"><div class="l">{e(label)}</div>'
                     f'<div class="v {tone}">{value}</div><div class="s">{sub}</div></div>')
    st.html(f'<div class="gs-kpis">{"".join(cells)}</div>')


def section(title: str, note: str = "") -> None:
    st.html(f'<div class="gs-section"><h2>{e(title)}</h2><span>{note}</span></div>')


def insight(kicker: str, headline: str, body: str) -> None:
    st.html(f'<div class="gs-insight"><div class="k">{e(kicker)}</div>'
            f'<div class="h">{headline}</div><div class="b">{body}</div></div>')


def note(text: str) -> None:
    st.html(f'<div class="gs-note">{text}</div>')


def banner(text: str) -> None:
    st.html(f'<div class="gs-banner">{text}</div>')


# --------------------------------------------------------------------------- charts
def style(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, template="none",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=TEXT2),
        margin=dict(l=8, r=8, t=34 if legend else 10, b=8),
        showlegend=legend,
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom",
                    font=dict(size=12, color=TEXT2), bgcolor="rgba(0,0,0,0)", itemclick="toggleothers"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(family=FONT, size=12, color=INK)),
        hovermode="closest",
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, ticks="outside", tickcolor=BORDER, ticklen=4,
                     zeroline=False, automargin=True, title_font=dict(size=12, color=MUTED),
                     tickfont=dict(color=TEXT2), showspikes=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=BORDER, showline=False, automargin=True,
                     title_font=dict(size=12, color=MUTED), tickfont=dict(color=TEXT2), ticks="")
    return fig


def timeseries(fig: go.Figure) -> go.Figure:
    """TradingView-style crosshair for time series."""
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikecolor=MUTED,
                     spikedash="solid", spikesnap="cursor")
    return fig


LOG_TICKS = dict(tickvals=[1, 3, 10, 30, 100, 300, 1000],
                 ticktext=["$1", "$3", "$10", "$30", "$100", "$300", "$1,000"])
MONEY = dict(tickformat="$,.1~f")
CHART_CONFIG = {"displayModeBar": False, "scrollZoom": False}


def chart(fig: go.Figure, title: str = "", sub: str = "", key: str | None = None) -> None:
    if title:
        st.html(f'<div class="gs-chart-title">{e(title)}</div>'
                + (f'<div class="gs-chart-sub">{sub}</div>' if sub else ""))
    st.plotly_chart(fig, width="stretch", theme=None, config=CHART_CONFIG, key=key)


# --------------------------------------------------------------------------- data & state
@st.cache_data(show_spinner="Loading market data…")
def load() -> pd.DataFrame:
    return A.add_ramp_features(A.load_data())


@st.cache_resource(show_spinner="Training and evaluating spike-risk models…")
def model_report(threshold: float) -> R.ModelReport:
    return R.evaluate_models(load(), threshold)


@st.cache_resource(show_spinner="Fitting scenario models…")
def scenario_model(threshold: float) -> R.ScenarioModel:
    return R.fit_scenario_model(load(), threshold)


def threshold() -> float:
    return float(st.session_state.get("threshold") or 100)


def date_range(key: str, df: pd.DataFrame, label: str = "Period") -> pd.DataFrame:
    """Compact period selector shared by every page. Returns the filtered frame."""
    lo, hi = df["date"].min().date(), df["date"].max().date()
    val = st.date_input(label, (lo, hi), min_value=lo, max_value=hi, key=key, format="MM/DD/YYYY")
    if not isinstance(val, (tuple, list)) or len(val) != 2:
        st.caption("Select an end date to apply the period.")
        return df
    start, end = val
    return df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]


def methodology() -> None:
    with st.expander("Sources, methodology and limitations"):
        st.markdown("""
**Sources** (public, downloaded by `fetch_data.py`)
- ERCOT MIS *Historical RTM Load Zone and Hub Prices* (NP6-785-ER): 15-minute real-time settlement point prices at HB_HOUSTON. Hourly price = mean of the four 15-minute prices; the hourly max/min 15-minute prices are also kept.
- ERCOT MIS *Historical DAM Load Zone and Hub Prices* (NP4-180-ER): hourly day-ahead prices.
- U.S. EIA Hourly Electric Grid Monitor (Form EIA-930), balancing authority ERCO: demand, wind and solar (API v2; identical to EIA bulk files in all 2,208 hours).
- Open-Meteo Historical Weather API (ERA5 reanalysis), Houston: temperature, relative humidity, 10 m wind speed. Gridded reanalysis, not a station record.

**Time alignment.** All series are UTC hour-start intervals. ERCOT hour-ending CPT (with the DST repeated-hour flag) and EIA UTC hour-ending labels are shifted back one hour; weather is the instantaneous value at the end of each hour. Times on screen are Central Prevailing Time.

**Limitations.** One summer (92 days); ~50 spike hours at $100, so frequencies carry wide uncertainty. ERCOT-wide demand and renewables are paired with a Houston hub price and Houston weather; node congestion is not captured. Outages, reserve deployments and transmission constraints are not in the data, so spikes they cause appear unexplained. Relationships are associations, not causal effects.
""")
