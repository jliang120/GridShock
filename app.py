"""
GridShock - ERCOT price-spike research platform (Streamlit).

Run:  streamlit run app.py
Data: data/merged_data.csv, built by fetch_data.py from ERCOT, EIA-930 and Open-Meteo.

This file is the router and top bar. Pages live in views/, shared design system in ui.py.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import analytics as A
import ui

st.set_page_config(page_title="GridShock · ERCOT price-spike research", layout="wide",
                   initial_sidebar_state="collapsed")
ui.inject_css()

PAGES = [
    st.Page("views/overview.py", title="Market Overview", url_path="market-overview", default=True),
    st.Page("views/scarcity.py", title="Scarcity Intelligence", url_path="scarcity"),
    st.Page("views/events.py", title="Event Explorer", url_path="events"),
    st.Page("views/risk.py", title="Risk Simulator", url_path="risk"),
    st.Page("views/hedging.py", title="Hedging Desk", url_path="hedging"),
]


def _overview_alias() -> None:
    """The default page is served at "/"; keep /overview working as a link target."""
    st.switch_page(PAGES[0])


current = st.navigation(PAGES + [st.Page(_overview_alias, title="Market Overview (alias)", url_path="overview")],
                        position="hidden")

if not Path(A.DATA_PATH).exists():
    st.error(f"Dataset not found at `{A.DATA_PATH}`. Build it with `python fetch_data.py` "
             "(see README for the optional EIA API key).")
    st.stop()
try:
    DF = ui.load()
except Exception as exc:  # noqa: BLE001 - readable error instead of a traceback
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

# ---------------------------------------------------------------- top bar
with st.container(horizontal=True, vertical_alignment="center", gap="small", key="gs_topbar"):
    st.html(ui.WORDMARK, width="content")
    for page in PAGES:
        st.page_link(page)
    st.space("stretch")
    st.segmented_control("Spike threshold", ui.THRESHOLDS, default=100, required=True, key="threshold",
                         format_func=lambda v: f"${v}", label_visibility="collapsed",
                         help="An hour counts as a spike when the hourly HB_HOUSTON real-time price is at or "
                              "above this level ($/MWh). Applies to every page.")

first, last = DF["date"].min(), DF["date"].max()
st.html(
    '<div class="gs-context">'
    '<span>Market <b>ERCOT · HB_HOUSTON hub</b></span>'
    '<span>Price <b>Real-time SPP, hourly mean of 15-min</b></span>'
    f'<span>Period <b>{first:%b %-d} – {last:%b %-d, %Y}</b> (CPT market days)</span>'
    f'<span>Spike <b>≥ ${ui.threshold():,.0f}/MWh</b></span>'
    '<span>Sources <b>ERCOT MIS · EIA-930 · Open-Meteo ERA5</b></span>'
    '</div>'
)

try:
    current.run()
except Exception as exc:  # noqa: BLE001 - keep the app usable and the error readable
    st.error(f"Something went wrong rendering this page: {type(exc).__name__}: {exc}")
    st.exception(exc)
