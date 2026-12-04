"""
GridShock hedging desk - historical procurement scenario analysis.

Setting: a hypothetical Texas data center buys a constant `load_mw` every hour at the
ERCOT HB_HOUSTON real-time price. It can fix the price on a share `hedge_ratio` of that
volume with a fixed-price swap (or fixed-price supply block) at `hedge_price` $/MWh.

    hourly cost = load_mw * [hedge_ratio * hedge_price + (1 - hedge_ratio) * RT price]

Equivalently: buy all energy at RT and receive swap payoff hedge_ratio*load*(RT - K).

Assumptions (stated in the dashboard as well)
    - Constant consumption every hour (no load shape, no load-price correlation).
    - Hedge settles at the same HB_HOUSTON RT price paid for energy: no basis risk.
    - No transaction costs, bid-ask spreads, credit/collateral requirements or margin calls.
    - The hedge price is a user input, not an observed forward quote; there is no forward
      curve for summer 2025 in this dataset.
    - With constant load, using the hourly mean of the four 15-minute settlement prices is
      exact (each interval carries load * 0.25 MWh).
    - Historical scenario analysis only. Past prices do not predict future savings.

Because the hedged leg is a constant cost, every risk metric here scales linearly with
(1 - hedge_ratio): this is a property of the assumptions, not a finding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import analytics as A

PRICE_COL = A.PRICE_COL


def select_period(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Rows whose CPT market day lies in [start, end] (inclusive)."""
    m = pd.Series(True, index=df.index)
    if start is not None:
        m &= df["date"] >= pd.Timestamp(start)
    if end is not None:
        m &= df["date"] <= pd.Timestamp(end)
    out = df[m]
    if out.empty:
        raise ValueError("Selected period contains no data.")
    return out


def hourly_costs(df: pd.DataFrame, load_mw: float, hedge_ratio: float,
                 hedge_price: float) -> pd.Series:
    """Hourly procurement cost in $."""
    if load_mw < 0:
        raise ValueError("load_mw must be non-negative")
    if not 0 <= hedge_ratio <= 1:
        raise ValueError("hedge_ratio must be between 0 and 1")
    p = df[PRICE_COL]
    return (load_mw * (hedge_ratio * hedge_price + (1 - hedge_ratio) * p)).rename("cost")


def daily_costs(df: pd.DataFrame, load_mw: float, hedge_ratio: float,
                hedge_price: float) -> pd.Series:
    return hourly_costs(df, load_mw, hedge_ratio, hedge_price).groupby(df["date"]).sum()


def cost_metrics(df: pd.DataFrame, load_mw: float, hedge_ratio: float,
                 hedge_price: float, car_level: float = 0.95) -> dict:
    h = hourly_costs(df, load_mw, hedge_ratio, hedge_price)
    d = h.groupby(df["date"]).sum()
    energy_mwh = load_mw * len(df)
    total = float(h.sum())
    return {
        "hedge_ratio": hedge_ratio,
        "total_cost": total,
        "energy_mwh": energy_mwh,
        "effective_price": total / energy_mwh if energy_mwh else np.nan,
        "mean_daily_cost": float(d.mean()),
        "daily_cost_std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "worst_daily_cost": float(d.max()),
        "worst_day": d.idxmax(),
        # Historical cost-at-risk: the daily cost exceeded on only (1 - level) of days
        "car_95": float(d.quantile(car_level)),
        "car_95_excess": float(d.quantile(car_level) - d.mean()),
        "days": int(len(d)),
    }


def compare_strategies(df: pd.DataFrame, load_mw: float, hedge_ratio: float,
                       hedge_price: float) -> pd.DataFrame:
    """Unhedged vs partially hedged vs fully hedged, with savings and vol reduction vs unhedged."""
    rows = {
        "Unhedged": cost_metrics(df, load_mw, 0.0, hedge_price),
        f"Partially hedged ({hedge_ratio:.0%})": cost_metrics(df, load_mw, hedge_ratio, hedge_price),
        "Fully hedged": cost_metrics(df, load_mw, 1.0, hedge_price),
    }
    out = pd.DataFrame(rows).T
    base = rows["Unhedged"]
    out["savings_vs_unhedged"] = base["total_cost"] - out["total_cost"].astype(float)
    out["vol_reduction"] = (1 - out["daily_cost_std"].astype(float) / base["daily_cost_std"]
                            if base["daily_cost_std"] else 0.0)
    out["car_reduction"] = base["car_95"] - out["car_95"].astype(float)
    return out


def hedge_ratio_sensitivity(df: pd.DataFrame, load_mw: float, hedge_price: float,
                            ratios=np.linspace(0, 1, 21)) -> pd.DataFrame:
    base = cost_metrics(df, load_mw, 0.0, hedge_price)
    rows = [cost_metrics(df, load_mw, float(r), hedge_price) for r in ratios]
    out = pd.DataFrame(rows)
    out["savings_vs_unhedged"] = base["total_cost"] - out["total_cost"]
    out["vol_reduction"] = 1 - out["daily_cost_std"] / base["daily_cost_std"] if base["daily_cost_std"] else 0.0
    out["car_reduction"] = base["car_95"] - out["car_95"]
    return out


def breakeven_hedge_price(df: pd.DataFrame) -> float:
    """Hedge price at which hedging was cost-neutral over the period (constant load: mean RT price)."""
    return float(df[PRICE_COL].mean())


def cost_per_unit_risk_reduction(df: pd.DataFrame, load_mw: float, hedge_price: float) -> float:
    """$ of extra (or saved, if negative) cost per $1 of daily-std reduction, moving 0% -> 100%."""
    u = cost_metrics(df, load_mw, 0.0, hedge_price)
    f = cost_metrics(df, load_mw, 1.0, hedge_price)
    dstd = u["daily_cost_std"] - f["daily_cost_std"]
    return (f["total_cost"] - u["total_cost"]) / dstd if dstd else np.nan
