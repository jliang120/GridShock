"""
GridShock analytics engine.

Research question: under what market conditions do ERCOT Houston Hub real-time
prices spike, and how can market participants manage that exposure?

All functions take the hourly frame produced by `load_data()` (built from
data/merged_data.csv by fetch_data.py) and return plain pandas objects, so they
can be tested in isolation and reused by the risk model and the dashboard.

Everything here is descriptive / associational. A correlation or a conditional
frequency says how often prices spiked when a condition held in this sample;
it does not establish that the condition caused the spike.

Run `python analytics.py` to print the quantitative findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "merged_data.csv"
MARKET_TZ = "America/Chicago"
DEFAULT_SPIKE_THRESHOLD = 100.0  # $/MWh
PRICE_COL = "rt_price"           # hourly mean of the four 15-min RT SPPs at HB_HOUSTON
EVENING_HOURS = range(17, 23)    # local hour-start 17:00..22:00 CPT (HE18..HE23)


# --------------------------------------------------------------------------- loading
def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load merged hourly data, indexed by hour-start UTC, with local-time helpers."""
    df = pd.read_csv(path, parse_dates=["timestamp_utc"]).set_index("timestamp_utc").sort_index()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return add_time_features(add_net_load(df))


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    local = df.index.tz_convert(MARKET_TZ)
    df["local_time"] = local
    df["hour"] = local.hour                      # local hour-start (0..23); HE = hour + 1
    df["date"] = pd.to_datetime(local.date)      # ERCOT market day (CPT)
    df["weekday"] = local.day_of_week
    df["month"] = local.month
    return df


def add_net_load(df: pd.DataFrame) -> pd.DataFrame:
    """Net load = demand - wind - solar (MW): load that dispatchable units must serve."""
    df = df.copy()
    df["net_load_mw"] = df["demand_mw"] - df["wind_mw"] - df["solar_mw"]
    return df


# --------------------------------------------------------------------------- spikes
def flag_spikes(df: pd.DataFrame, threshold: float = DEFAULT_SPIKE_THRESHOLD,
                price_col: str = PRICE_COL) -> pd.Series:
    """Boolean Series: price >= threshold ($/MWh)."""
    return (df[price_col] >= threshold).rename("spike")


def spike_summary(df: pd.DataFrame, threshold: float = DEFAULT_SPIKE_THRESHOLD,
                  price_col: str = PRICE_COL) -> dict:
    spikes = flag_spikes(df, threshold, price_col)
    daily = spikes.groupby(df["date"]).any()
    return {
        "threshold": threshold,
        "hours": int(len(df)),
        "spike_hours": int(spikes.sum()),
        "spike_hour_rate": float(spikes.mean()),
        "days": int(daily.size),
        "spike_days": int(daily.sum()),
        "spike_day_rate": float(daily.mean()),
        # share of total energy cost (flat 1 MW load) incurred during spike hours
        "cost_share_in_spike_hours": float(df.loc[spikes, price_col].sum() / df[price_col].sum()),
    }


def hourly_spike_frequency(df: pd.DataFrame, threshold: float = DEFAULT_SPIKE_THRESHOLD,
                           price_col: str = PRICE_COL) -> pd.DataFrame:
    """Spike frequency by local hour of day (hour-start, CPT)."""
    s = flag_spikes(df, threshold, price_col)
    g = s.groupby(df["hour"])
    out = pd.DataFrame({"hours": g.size(), "spikes": g.sum(), "spike_rate": g.mean(),
                        "mean_price": df.groupby("hour")[price_col].mean()})
    out.index.name = "hour_start_cpt"
    return out


def daily_spike_frequency(df: pd.DataFrame, threshold: float = DEFAULT_SPIKE_THRESHOLD,
                          price_col: str = PRICE_COL) -> pd.DataFrame:
    """Per market day: number of spike hours, max/mean price."""
    s = flag_spikes(df, threshold, price_col)
    return pd.DataFrame({
        "spike_hours": s.groupby(df["date"]).sum(),
        "max_price": df.groupby("date")[price_col].max(),
        "mean_price": df.groupby("date")[price_col].mean(),
        "max_temp_f": df.groupby("date")["temp_f"].max(),
        "peak_net_load_mw": df.groupby("date")["net_load_mw"].max(),
    })


def spike_heatmap(df: pd.DataFrame, threshold: float = DEFAULT_SPIKE_THRESHOLD,
                  price_col: str = PRICE_COL) -> pd.DataFrame:
    """Date x local hour matrix of prices (for heatmaps)."""
    return df.pivot_table(index="date", columns="hour", values=price_col, aggfunc="mean")


# --------------------------------------------------------------------------- volatility
def price_changes(df: pd.DataFrame, price_col: str = PRICE_COL) -> pd.Series:
    """Hour-over-hour price change in $/MWh. Differences, not log returns: prices can be <= 0."""
    return df[price_col].diff().rename("price_change")


def rolling_volatility(df: pd.DataFrame, window_hours: int = 24,
                       price_col: str = PRICE_COL) -> pd.Series:
    """Rolling std dev of hourly price changes ($/MWh) over `window_hours`."""
    return price_changes(df, price_col).rolling(window_hours, min_periods=window_hours).std() \
        .rename(f"vol_{window_hours}h")


def daily_volatility(df: pd.DataFrame, price_col: str = PRICE_COL) -> pd.Series:
    """Std dev of hourly price changes within each market day ($/MWh) - 23 changes per
    24-hour day; the jump from the previous day's last hour is excluded."""
    return df[price_col].groupby(df["date"]).diff().groupby(df["date"]).std().rename("daily_vol")


# --------------------------------------------------------------------------- negative prices
def negative_price_analysis(df: pd.DataFrame) -> dict:
    """Counts of negative hourly and 15-min prices, and conditions when they occurred."""
    neg = df[PRICE_COL] < 0
    out = {
        "negative_hours": int(neg.sum()),
        "negative_hour_rate": float(neg.mean()),
        "hours_with_negative_15min": int((df["rt_price_min_15min"] < 0).sum()),
        "min_hourly_price": float(df[PRICE_COL].min()),
        "min_15min_price": float(df["rt_price_min_15min"].min()),
        "hours_below_10": int((df[PRICE_COL] < 10).sum()),
    }
    low = df[PRICE_COL] < 10
    if low.any():
        out["renewable_share_when_below_10"] = float(
            ((df["wind_mw"] + df["solar_mw"]) / df["demand_mw"])[low].mean())
        out["renewable_share_otherwise"] = float(
            ((df["wind_mw"] + df["solar_mw"]) / df["demand_mw"])[~low].mean())
    out["events"] = df.loc[df["rt_price_min_15min"] < 0,
                           ["hour_ending_cpt", PRICE_COL, "rt_price_min_15min",
                            "net_load_mw", "wind_mw", "solar_mw"]]
    return out


# --------------------------------------------------------------------------- sensitivity
@dataclass
class Sensitivity:
    variable: str
    slope: float           # OLS $/MWh per unit of variable
    slope_unit: str
    pearson: float
    spearman: float
    binned: pd.DataFrame   # mean/median price and spike rate by bin


def price_sensitivity(df: pd.DataFrame, variable: str, bins: list[float] | int = 8,
                      threshold: float = DEFAULT_SPIKE_THRESHOLD, scale: float = 1.0,
                      unit: str = "") -> Sensitivity:
    """Price response to `variable`: OLS slope, Pearson/Spearman correlation and binned stats.

    Electricity prices are convex in load, so the binned table (median and spike rate by
    bin) is more informative than the linear slope, which is shown only as a summary.
    """
    x = df[variable] / scale
    y = df[PRICE_COL]
    slope = float(np.polyfit(x, y, 1)[0])
    cats = pd.cut(x, bins=bins, include_lowest=True)
    spikes = flag_spikes(df, threshold)
    g = df.groupby(cats, observed=True)
    binned = pd.DataFrame({
        "hours": g.size(),
        "mean_price": g[PRICE_COL].mean(),
        "median_price": g[PRICE_COL].median(),
        "p95_price": g[PRICE_COL].quantile(0.95),
        "spike_rate": spikes.groupby(cats, observed=True).mean(),
    })
    return Sensitivity(variable, slope, unit, float(x.corr(y)),
                       float(x.corr(y, method="spearman")), binned)


# --------------------------------------------------------------------------- correlation
CORR_COLS = [PRICE_COL, "da_price", "demand_mw", "wind_mw", "solar_mw", "net_load_mw",
             "temp_f", "rel_humidity_pct", "wind_speed_mph"]


def correlation_matrix(df: pd.DataFrame, method: str = "spearman",
                       cols: list[str] = CORR_COLS) -> pd.DataFrame:
    """Spearman (rank) by default: robust to the heavy right tail of prices."""
    return df[cols].corr(method=method)


# --------------------------------------------------------------------------- events
EVENT_COLS = ["hour_ending_cpt", PRICE_COL, "rt_price_max_15min", "da_price",
              "demand_mw", "wind_mw", "solar_mw", "net_load_mw", "net_load_ramp_3h",
              "solar_change_3h", "temp_f", "rel_humidity_pct"]


def top_spike_events(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Largest hourly RT prices with contemporaneous market conditions."""
    d = add_ramp_features(df) if "net_load_ramp_3h" not in df else df
    return d.nlargest(n, PRICE_COL)[EVENT_COLS]


def spike_episodes(df: pd.DataFrame, threshold: float = DEFAULT_SPIKE_THRESHOLD) -> pd.DataFrame:
    """Group consecutive spike hours into episodes."""
    s = flag_spikes(df, threshold)
    episode_id = (s != s.shift()).cumsum()[s]
    if episode_id.empty:
        return pd.DataFrame()
    d = df[s]
    g = d.groupby(episode_id.values)
    return pd.DataFrame({
        "start_he_cpt": g["hour_ending_cpt"].first(),
        "hours": g.size(),
        "peak_price": g[PRICE_COL].max(),
        "avg_price": g[PRICE_COL].mean(),
        "peak_15min": g["rt_price_max_15min"].max(),
        "avg_net_load_mw": g["net_load_mw"].mean(),
        "avg_temp_f": g["temp_f"].mean(),
    }).sort_values("peak_price", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- conditional
def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (behaves well for small k)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def conditional_spike_frequency(df: pd.DataFrame, conditions: dict[str, pd.Series],
                                threshold: float = DEFAULT_SPIKE_THRESHOLD) -> pd.DataFrame:
    """P(spike | condition) with sample sizes and 95% Wilson intervals.

    `conditions` maps a label to a boolean mask aligned with df.
    """
    s = flag_spikes(df, threshold)
    base = s.mean()
    rows = []
    for label, mask in conditions.items():
        mask = mask.reindex(df.index).fillna(False).astype(bool)
        n, k = int(mask.sum()), int(s[mask].sum())
        lo, hi = wilson_interval(k, n)
        rate = k / n if n else np.nan
        rows.append({"condition": label, "hours": n, "spike_hours": k, "spike_rate": rate,
                     "ci_low": lo, "ci_high": hi, "lift_vs_base": rate / base if base else np.nan})
    return pd.DataFrame(rows).set_index("condition")


def standard_conditions(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Market-condition masks used in the research summary (quantiles from this sample)."""
    d = add_ramp_features(df) if "net_load_ramp_3h" not in df else df
    nl90 = d["net_load_mw"].quantile(0.90)
    nl50 = d["net_load_mw"].quantile(0.50)
    t90 = d["temp_f"].quantile(0.90)
    ramp90 = d["net_load_ramp_3h"].quantile(0.90)
    wind25 = d["wind_mw"].quantile(0.25)
    evening = d["hour"].isin(EVENING_HOURS)
    return {
        "All hours": pd.Series(True, index=d.index),
        "Evening (17:00-22:59 CPT)": evening,
        "Non-evening": ~evening,
        f"Net load >= p90 ({nl90/1e3:.1f} GW)": d["net_load_mw"] >= nl90,
        f"Net load < median ({nl50/1e3:.1f} GW)": d["net_load_mw"] < nl50,
        f"Temp >= p90 ({t90:.1f} °F)": d["temp_f"] >= t90,
        f"Wind <= p25 ({wind25/1e3:.1f} GW)": d["wind_mw"] <= wind25,
        f"3h net-load ramp >= p90 ({ramp90/1e3:.1f} GW)": d["net_load_ramp_3h"] >= ramp90,
        "Evening & net load >= p90": evening & (d["net_load_mw"] >= nl90),
        "Evening & wind <= p25": evening & (d["wind_mw"] <= wind25),
        "Evening & net load >= p90 & wind <= p25":
            evening & (d["net_load_mw"] >= nl90) & (d["wind_mw"] <= wind25),
    }


# --------------------------------------------------------------------------- solar / ramps
def add_ramp_features(df: pd.DataFrame, lag: int = 3) -> pd.DataFrame:
    """Backward-looking changes over `lag` hours (only uses information up to hour t)."""
    df = df.copy()
    df[f"net_load_ramp_{lag}h"] = df["net_load_mw"].diff(lag)
    df[f"solar_change_{lag}h"] = df["solar_mw"].diff(lag)
    return df


def evening_ramp_analysis(df: pd.DataFrame, threshold: float = DEFAULT_SPIKE_THRESHOLD) -> dict:
    """Solar decline -> evening net-load ramp -> price spikes, in evening hours only."""
    d = add_ramp_features(df)
    s = flag_spikes(d, threshold)
    ev = d["hour"].isin(EVENING_HOURS)
    e = d[ev].copy()
    e["spike"] = s[ev]
    e["ramp_tercile"] = pd.qcut(e["net_load_ramp_3h"], 3, labels=["low", "mid", "high"])
    e["solar_drop_tercile"] = pd.qcut(-e["solar_change_3h"], 3, labels=["small", "mid", "large"])
    by_ramp = e.groupby("ramp_tercile", observed=True).agg(
        hours=("spike", "size"), spikes=("spike", "sum"), spike_rate=("spike", "mean"),
        mean_price=(PRICE_COL, "mean"),
        ramp_gw_min=("net_load_ramp_3h", lambda x: x.min() / 1e3),
        ramp_gw_max=("net_load_ramp_3h", lambda x: x.max() / 1e3))
    by_solar = e.groupby("solar_drop_tercile", observed=True).agg(
        hours=("spike", "size"), spikes=("spike", "sum"), spike_rate=("spike", "mean"),
        mean_price=(PRICE_COL, "mean"))

    # Per-day: largest evening net-load ramp vs evening max price
    daily = e.groupby("date").agg(max_ramp_mw=("net_load_ramp_3h", "max"),
                                  max_price=(PRICE_COL, "max"),
                                  spike=("spike", "any"))
    # Average diurnal shapes for plotting
    shape = d.groupby("hour")[["solar_mw", "wind_mw", "net_load_mw", "demand_mw", PRICE_COL]].mean()
    spike_hours = d.loc[s, "hour"]
    return {
        "share_of_spikes_in_evening": float(ev[s].mean()) if s.any() else np.nan,
        "evening_share_of_hours": float(ev.mean()),
        "spike_rate_evening": float(s[ev].mean()),
        "spike_rate_other": float(s[~ev].mean()),
        "by_ramp_tercile": by_ramp,
        "by_solar_drop_tercile": by_solar,
        "daily": daily,
        "daily_ramp_price_spearman": float(daily["max_ramp_mw"].corr(daily["max_price"], method="spearman")),
        "spike_hour_counts": spike_hours.value_counts().sort_index(),
        "diurnal_shape": shape,
        "solar_peak_hour": int(shape["solar_mw"].idxmax()),
        "net_load_peak_hour": int(shape["net_load_mw"].idxmax()),
        "demand_peak_hour": int(shape["demand_mw"].idxmax()),
        "price_peak_hour": int(shape[PRICE_COL].idxmax()),
    }


# --------------------------------------------------------------------------- report
def market_statistics(df: pd.DataFrame) -> dict:
    p = df[PRICE_COL]
    return {
        "mean_rt": p.mean(), "median_rt": p.median(), "p95_rt": p.quantile(0.95),
        "p99_rt": p.quantile(0.99), "max_rt": p.max(), "min_rt": p.min(),
        "mean_da": df["da_price"].mean(), "mean_da_rt_spread": df["da_rt_spread"].mean(),
        "mean_demand_gw": df["demand_mw"].mean() / 1e3, "peak_demand_gw": df["demand_mw"].max() / 1e3,
        "peak_net_load_gw": df["net_load_mw"].max() / 1e3,
        "wind_share": df["wind_mw"].sum() / df["demand_mw"].sum(),
        "solar_share": df["solar_mw"].sum() / df["demand_mw"].sum(),
        "mean_abs_hourly_change": price_changes(df).abs().mean(),
        "std_hourly_change": price_changes(df).std(),
    }


def print_findings(df: pd.DataFrame, threshold: float = DEFAULT_SPIKE_THRESHOLD) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    fmt = "{:,.2f}".format
    print("=" * 78)
    print(f"GRIDSHOCK FINDINGS - HB_HOUSTON RT, {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}")
    print("=" * 78)
    st = market_statistics(df)
    print("\nMarket statistics ($/MWh unless noted)")
    for k, v in st.items():
        print(f"  {k:<26} {v:,.3f}")

    ss = spike_summary(df, threshold)
    print(f"\nSpikes (hourly RT >= ${threshold:,.0f}/MWh)")
    for k, v in ss.items():
        print(f"  {k:<26} {v:,.4f}" if isinstance(v, float) else f"  {k:<26} {v}")

    print("\nSpike frequency by local hour (only hours with spikes)")
    h = hourly_spike_frequency(df, threshold)
    print(h[h["spikes"] > 0].to_string(float_format=fmt))

    print("\nVolatility of hourly price changes ($/MWh)")
    dv = daily_volatility(df)
    print(f"  std of all hourly changes {price_changes(df).std():.2f}; "
          f"median daily vol {dv.median():.2f}; max daily vol {dv.max():.2f} on {dv.idxmax():%Y-%m-%d}")
    rv = rolling_volatility(df)
    print(f"  24h rolling vol: median {rv.median():.2f}, max {rv.max():.2f}")

    neg = negative_price_analysis(df)
    print("\nNegative / low prices")
    for k, v in neg.items():
        if k != "events":
            print(f"  {k:<32} {v:,.4f}" if isinstance(v, float) else f"  {k:<32} {v}")
    print(neg["events"].to_string(float_format=fmt))

    print("\nPrice sensitivity")
    for var, scale, unit, bins in [("temp_f", 1, "°F", [70, 75, 80, 85, 90, 95, 100]),
                                   ("net_load_mw", 1e3, "GW", [15, 25, 35, 45, 50, 55, 60, 65, 70])]:
        s = price_sensitivity(df, var, bins=bins, threshold=threshold, scale=scale, unit=unit)
        print(f"  {var}: OLS slope {s.slope:.2f} $/MWh per {unit}; "
              f"Pearson {s.pearson:.2f}; Spearman {s.spearman:.2f}")
        print(s.binned.to_string(float_format=fmt))

    print("\nSpearman correlation matrix")
    print(correlation_matrix(df).to_string(float_format="{:.2f}".format))

    print("\nTop 10 hours")
    print(top_spike_events(df).to_string(float_format=fmt))
    print("\nSpike episodes (consecutive spike hours)")
    print(spike_episodes(df, threshold).head(10).to_string(float_format=fmt))

    print("\nConditional spike frequency (95% Wilson CI)")
    print(conditional_spike_frequency(df, standard_conditions(df), threshold)
          .to_string(float_format="{:.3f}".format))

    ev = evening_ramp_analysis(df, threshold)
    print("\nSolar decline / evening ramp")
    for k in ("share_of_spikes_in_evening", "evening_share_of_hours", "spike_rate_evening",
              "spike_rate_other", "daily_ramp_price_spearman", "solar_peak_hour",
              "net_load_peak_hour", "demand_peak_hour", "price_peak_hour"):
        print(f"  {k:<30} {ev[k]:.3f}" if isinstance(ev[k], float) else f"  {k:<30} {ev[k]}")
    print("  By 3h net-load ramp tercile (evening hours):")
    print(ev["by_ramp_tercile"].to_string(float_format=fmt))
    print("  By 3h solar-drop tercile (evening hours):")
    print(ev["by_solar_drop_tercile"].to_string(float_format=fmt))


if __name__ == "__main__":
    print_findings(load_data())
