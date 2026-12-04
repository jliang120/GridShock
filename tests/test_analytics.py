import numpy as np
import pandas as pd
import pytest

import analytics as A


def synthetic(prices, start="2025-06-01 05:00", **cols):
    """Hourly frame starting at local midnight CPT (05:00 UTC in summer)."""
    n = len(prices)
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC", name="timestamp_utc")
    df = pd.DataFrame({
        "rt_price": prices,
        "rt_price_max_15min": cols.get("pmax", prices),
        "rt_price_min_15min": cols.get("pmin", prices),
        "da_price": cols.get("da", prices),
        "demand_mw": cols.get("demand", np.full(n, 60_000.0)),
        "wind_mw": cols.get("wind", np.full(n, 10_000.0)),
        "solar_mw": cols.get("solar", np.full(n, 5_000.0)),
        "temp_f": cols.get("temp", np.full(n, 85.0)),
        "rel_humidity_pct": np.full(n, 70.0),
        "wind_speed_mph": np.full(n, 5.0),
        "hour_ending_cpt": [f"HE{i}" for i in range(n)],
    }, index=idx)
    df["da_rt_spread"] = df["da_price"] - df["rt_price"]
    return A.add_time_features(A.add_net_load(df))


def test_time_features_local_hour_and_market_day():
    df = synthetic(np.zeros(48))
    assert df["hour"].iloc[0] == 0 and df["hour"].iloc[23] == 23
    assert df["date"].nunique() == 2
    assert (df["date"].iloc[:24] == pd.Timestamp("2025-06-01")).all()


def test_net_load():
    df = synthetic(np.zeros(3), demand=np.array([100., 200, 300]),
                   wind=np.array([10., 20, 30]), solar=np.array([1., 2, 3]))
    assert df["net_load_mw"].tolist() == [89, 178, 267]


def test_spike_flag_inclusive_threshold_and_configurable():
    df = synthetic(np.array([99.99, 100.0, 250.0, -5.0]))
    assert A.flag_spikes(df).tolist() == [False, True, True, False]
    assert A.flag_spikes(df, threshold=200).tolist() == [False, False, True, False]


def test_spike_summary_counts_days():
    p = np.full(48, 20.0)
    p[20] = 150  # day 1 only
    p[21] = 120
    s = A.spike_summary(synthetic(p))
    assert s["spike_hours"] == 2 and s["spike_days"] == 1 and s["days"] == 2
    assert s["spike_day_rate"] == pytest.approx(0.5)
    assert s["cost_share_in_spike_hours"] == pytest.approx(270 / (46 * 20 + 270))


def test_price_changes_handle_negative_prices():
    df = synthetic(np.array([-10.0, 5.0, 0.0, 20.0]))
    ch = A.price_changes(df)
    assert np.isnan(ch.iloc[0])
    assert ch.iloc[1:].tolist() == [15.0, -5.0, 20.0]  # log returns would be undefined here


def test_rolling_volatility_matches_numpy():
    rng = np.random.default_rng(0)
    p = rng.normal(30, 10, 100)
    df = synthetic(p)
    vol = A.rolling_volatility(df, window_hours=24)
    expected = np.std(np.diff(p)[-24:], ddof=1)
    assert vol.iloc[-1] == pytest.approx(expected)
    assert vol.iloc[:24].isna().all()  # needs 24 changes = 25 prices


def test_hourly_spike_frequency():
    p = np.full(72, 20.0)
    p[[19, 43, 20]] = 300  # hour 19 on two days, hour 20 on one
    h = A.hourly_spike_frequency(synthetic(p))
    assert h.loc[19, "spikes"] == 2 and h.loc[19, "spike_rate"] == pytest.approx(2 / 3)
    assert h.loc[20, "spikes"] == 1 and h["spikes"].sum() == 3


def test_negative_price_analysis():
    p = np.array([5.0, -1.0, 30.0, 40.0])
    df = synthetic(p, pmin=np.array([5.0, -3.0, 30.0, -0.5]))
    n = A.negative_price_analysis(df)
    assert n["negative_hours"] == 1 and n["hours_with_negative_15min"] == 2
    assert n["min_15min_price"] == -3.0 and n["hours_below_10"] == 2


def test_wilson_interval_known_values():
    lo, hi = A.wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = A.wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert all(np.isnan(A.wilson_interval(0, 0)))


def test_conditional_spike_frequency():
    p = np.array([200.0, 20, 200, 20, 20, 20, 20, 20])
    df = synthetic(p)
    mask = pd.Series([True, True, True, True, False, False, False, False], index=df.index)
    t = A.conditional_spike_frequency(df, {"cond": mask})
    assert t.loc["cond", "hours"] == 4 and t.loc["cond", "spike_hours"] == 2
    assert t.loc["cond", "spike_rate"] == 0.5
    assert t.loc["cond", "lift_vs_base"] == pytest.approx(0.5 / 0.25)


def test_ramp_features_are_backward_looking():
    solar = np.array([10.0, 8, 6, 4, 2, 0])
    df = A.add_ramp_features(synthetic(np.zeros(6), solar=solar))
    assert np.isnan(df["solar_change_3h"].iloc[2])
    assert df["solar_change_3h"].iloc[3] == -6
    assert df["net_load_ramp_3h"].iloc[3] == 6  # solar drop raises net load


def test_price_sensitivity_slope():
    temp = np.linspace(70, 100, 50)
    df = synthetic(2.0 * temp - 100, temp=temp)
    s = A.price_sensitivity(df, "temp_f", bins=3)
    assert s.slope == pytest.approx(2.0)
    assert s.pearson == pytest.approx(1.0) and s.spearman == pytest.approx(1.0)
    assert s.binned["hours"].sum() == 50


def test_spike_episodes_groups_consecutive_hours():
    p = np.array([10.0, 150, 160, 10, 300, 10])
    e = A.spike_episodes(synthetic(p))
    assert len(e) == 2
    assert e.iloc[0]["peak_price"] == 300 and e.iloc[0]["hours"] == 1
    assert e.iloc[1]["hours"] == 2 and e.iloc[1]["avg_price"] == 155


def test_real_dataset_integrity():
    df = A.load_data()
    assert len(df) == 2208 and df.index.is_unique
    assert df[["rt_price", "demand_mw", "wind_mw", "solar_mw", "temp_f"]].notna().all().all()
    assert np.allclose(df["net_load_mw"], df["demand_mw"] - df["wind_mw"] - df["solar_mw"])
    assert df["date"].min() == pd.Timestamp("2025-06-01") and df["date"].max() == pd.Timestamp("2025-08-31")
    assert (df.groupby("date").size() == 24).all()  # no DST change in Jun-Aug


def test_daily_volatility_excludes_overnight_jump():
    p = np.r_[np.full(24, 10.0), np.full(24, 500.0)]  # flat days, big jump between them
    dv = A.daily_volatility(synthetic(p))
    assert (dv == 0).all()
