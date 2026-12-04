import numpy as np
import pandas as pd
import pytest

import analytics as A
import fetch_data as F
import hedging as H
import risk_model as R
from tests.test_analytics import synthetic


# --------------------------------------------------------------------------- hedging
@pytest.fixture
def two_days():
    p = np.r_[np.full(24, 30.0), np.full(24, 30.0)]
    p[44] = 1030.0  # one 1,000 $/MWh shock on day 2
    return synthetic(p)


def test_unhedged_and_fully_hedged_totals(two_days):
    L = 10
    u = H.cost_metrics(two_days, L, 0.0, 50)
    f = H.cost_metrics(two_days, L, 1.0, 50)
    assert u["total_cost"] == pytest.approx(L * two_days["rt_price"].sum())
    assert f["total_cost"] == pytest.approx(L * 50 * 48)
    assert f["effective_price"] == pytest.approx(50)
    assert u["effective_price"] == pytest.approx(two_days["rt_price"].mean())
    assert f["daily_cost_std"] == pytest.approx(0)


def test_partial_hedge_is_linear(two_days):
    L, K, h = 25, 40, 0.6
    u, f, p = (H.cost_metrics(two_days, L, r, K) for r in (0, 1, h))
    assert p["total_cost"] == pytest.approx((1 - h) * u["total_cost"] + h * f["total_cost"])
    assert p["daily_cost_std"] == pytest.approx((1 - h) * u["daily_cost_std"])


def test_daily_metrics(two_days):
    L = 1
    m = H.cost_metrics(two_days, L, 0.0, 0)
    day1, day2 = 24 * 30, 23 * 30 + 1030
    assert m["worst_daily_cost"] == day2 and m["worst_day"] == pd.Timestamp("2025-06-02")
    assert m["daily_cost_std"] == pytest.approx(np.std([day1, day2], ddof=1))
    assert m["car_95"] == pytest.approx(np.quantile([day1, day2], 0.95))


def test_breakeven_price_gives_zero_savings(two_days):
    K = H.breakeven_hedge_price(two_days)
    t = H.compare_strategies(two_days, 10, 0.5, K)
    assert abs(t.loc["Fully hedged", "savings_vs_unhedged"]) < 1e-6
    assert t.loc["Fully hedged", "vol_reduction"] == pytest.approx(1.0)
    assert t.loc["Partially hedged (50%)", "vol_reduction"] == pytest.approx(0.5)


def test_sensitivity_grid(two_days):
    s = H.hedge_ratio_sensitivity(two_days, 10, 45)
    assert len(s) == 21 and s["hedge_ratio"].iloc[0] == 0 and s["hedge_ratio"].iloc[-1] == 1
    assert s["savings_vs_unhedged"].iloc[0] == 0
    assert np.all(np.diff(s["daily_cost_std"]) <= 1e-9)


def test_invalid_inputs(two_days):
    with pytest.raises(ValueError):
        H.hourly_costs(two_days, 10, 1.5, 50)
    with pytest.raises(ValueError):
        H.hourly_costs(two_days, -1, 0.5, 50)
    with pytest.raises(ValueError):
        H.select_period(two_days, "2030-01-01", "2030-01-02")


def test_negative_prices_handled():
    df = synthetic(np.array([-20.0] * 24))
    m = H.cost_metrics(df, 10, 0.0, 30)
    assert m["total_cost"] == pytest.approx(-20 * 10 * 24)  # paid to consume


# --------------------------------------------------------------------------- model
def test_prior_correction_inverts_balanced_odds():
    # balanced weights multiply odds by n_neg/n_pos; correction divides it back out
    p = np.array([0.5])
    out = R.prior_correct(p, n_pos=10, n_neg=90)
    assert out[0] == pytest.approx(0.1)


def test_chronological_split_has_no_overlap():
    df = A.load_data()
    tr, te = R.chronological_split(df)
    assert tr.index.max() < te.index.min()
    assert tr["date"].max() < R.TEST_START <= te["date"].min()


def test_hour_baseline_uses_training_rates_only():
    hours = pd.Series([19, 19, 3, 3])
    y = pd.Series([1, 0, 0, 0])
    b = R.HourOfDayBaseline().fit(hours, y)
    assert b.predict_proba(pd.Series([19, 3, 12])).tolist() == [0.5, 0.0, 0.0]


def test_features_exclude_price():
    df = A.load_data()
    X = R.build_features(df)
    assert not any("price" in c for c in X.columns)
    assert set(R.LR_FEATURES) <= set(X.columns) and set(R.RF_FEATURES) <= set(X.columns)


def test_ood_warning_for_extrapolation():
    df = A.load_data()
    sm = R.fit_scenario_model(df)
    r = R.estimate_spike_risk(sm, 110, 95_000, 1_000, 0, 20)
    assert any("outside the observed range" in w for w in r["warnings"])
    r2 = R.estimate_spike_risk(sm, 80, 55_000, 15_000, 10_000, 8)
    assert not any("outside" in w for w in r2["warnings"])
    assert r2["empirical_n"] > 20 and 0 <= r2["logistic_prob"] <= 1


# --------------------------------------------------------------------------- timestamps
def test_cpt_conversion_handles_dst_fall_back():
    # 2025-11-02: HE02 occurs twice; second occurrence flagged 'Y'
    local = pd.Series(pd.to_datetime(["2025-11-02 00:00", "2025-11-02 01:00",
                                      "2025-11-02 01:00", "2025-11-02 02:00"]))
    flag = pd.Series(["N", "N", "Y", "N"])
    utc = F.cpt_hour_start_to_utc(local, flag)
    assert list(utc.dt.strftime("%H:%M")) == ["05:00", "06:00", "07:00", "08:00"]


def test_cpt_conversion_summer_offset():
    local = pd.Series(pd.to_datetime(["2025-07-01 00:00"]))
    utc = F.cpt_hour_start_to_utc(local, pd.Series(["N"]))
    assert utc.iloc[0] == pd.Timestamp("2025-07-01 05:00", tz="UTC")  # CDT = UTC-5


def test_market_grid_covers_cpt_days():
    g = F.market_hour_grid()
    assert len(g) == 92 * 24
    assert g[0] == pd.Timestamp("2025-06-01 05:00", tz="UTC")
    assert g[-1] == pd.Timestamp("2025-09-01 04:00", tz="UTC")


def test_precision_at_k_tie_invariant():
    y = np.array([1, 0, 0, 1, 0, 0])
    p = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])  # k=2: one clear hit + 1 slot among 4 ties (1 hit)
    assert R.precision_at_k(y, p, 2) == pytest.approx((1 + 1 * 0.25) / 2)
    assert R.precision_at_k(y[::-1], p[::-1], 2) == R.precision_at_k(y, p, 2)
