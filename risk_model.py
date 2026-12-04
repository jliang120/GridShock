"""
GridShock price-spike risk model.

WHAT THIS IS - contemporaneous risk estimation
    "Given that temperature, demand, wind, solar and hour of day ARE x, how often has the
    HB_HOUSTON real-time price been >= $100/MWh in comparable hours?" All features are
    same-hour actual values. This is a conditional-risk description of the 2025 summer.

WHAT THIS IS NOT - forward-looking price forecasting
    Nothing here uses only information available before the hour. To forecast, the
    inputs would themselves be forecasts (load, weather and renewable forecasts) with
    their own errors, and performance would be lower than reported here.

Design
    - Label: hourly RT price >= threshold (default $100/MWh).
    - Chronological split: train Jun-Jul 2025, test Aug 2025 (no shuffling).
    - No leakage: scaler/model fitted on training rows only; no price-derived features;
      the naive baseline's hour-of-day rates come from training rows only.
    - Class imbalance: class_weight="balanced" (LR) / "balanced_subsample" (RF).
    - Logistic regression uses net load, wind, solar (+ temp, hour); demand is excluded
      from LR only because demand = net_load + wind + solar exactly (perfect collinearity
      makes coefficients unidentifiable). The random forest receives all six features.
    - Metrics: precision/recall/F1 at p=0.5, ROC-AUC, PR-AUC (average precision), confusion
      matrix, day-block bootstrap intervals for the AUCs. With ~14 positive test hours
      these are noisy; intervals are reported to make that explicit.
    - If positives are too scarce, fall back to empirical conditional probabilities
      (always reported alongside via `empirical_conditional_risk`).

Run `python risk_model.py` to train, evaluate and print the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import analytics as A

THRESHOLD = A.DEFAULT_SPIKE_THRESHOLD
TEST_START = pd.Timestamp("2025-08-01")  # market day (CPT); everything before is training
MIN_TRAIN_POSITIVES = 30
MIN_TEST_POSITIVES = 10
RANDOM_STATE = 42

RAW_INPUTS = ["temp_f", "demand_mw", "wind_mw", "solar_mw", "hour"]
LR_FEATURES = ["temp_f", "net_load_mw", "wind_mw", "solar_mw", "hour_sin", "hour_cos"]
RF_FEATURES = ["temp_f", "demand_mw", "wind_mw", "solar_mw", "net_load_mw", "hour"]
FEATURE_LABELS = {
    "temp_f": "Temperature (°F)", "demand_mw": "Demand (MW)", "wind_mw": "Wind (MW)",
    "solar_mw": "Solar (MW)", "net_load_mw": "Net load (MW)", "hour": "Hour of day",
    "hour_sin": "Hour of day (sin)", "hour_cos": "Hour of day (cos)",
}


# --------------------------------------------------------------------------- features
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model features from same-hour inputs. Hour is encoded cyclically for LR."""
    X = pd.DataFrame(index=df.index)
    X["temp_f"] = df["temp_f"]
    X["demand_mw"] = df["demand_mw"]
    X["wind_mw"] = df["wind_mw"]
    X["solar_mw"] = df["solar_mw"]
    X["net_load_mw"] = df["demand_mw"] - df["wind_mw"] - df["solar_mw"]
    X["hour"] = df["hour"]
    X["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return X


def chronological_split(df: pd.DataFrame, test_start: pd.Timestamp = TEST_START):
    train = df["date"] < test_start
    return df[train], df[~train]


# --------------------------------------------------------------------------- models
def make_logistic() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000)),
    ])


def make_forest() -> RandomForestClassifier:
    # Shallow trees + large leaves: deliberately simple given ~50 positive hours.
    return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=15,
                                  class_weight="balanced_subsample",
                                  random_state=RANDOM_STATE, n_jobs=-1)


class HourOfDayBaseline:
    """Naive baseline: P(spike) = training spike rate for that local hour of day."""

    def fit(self, hours: pd.Series, y: pd.Series):
        self.rates_ = y.groupby(hours).mean().reindex(range(24), fill_value=0.0)
        self.prevalence_ = float(y.mean())
        return self

    def predict_proba(self, hours: pd.Series) -> np.ndarray:
        return self.rates_.reindex(hours).to_numpy()

    def predict(self, hours: pd.Series) -> np.ndarray:
        # Flag hours whose historical spike rate exceeds the overall training prevalence.
        return (self.predict_proba(hours) > self.prevalence_).astype(int)


# --------------------------------------------------------------------------- calibration
def prior_correct(proba: np.ndarray, n_pos: int, n_neg: int) -> np.ndarray:
    """Undo class_weight='balanced' inflation of probabilities.

    Balanced weighting multiplies the odds by roughly n_neg / n_pos, so the corrected
    log-odds are logit(p) - log(n_neg / n_pos). Ranking metrics are unaffected; this only
    restores probabilities on the scale of observed frequencies.
    """
    p = np.clip(np.asarray(proba, dtype=float), 1e-9, 1 - 1e-9)
    logit = np.log(p / (1 - p)) - np.log(n_neg / n_pos)
    return 1 / (1 + np.exp(-logit))


# --------------------------------------------------------------------------- evaluation
def classification_metrics(y: np.ndarray, proba: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y).astype(int)
    out = {
        "positives": int(y.sum()), "negatives": int((1 - y).sum()),
        "flagged": int(np.asarray(pred).sum()),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]),
        "roc_auc": np.nan, "pr_auc": np.nan, "precision_at_k": np.nan,
        "pr_auc_no_skill": float(y.mean()),
    }
    if 0 < y.sum() < len(y):
        out["roc_auc"] = roc_auc_score(y, proba)
        out["pr_auc"] = average_precision_score(y, proba)
        out["precision_at_k"] = precision_at_k(y, proba, int(y.sum()))
    return out


def block_bootstrap_auc(y: pd.Series, proba: np.ndarray, days: pd.Series,
                        n_boot: int = 1000, seed: int = RANDOM_STATE) -> dict:
    """95% intervals for ROC-AUC / PR-AUC by resampling whole market days (spikes cluster)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    _, day_codes = np.unique(np.asarray(days), return_inverse=True)
    day_rows = [np.flatnonzero(day_codes == d) for d in range(day_codes.max() + 1)]
    roc, pr = [], []
    for _ in range(n_boot):
        idx = np.concatenate([day_rows[i] for i in rng.integers(0, len(day_rows), len(day_rows))])
        ys, ps = y[idx], proba[idx]
        if 0 < ys.sum() < len(ys):
            roc.append(roc_auc_score(ys, ps))
            pr.append(average_precision_score(ys, ps))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (np.nan, np.nan)
    return {"roc_auc_ci": q(roc), "pr_auc_ci": q(pr), "valid_resamples": len(roc)}


def precision_at_k(y: np.ndarray, proba: np.ndarray, k: int) -> float:
    """Precision among the k highest-scored hours, with ties at the cut-off shared
    proportionally (the expectation under random tie-breaking), so the result does not
    depend on row order. Matters for the hour-of-day baseline, whose scores tie heavily."""
    y, p = np.asarray(y).astype(float), np.asarray(proba, dtype=float)
    if k <= 0:
        return np.nan
    kth = np.sort(p)[::-1][k - 1]
    above, tied = p > kth, p == kth
    need = k - above.sum()
    return float((y[above].sum() + need * y[tied].mean()) / k)


@dataclass
class ModelReport:
    threshold: float
    n_train: int
    n_test: int
    train_positives: int
    test_positives: int
    sufficient_for_models: bool
    metrics: dict = field(default_factory=dict)       # model name -> metrics dict
    bootstrap: dict = field(default_factory=dict)     # model name -> CIs
    lr_coefficients: pd.DataFrame | None = None
    rf_importance: pd.DataFrame | None = None
    test_predictions: pd.DataFrame | None = None
    calibration: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def evaluate_models(df: pd.DataFrame, threshold: float = THRESHOLD) -> ModelReport:
    X = build_features(df)
    y = A.flag_spikes(df, threshold).astype(int)
    train_df, test_df = chronological_split(df)
    Xtr, Xte = X.loc[train_df.index], X.loc[test_df.index]
    ytr, yte = y.loc[train_df.index], y.loc[test_df.index]

    rep = ModelReport(threshold, len(Xtr), len(Xte), int(ytr.sum()), int(yte.sum()),
                      sufficient_for_models=bool(ytr.sum() >= MIN_TRAIN_POSITIVES
                                                 and yte.sum() >= MIN_TEST_POSITIVES))
    preds = pd.DataFrame({"y": yte, "hour_ending_cpt": test_df["hour_ending_cpt"],
                          "rt_price": test_df["rt_price"]})

    base = HourOfDayBaseline().fit(train_df["hour"], ytr)
    preds["baseline"] = base.predict_proba(test_df["hour"])
    rep.metrics["Hour-of-day baseline"] = classification_metrics(
        yte, preds["baseline"], base.predict(test_df["hour"]))

    if ytr.sum() < 5 or yte.sum() < 1:
        rep.notes.append("Too few spikes to fit or evaluate a classifier; "
                         "use empirical_conditional_risk() instead.")
        rep.test_predictions = preds
        return rep

    lr = make_logistic().fit(Xtr[LR_FEATURES], ytr)
    preds["logistic"] = lr.predict_proba(Xte[LR_FEATURES])[:, 1]
    rep.metrics["Logistic regression"] = classification_metrics(
        yte, preds["logistic"], (preds["logistic"] >= 0.5).astype(int))
    # Calibration check: prior-corrected probabilities vs observed spike count in test
    preds["logistic_calibrated"] = prior_correct(preds["logistic"], int(ytr.sum()), int((1 - ytr).sum()))
    rep.calibration = {
        "expected_spikes_calibrated": float(preds["logistic_calibrated"].sum()),
        "expected_spikes_uncorrected": float(preds["logistic"].sum()),
        "expected_spikes_baseline": float(preds["baseline"].sum()),
        "observed_spikes": int(yte.sum()),
        "brier_calibrated": float(np.mean((preds["logistic_calibrated"] - yte) ** 2)),
        "brier_baseline": float(np.mean((preds["baseline"] - yte) ** 2)),
        "brier_prevalence": float(np.mean((ytr.mean() - yte) ** 2)),
    }
    coefs = lr.named_steps["lr"].coef_[0]
    rep.lr_coefficients = pd.DataFrame({
        "feature": [FEATURE_LABELS[f] for f in LR_FEATURES],
        "std_coef": coefs,
        "odds_ratio_per_1sd": np.exp(coefs),
        "train_sd": lr.named_steps["scale"].scale_,
    }).sort_values("std_coef", key=np.abs, ascending=False).reset_index(drop=True)

    if rep.sufficient_for_models:
        rf = make_forest().fit(Xtr[RF_FEATURES], ytr)
        preds["forest"] = rf.predict_proba(Xte[RF_FEATURES])[:, 1]
        rep.metrics["Random forest"] = classification_metrics(
            yte, preds["forest"], (preds["forest"] >= 0.5).astype(int))
        pi = permutation_importance(rf, Xte[RF_FEATURES], yte, scoring="average_precision",
                                    n_repeats=20, random_state=RANDOM_STATE)
        rep.rf_importance = pd.DataFrame({
            "feature": [FEATURE_LABELS[f] for f in RF_FEATURES],
            "pr_auc_drop_mean": pi.importances_mean, "pr_auc_drop_std": pi.importances_std,
            "impurity_importance": rf.feature_importances_,
        }).sort_values("pr_auc_drop_mean", ascending=False).reset_index(drop=True)
    else:
        rep.notes.append(f"Random forest skipped: needs >= {MIN_TRAIN_POSITIVES} train and "
                         f">= {MIN_TEST_POSITIVES} test positives.")

    col = {"Hour-of-day baseline": "baseline", "Logistic regression": "logistic", "Random forest": "forest"}
    for name in rep.metrics:
        rep.bootstrap[name] = block_bootstrap_auc(yte, preds[col[name]].to_numpy(), test_df["date"])
    rep.test_predictions = preds
    return rep


# --------------------------------------------------------------------------- scenarios
@dataclass
class ScenarioModel:
    """Models refitted on the full sample for scenario estimation (evaluation uses the split)."""
    threshold: float
    lr: Pipeline | None
    rf: RandomForestClassifier | None
    reference: pd.DataFrame   # features + label of every historical hour
    ranges: pd.DataFrame      # min / p01 / p99 / max per raw input
    n_pos: int
    n_neg: int


def fit_scenario_model(df: pd.DataFrame, threshold: float = THRESHOLD) -> ScenarioModel:
    X = build_features(df)
    y = A.flag_spikes(df, threshold).astype(int)
    lr = make_logistic().fit(X[LR_FEATURES], y) if y.sum() >= 10 else None
    rf = make_forest().fit(X[RF_FEATURES], y) if y.sum() >= MIN_TRAIN_POSITIVES else None
    ref = X.copy()
    ref["spike"] = y
    ref["rt_price"] = df["rt_price"]
    ref["hour_ending_cpt"] = df["hour_ending_cpt"]
    cols = ["temp_f", "demand_mw", "wind_mw", "solar_mw", "net_load_mw"]
    ranges = pd.DataFrame({"min": X[cols].min(), "p01": X[cols].quantile(0.01),
                           "p99": X[cols].quantile(0.99), "max": X[cols].max()})
    return ScenarioModel(threshold, lr, rf, ref, ranges, int(y.sum()), int((1 - y).sum()))


def ood_warnings(model: ScenarioModel, scenario: dict) -> list[str]:
    """Flag inputs outside (or in the tails of) the June-August 2025 training distribution."""
    msgs = []
    for col, r in model.ranges.iterrows():
        v = scenario[col]
        label = FEATURE_LABELS[col]
        if v < r["min"] or v > r["max"]:
            msgs.append(f"{label} = {v:,.0f} is outside the observed range "
                        f"[{r['min']:,.0f}, {r['max']:,.0f}]: the model is extrapolating.")
        elif v < r["p01"] or v > r["p99"]:
            msgs.append(f"{label} = {v:,.0f} is in the extreme 1% tail of observed values: "
                        "estimates rest on very few similar hours.")
    h = scenario["hour"]
    if (h >= 21 or h <= 5) and scenario["solar_mw"] > 500:
        msgs.append("Solar > 500 MW at night is physically implausible for ERCOT.")
    # Joint plausibility: are there real hours resembling this combination?
    if scenario["comparable_n"] < 20:
        msgs.append(f"Only {scenario['comparable_n']} historical hours resemble this combination "
                    "(net load ±3 GW, hour ±1, temp ±4 °F): the combination is rare in the sample.")
    return msgs


def comparable_hours(model: ScenarioModel, net_load_mw: float, hour: int, temp_f: float,
                     nl_band: float = 3_000, hour_band: int = 1, temp_band: float = 4) -> pd.DataFrame:
    ref = model.reference
    dh = (ref["hour"] - hour).abs()
    dh = np.minimum(dh, 24 - dh)
    mask = ((ref["net_load_mw"] - net_load_mw).abs() <= nl_band) & (dh <= hour_band) & \
           ((ref["temp_f"] - temp_f).abs() <= temp_band)
    return ref[mask]


def estimate_spike_risk(model: ScenarioModel, temp_f: float, demand_mw: float,
                        wind_mw: float, solar_mw: float, hour: int) -> dict:
    """Contemporaneous spike-risk estimate for one hypothetical hour.

    Returns model probabilities, the empirical frequency among comparable historical
    hours (with sample size and Wilson interval), and out-of-distribution warnings.
    """
    row = pd.DataFrame([{"temp_f": temp_f, "demand_mw": demand_mw, "wind_mw": wind_mw,
                         "solar_mw": solar_mw, "hour": hour}])
    row["date"] = pd.Timestamp("2025-01-01")
    X = build_features(row)
    comp = comparable_hours(model, float(X["net_load_mw"].iloc[0]), hour, temp_f)
    k, n = int(comp["spike"].sum()), len(comp)
    scen = {**row.iloc[0].to_dict(), "net_load_mw": float(X["net_load_mw"].iloc[0]), "comparable_n": n}
    return {
        "net_load_mw": scen["net_load_mw"],
        # Calibrated probability (prior-corrected logistic regression)
        "logistic_prob": float(prior_correct(model.lr.predict_proba(X[LR_FEATURES])[:, 1],
                                             model.n_pos, model.n_neg)[0]) if model.lr else np.nan,
        # Class-balanced score: use for ranking/relative risk only, not as a frequency
        "forest_score": float(model.rf.predict_proba(X[RF_FEATURES])[0, 1]) if model.rf else np.nan,
        "empirical_rate": k / n if n else np.nan,
        "empirical_spikes": k,
        "empirical_n": n,
        "empirical_ci": A.wilson_interval(k, n),
        "comparable": comp.sort_values("rt_price", ascending=False),
        "warnings": ood_warnings(model, scen),
    }


def empirical_conditional_risk(df: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Spike frequency by net-load band x evening/non-evening, with n and 95% Wilson CI."""
    s = A.flag_spikes(df, threshold)
    nl = pd.cut(df["net_load_mw"] / 1e3, [-np.inf, 40, 45, 50, 55, 60, np.inf], right=False,
                labels=["<40", "40-45", "45-50", "50-55", "55-60", ">=60"])  # [left, right) bins
    period = np.where(df["hour"].isin(A.EVENING_HOURS), "Evening 17:00-22:59", "Other hours")
    g = pd.DataFrame({"spike": s, "nl": nl, "period": period}).groupby(["period", "nl"], observed=True)["spike"]
    out = pd.DataFrame({"hours": g.size(), "spikes": g.sum()})
    out["spike_rate"] = out["spikes"] / out["hours"]
    ci = [A.wilson_interval(int(k), int(n)) for k, n in zip(out["spikes"], out["hours"])]
    out["ci_low"], out["ci_high"] = zip(*ci)
    out.index.names = ["period", "net_load_gw"]
    return out


# --------------------------------------------------------------------------- report
def print_report(rep: ModelReport) -> None:
    print("=" * 78)
    print(f"SPIKE RISK MODEL  (label: hourly RT >= ${rep.threshold:,.0f}/MWh)")
    print("Contemporaneous risk estimation - NOT a forward-looking price forecast")
    print("=" * 78)
    print(f"Train Jun-Jul: {rep.n_train} hours, {rep.train_positives} spikes "
          f"({rep.train_positives / rep.n_train:.1%})")
    print(f"Test  Aug    : {rep.n_test} hours, {rep.test_positives} spikes "
          f"({rep.test_positives / rep.n_test:.1%})")
    for n in rep.notes:
        print("NOTE:", n)
    rows = []
    for name, m in rep.metrics.items():
        b = rep.bootstrap.get(name, {})
        rows.append({"model": name, "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "roc_auc": m["roc_auc"],
                     "roc_ci": "[{:.2f}, {:.2f}]".format(*b.get("roc_auc_ci", (np.nan, np.nan))),
                     "pr_auc": m["pr_auc"],
                     "pr_ci": "[{:.2f}, {:.2f}]".format(*b.get("pr_auc_ci", (np.nan, np.nan))),
                     "prec@k": m["precision_at_k"],
                     "flagged": m["flagged"]})
    print(f"\nTest-set metrics (PR-AUC no-skill level = prevalence "
          f"{rep.test_positives / rep.n_test:.3f}); 95% CIs: day-block bootstrap")
    print(pd.DataFrame(rows).set_index("model").to_string(float_format="{:.3f}".format))
    for name, m in rep.metrics.items():
        tn, fp, fn, tp = m["confusion"].ravel()
        print(f"  {name:<22} confusion  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    if rep.calibration:
        print("\nCalibration on test (August)")
        for k, v in rep.calibration.items():
            print(f"  {k:<28} {v:.4f}" if isinstance(v, float) else f"  {k:<28} {v}")
    if rep.lr_coefficients is not None:
        print("\nLogistic regression standardized coefficients")
        print(rep.lr_coefficients.to_string(float_format="{:.3f}".format))
    if rep.rf_importance is not None:
        print("\nRandom forest permutation importance (test PR-AUC drop)")
        print(rep.rf_importance.to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    df = A.load_data()
    rep = evaluate_models(df)
    print_report(rep)
    print("\nEmpirical conditional spike risk (full sample)")
    print(empirical_conditional_risk(df).to_string(float_format="{:.3f}".format))
    sm = fit_scenario_model(df)
    print("\nScenario: 92 °F, 76 GW demand, 5 GW wind, 6 GW solar, hour 19 (HE20)")
    r = estimate_spike_risk(sm, 92, 76_000, 5_000, 6_000, 19)
    print({k: v for k, v in r.items() if k != "comparable"})
    print("\nScenario: 105 °F, 90 GW demand, 2 GW wind, 0 GW solar, hour 20 (stress test)")
    r = estimate_spike_risk(sm, 105, 90_000, 2_000, 0, 20)
    print({k: v for k, v in r.items() if k != "comparable"})
