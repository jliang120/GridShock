# Learning GridShock

A study guide to the whole project: the market it models, the financial and statistical ideas it uses, the formulas behind every number, how the code fits together, what the data showed, what it cannot show, and how to talk about it in a Sales & Trading or commodities interview.

Every figure quoted here comes from this repository's code run on June–August 2025 data. Re-run `python analytics.py`, `python risk_model.py` and the dashboard to check them.

---

## Contents

1. [The project in one paragraph](#1-the-project-in-one-paragraph)
2. [Market primer: how ERCOT prices electricity](#2-market-primer-how-ercot-prices-electricity)
3. [Financial concepts](#3-financial-concepts)
4. [The data and its time conventions](#4-the-data-and-its-time-conventions)
5. [Formulas, one by one](#5-formulas-one-by-one)
6. [The spike-risk model](#6-the-spike-risk-model)
7. [The hedging simulator](#7-the-hedging-simulator)
8. [Code architecture](#8-code-architecture)
9. [Research findings](#9-research-findings)
10. [Limitations, and how to say them](#10-limitations-and-how-to-say-them)
11. [Twenty interview questions with answers](#11-twenty-interview-questions-with-answers)

---

## 1. The project in one paragraph

GridShock asks: **under what market conditions do Texas wholesale electricity prices spike, and how can a buyer manage that exposure?** It downloads official hourly data for summer 2025 and aligns it to a single UTC clock:
- ERCOT real-time and day-ahead prices at the Houston hub
- ERCOT-wide demand, wind and solar from the U.S. EIA
- Houston weather from Open-Meteo

On top of that dataset it measures when spikes happen and under which conditions. It fits an interpretable classifier that estimates spike risk from same-hour conditions, and runs a historical hedging simulation for a data center that buys power at the real-time price.

## 2. Market primer: how ERCOT prices electricity

**ERCOT** (Electric Reliability Council of Texas) runs the grid and wholesale market for most of Texas. Three features matter here.

1. **Energy-only market.** ERCOT has no separate capacity market that pays generators to be available. Generators recover fixed costs mainly through energy prices, including occasional very high prices during scarcity. The system-wide offer cap is $5,000/MWh. ERCOT also adds a scarcity adder (the Operating Reserve Demand Curve) when reserves run low. Scarcity pricing is therefore a designed feature, not a malfunction.
2. **Two markets.**
   - The **day-ahead market (DAM)** clears hourly prices the day before delivery. It is financially binding: a participant who buys DA and consumes less settles the difference at real-time prices.
   - The **real-time market (RTM)** clears every 5 minutes and settles in 15-minute intervals, reflecting actual conditions.
   - The **DA − RT spread** is what someone who locks in DA pays relative to floating at RT.
3. **Settlement points.** Prices are set at nodes and averaged into load zones and **hubs**. HB_HOUSTON is the Houston hub, a liquid reference price for trading. A real customer pays at its load zone or node; the difference from the hub is **basis**.

**Net load** = demand − wind − solar. Wind and solar have near-zero marginal cost and are dispatched first, so net load is what dispatchable plants (gas, coal, nuclear, storage) must serve. When net load approaches the available dispatchable capacity, the supply curve becomes very steep and prices jump.

**The evening ramp** (the "duck curve"). Solar output peaks around midday and falls to zero by about 20:00 in summer, while demand stays high into the evening because homes are still cooling and the heat persists. Net load therefore rises fast in the early evening. That ramp is when ERCOT's tightest hours now fall, and it is what this project measures.

## 3. Financial concepts

| Concept | Meaning here | Why a trader cares |
|---|---|---|
| **$/MWh** | Price of one megawatt-hour of energy. 1 MW consumed for 1 hour = 1 MWh. | Standard power price unit. |
| **Spike** | Hourly RT price ≥ a threshold (default $100/MWh, about 3× the mean). | Spikes drive P&L and risk for anyone short power at floating prices. |
| **Right-skewed distribution** | Mean ($34.09) > median ($27.37); 99th percentile $124.74; max $587.59. | Averages hide risk; tail hours matter disproportionately. |
| **Volatility of price changes** | Standard deviation of hour-over-hour *differences* in $/MWh. | Power prices can be zero or negative, so log returns (ln Pₜ/Pₜ₋₁) are undefined; differences are not. |
| **DA − RT spread / premium** | Average DA price minus RT price (+$2.89/MWh here). | A positive premium means fixing early cost more on average: the price of certainty. |
| **Fixed-price swap** | Pay fixed K, receive floating RT on a notional volume. Payoff to the buyer = volume × (RT − K). | The standard hedge for a floating-price buyer. |
| **Hedge ratio (h)** | Share of expected consumption that is hedged. | The main risk-management dial. |
| **Effective price** | Total cost ÷ MWh consumed. | One number to compare strategies. |
| **Cost-at-risk (CaR)** | A high percentile (here 95th) of the historical daily-cost distribution. | A buyer's version of VaR: a bad day you should budget for. |
| **Basis risk** | Hedge settles at the hub; the load pays its own node or zone price. | The hedge may not offset the actual bill. Ignored here (stated). |
| **Collateral / margin** | Cash posted as the hedge moves against you. | Liquidity risk, the reason firms do not simply hedge 100%. Ignored here (stated). |
| **Break-even hedge price** | The K at which hedging is cost-neutral over the period; with constant load it equals the mean RT price ($34.09). | Hedging "saves money" only in hindsight relative to the realized price; ex ante it is about variance. |

## 4. The data and its time conventions

| Series | Source | Raw form | In the dataset |
|---|---|---|---|
| RT price | ERCOT NP6-785-ER, annual archive | 15-min, hour-ending CPT, DST flag | Hourly mean, max and min of the four intervals |
| DA price | ERCOT NP4-180-ER | Hourly, hour-ending CPT | `da_price` |
| Demand, wind, solar | EIA-930 via API v2 (`ERCO`) | Hourly, UTC hour-ending, MWh | `demand_mw`, `wind_mw`, `solar_mw` |
| Weather | Open-Meteo archive (ERA5) | Instantaneous, UTC | `temp_f`, `rel_humidity_pct`, `wind_speed_mph` |

**The one rule:** every row is a **UTC hour-start** interval `[t, t+1h)`.

- **ERCOT hour-ending to UTC.** HE14 on 2025-07-01 CPT covers 13:00–14:00 CDT, which is 18:00–19:00 UTC, so its hour start is 18:00 UTC. Formally: local hour start = date + (HE − 1) h, then localize to America/Chicago and convert to UTC.
- **DST.** In November one local hour happens twice. ERCOT flags the second occurrence with `Repeated Hour Flag = Y`; the code maps N → daylight time and Y → standard time (tested). In March, HE03 does not exist and ERCOT skips it.
- **EIA.** The API's `period = 2025-06-01T06` means the hour *ending* at 06:00 UTC, so its hour start is 05:00 UTC. This was verified: the API and EIA's bulk CSV ("UTC Time at End of Hour") agree in all 2,208 hours.
- **Weather.** The instantaneous reading at the end of the hour is attached to the hour.
- **Physics as a check.** If timestamps were shifted, solar would appear at night. Validation confirms solar averages 0.8 MW overnight and peaks at 12:00 CPT, demand peaks at 16:00 and temperature at 14:00.

**Missing-data policy.** The output is reindexed to the full hourly grid. Prices are never interpolated. Gaps of up to 2 hours in fundamentals or weather would be linearly interpolated and flagged; none occurred.

## 5. Formulas, one by one

Notation: Pₜ is the hourly RT price, Lₜ demand, Wₜ wind, Sₜ solar, τ the spike threshold.

**Net load**
  NLₜ = Lₜ − Wₜ − Sₜ

**Hourly RT price from 15-minute settlement prices**
  Pₜ = ¼ Σᵢ₌₁⁴ pₜ,ᵢ

For a constant load this is exact: each interval carries load × 0.25 MWh, so cost = load × Σ 0.25·pᵢ = load × Pₜ.

**Spike indicator and frequencies**
  Yₜ = 1{Pₜ ≥ τ}
  Spike-hour rate = (1/N) Σ Yₜ
  Spike-day rate = share of days with at least one Yₜ = 1

**Share of cost in spike hours** (flat load)
  Σ Pₜ·Yₜ ÷ Σ Pₜ

**Price change and volatility**
  ΔPₜ = Pₜ − Pₜ₋₁ (in $/MWh)
  Rolling 24 h volatility = sample std of the last 24 ΔP values
  Within-day volatility = std of the 23 changes inside each market day

**Conditional spike frequency with a 95% Wilson interval.** With k spikes in n hours satisfying a condition, p̂ = k/n and z = 1.96:

  centre = (p̂ + z²/2n) / (1 + z²/n)
  half-width = z·√(p̂(1−p̂)/n + z²/4n²) / (1 + z²/n)

Wilson is used instead of p̂ ± z√(p̂(1−p̂)/n) because the simple interval collapses to zero width when k = 0 and goes below 0 for small k.

**Lift** = P(spike | condition) ÷ P(spike).

**Correlation.** Pearson measures linear co-movement. Spearman is Pearson computed on ranks, so it captures any monotonic relationship and is robust to extreme prices. Net load vs price: Spearman 0.80, Pearson 0.53. The gap shows how much a few extreme hours distort linear measures.

**OLS slope** (summary sensitivity): b = Cov(x, P) / Var(x). Reported as $/MWh per °F or per GW, but the binned table is the honest view because the relationship is convex.

**Evening-ramp features** (backward-looking, so no look-ahead)
  3 h net-load ramp = NLₜ − NLₜ₋₃
  3 h solar change = Sₜ − Sₜ₋₃

## 6. The spike-risk model

**Framing: contemporaneous risk estimation, not forecasting.** The features are the *actual* conditions in the same hour. The model answers "given these conditions, how often did prices spike?" A forecast would have to use *forecasts* of load, weather and renewables made in advance, and would perform worse. In an interview, say this first.

**Setup**
- **Label:** Yₜ = 1{Pₜ ≥ $100}.
- **Split:** chronological. Train June–July (1,464 hours, 37 spikes); test August (744 hours, 14 spikes). A random split would leak information because neighbouring hours are highly correlated.
- **Logistic regression:** P(Y=1 | x) = σ(β₀ + βᵀz), where σ(u) = 1/(1+e^−u) and z are features standardized on the *training* rows.
  - Features: temperature, net load, wind, solar, sin(2π·hour/24), cos(2π·hour/24).
  - Demand is left out because demand = net load + wind + solar *exactly*. Perfect collinearity makes the coefficients unidentifiable.
  - The cyclical encoding makes 23:00 and 00:00 neighbours.
- **Random forest:** 300 trees, max depth 4, minimum 15 samples per leaf, using all six raw features. It is deliberately shallow because there are only 37 training positives.
- **Class imbalance:** `class_weight="balanced"` weights each class by n / (2·n_class), so the rare spikes are not ignored.
- **Prior correction:** balanced weighting multiplies the model's odds by about n_neg/n_pos. To recover probabilities on the scale of real frequencies:

  logit(p_corrected) = logit(p) − ln(n_neg / n_pos)

  Ranking metrics (AUCs) are unchanged by this monotonic shift.
- **Naive baseline:** P(spike) = training spike rate for that hour of day. Any model must beat "it is 8 pm".

**Metrics** (TP, FP and FN are true positives, false positives and false negatives)
- Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R). These depend on the 0.5 cut-off.
- **ROC-AUC:** the probability that a random spike hour scores higher than a random normal hour. 0.5 means no skill.
- **PR-AUC (average precision):** area under the precision–recall curve. No skill equals the prevalence (0.019 in the test month). It is more informative than ROC-AUC when positives are rare.
- **Precision@k:** precision among the k highest-scored hours, with k = the number of actual spikes. Ties at the cut-off are shared proportionally, so the result does not depend on row order.
- **Brier score:** mean of (p − y)². It measures calibration and sharpness together; lower is better.
- **Day-block bootstrap CI:** resample whole days with replacement 1,000 times and recompute the AUCs. Whole days are resampled because spikes cluster within days, so resampling single hours would understate uncertainty.
- **Permutation importance:** shuffle one feature in the test set and measure the drop in PR-AUC. A large drop means the model relies on that feature.

**Results (August test month)**

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Precision@14 |
|---|---|---|---|
| Hour-of-day baseline | 0.879 (0.73–0.95) | 0.107 (0.03–0.22) | 0.129 |
| Logistic regression | 0.952 (0.92–0.98) | 0.313 (0.10–0.62) | 0.357 |
| Random forest | 0.964 (0.92–0.99) | 0.381 (0.11–0.85) | 0.429 |

**How to read it**
- **Ranking is real.** The forest's 14 top-scored hours held 6 of the 14 spikes; the baseline's held about 1.8.
- **Uncertainty is large.** With 14 positives, the PR-AUC interval for the forest runs from 0.11 to 0.85.
- **Calibration is weak.** Corrected logistic probabilities sum to 32.3 expected spikes against 14 observed. The Brier score (0.0175) is no better than the baseline's (0.0172). That is why the Risk Simulator leads with the empirical frequency among comparable hours, shown with its sample size.
- **Coefficients.** Solar has the largest (negative) logistic coefficient. Given net load, more solar mostly means "daytime", which is the less spiky part of the day. Do not read it as "solar prevents spikes".

**Out-of-distribution warnings.** The scenario tool flags inputs outside the observed range, inputs in the extreme 1% tails, physically implausible combinations (solar at night) and combinations with fewer than 20 comparable hours. A model fitted on one summer cannot say anything reliable about a 105 °F, 90 GW hour.

## 7. The hedging simulator

**Position.** A data center consumes a constant L MW every hour at the HB_HOUSTON RT price and fixes a share h at price K.

  Hourly cost Cₜ = L·[h·K + (1−h)·Pₜ]
  Equivalently: L·Pₜ − h·L·(Pₜ − K), i.e. floating purchase minus swap payoff.

**Metrics**
- Total cost = Σ Cₜ.
- Effective price = Σ Cₜ ÷ (L · hours).
- Daily cost D_d = Σ of Cₜ over hours in CPT market day d.
- Daily cost volatility = std(D_d).
- Worst day = max D_d.
- 95% daily CaR = 95th percentile of D_d.
- Savings = Total(h=0) − Total(h).
- Volatility reduction = 1 − std(D(h)) / std(D(0)).
- Break-even K* = mean(Pₜ) (constant load).

**Why everything is linear in h.** D_d(h) = h·(24·L·K) + (1−h)·D_d(0). The first term is the same every day, so:
- std(D(h)) = (1−h)·std(D(0)), which means volatility reduction = h exactly.
- Any percentile of D(h) is the same affine transform of the percentile of D(0).
- Total cost moves linearly from the unhedged total to L·K·hours.

This is a consequence of the assumptions (constant load, no basis), not a market finding. With a load that rises in hot hours, the trade-off would curve.

**Example (100 MW, June–August, K = $40, h = 60%)**
- Unhedged: $7.53M ($34.09/MWh), daily std $24,378, 95% CaR $129,880, worst day $173,783 (June 5).
- 60% hedged: $8.31M ($37.64/MWh), daily std $9,751 (−60%), 95% CaR $109,552.
- The hedge added $782,848 of cost because K = $40 was above the realized $34.09 mean. At K = $30 the same hedge would have saved $541,952.

The lesson: whether a hedge "saves money" depends on K relative to a price nobody knows when the hedge is placed. What a hedge reliably buys is lower variance.

## 8. Code architecture

```
fetch_data.py   download → standardize to UTC → validate → data/merged_data.csv
analytics.py    spike detection, volatility, sensitivity, conditional frequencies, ramps
risk_model.py   features, chronological split, LR / RF / baseline, metrics, scenario tool
hedging.py      procurement cost, CaR, hedge-ratio sensitivity
app.py          Streamlit router (st.navigation), top bar, data-load errors
ui.py           design system: tokens, CSS, Plotly styling, KPI/insight blocks, caches
views/*.py      one page each: overview, scarcity, events, risk, hedging
tests/          44 pytest tests
```

**Design principles**
- **Pure functions.** Analytics functions take a DataFrame and return a DataFrame, Series or dict, which makes them easy to unit-test against hand-computed answers.
- **Separation of concerns.** The UI never computes a statistic itself; it formats what `analytics`, `risk_model` and `hedging` return.
- **Caching.** The dataset is loaded once (`st.cache_data`) and models are trained once per threshold (`st.cache_resource`).
- **Secrets.** The EIA key is read from `.env` with python-dotenv. It is sent only as a request parameter and never printed, written to disk or committed. Request errors are re-raised without the URL.
- **Validation built into the pipeline.** Row count, uniqueness, hourly spacing, value ranges and the solar/demand/temperature timing checks run on every build.

**What the tests cover**
- Each formula against hand-calculated values: Wilson interval, rolling volatility, spike counts, hedging closed forms, prior correction, precision@k ties.
- Leakage guards: no train/test overlap, the baseline uses training rows only, no price-derived features.
- DST conversion on a synthetic November fall-back day.
- Every dashboard page at two thresholds, plus edge cases (0% and 100% hedge, a one-day period, extreme simulator inputs).

## 9. Research findings

All findings are associations from one summer at one hub.

1. **Spikes are rare but costly.** 51 hours (2.3%) on 21 of 92 days reached $100/MWh or more, and they made up 9.8% of a flat buyer's energy cost.
2. **Spikes are an evening phenomenon.** 88% of spike hours start between 17:00 and 22:59 CPT, a window covering 25% of hours. Average price peaks at 20:00, together with net load. Solar peaks at 12:00 and demand at 16:00.
3. **Net load is the key variable, and its effect is convex.** Spearman correlation with price is 0.80 for net load and 0.24 for temperature. Spike rate by net-load band:

   | Net load | Spike rate |
   |---|---|
   | 50–55 GW | 4% |
   | 60–65 GW | 27% |
   | 65–70 GW | 50% (n = 16) |

4. **Conditions compound.** Spike rate across all hours: 2.3%. Net load in the top decile: 15.4%. Evening hours with top-decile net load and bottom-quartile wind together: **31.6%** (18 of 57 hours; 95% CI 21–45%).
5. **The size of the evening ramp matters.** When the preceding 3-hour net-load rise was in the top third, the evening spike rate was 15.8%; in the bottom third, 2.2%. Across days the relationship is weaker (Spearman 0.26 between the largest ramp and the evening maximum price).
6. **Not every spike is explained by fundamentals.** The largest hour, $587.59 on June 5 HE13, happened at a 20th-percentile net load with a day-ahead price of $34.69. Outages or transmission constraints are plausible explanations but are not in the data.
7. **Negative prices were negligible at the hub this summer.** One negative hour (−$0.02) and two hours with a negative 15-minute interval, all on June 22 mid-morning.
8. **Day-ahead carried a premium.** DA averaged $2.89/MWh above RT.

## 10. Limitations, and how to say them

| Limitation | Consequence | How to say it in an interview |
|---|---|---|
| One summer, 51 spike hours on 21 days | Wide intervals; may not generalize to other seasons, years or a grid with more batteries | "The ranking signal is real but I'd want several years before trusting the probabilities." |
| ERCOT-wide fundamentals vs a Houston hub price | Local congestion is invisible | "Hub prices smooth over congestion; a node-level study would need ERCOT's nodal data." |
| Omitted drivers (outages, transmission, reserves, gas price) | Some spikes are unexplained | "June 5 is the clearest example: tight-system variables don't explain it." |
| Contemporaneous features | Not a forecast | "In production I'd replace actuals with ERCOT's load and renewable forecasts, and expect lower skill." |
| ERA5 reanalysis weather | Grid-cell average, not a station | "Good enough for diurnal and seasonal effects, not for microclimate." |
| Hourly averaging | Intra-hour spikes smoothed | "I keep the 15-minute high separately; the largest was $1,754.63." |
| Hedging assumptions | No basis, costs or collateral; flat load | "So the cost–risk trade-off is linear by construction. Real hedging decisions hinge on exactly those omitted items." |
| Associations only | No causal claims | "Net load is the best single indicator, but ramps, evening hours and low wind overlap heavily." |

## 11. Twenty interview questions with answers

**1. Walk me through the project in 60 seconds.**
I built a pipeline that pulls ERCOT Houston Hub real-time and day-ahead prices, EIA demand, wind and solar, and Houston weather, aligns them to UTC and validates them. With summer 2025 data I found that $100+ spikes are 2.3% of hours but 9.8% of a flat buyer's energy cost, and 88% of them occur from 17:00 to 23:00, when solar fades and net load peaks. I fit a logistic regression and a random forest on June–July and tested on August. They rank hours much better than an hour-of-day baseline (PR-AUC 0.31–0.38 vs 0.11), but their probabilities aren't well calibrated. Finally, a hedging simulator shows the cost-versus-variance trade-off for a data center at different hedge ratios.

**2. Why does ERCOT have such large price spikes?**
It's an energy-only market with a $5,000/MWh cap and a reserve-scarcity adder. Generators recover fixed costs partly through scarcity prices, so when net load approaches available dispatchable capacity, the steep top of the supply curve sets price.

**3. What is net load and why use it rather than demand?**
Demand minus wind and solar. Renewables have near-zero marginal cost and are dispatched first, so net load is what the price-setting units must cover. Here its rank correlation with price is 0.80, compared with 0.49 for demand.

**4. Why do spikes now happen in the evening instead of mid-afternoon?**
Solar shifts the tightest hour. At 16:00 demand peaks but solar is still large. By 19:00–21:00 solar has collapsed while demand is still high, so net load and price peak at 20:00.

**5. Why measure volatility with price differences instead of log returns?**
Power prices can be zero or negative; there was a −$0.02 hour in this dataset. Log returns are undefined there and explode near zero. Dollar differences are always defined and are in the units a trader thinks in.

**6. How did you handle time zones and daylight saving?**
I converted everything to UTC hour-start intervals. ERCOT reports hour-ending Central Prevailing Time with a flag for the repeated hour in November, and the code uses that flag to choose daylight or standard time. EIA reports UTC hour-ending, so I shifted it back an hour. I checked alignment with physics: solar is zero at night and peaks at noon.

**7. Your classes are very imbalanced. What did you do?**
Class-balanced weights during training. I evaluated with PR-AUC, precision@k and the confusion matrix rather than accuracy, because predicting "no spike" always would be 98% accurate. Since balanced weights inflate probabilities, I applied a prior correction, subtracting ln(n_neg/n_pos) from the log-odds.

**8. How did you avoid data leakage?**
A chronological split: train on June–July, test on August. The scaler sits inside the pipeline so it is fitted on training rows only. There are no price-derived or forward-looking features. The baseline uses training-period hour rates, and hyper-parameters were fixed before looking at August.

**9. Why is ROC-AUC 0.95 but precision only 7% at a 0.5 cut-off?**
ROC-AUC measures ranking, and with a 1.9% base rate even a few false positives per true positive keep precision low. At 0.5 on balanced scores the model flags about 200 hours to catch all 14 spikes. The right operating point depends on the cost of a missed spike against a false alarm. Precision@14 (0.36–0.43) better describes the useful signal.

**10. Is your model a price forecast?**
No. It uses same-hour actual conditions, so it estimates contemporaneous risk. A forecast would feed in day-ahead load, wind, solar and weather forecasts, whose errors would reduce skill.

**11. How would you turn this into a trading signal?**
- Replace actuals with forecasts available before the DAM closes.
- Target the DA − RT spread rather than the RT level, because that is what a virtual or DA/RT position earns.
- Add outages, reserve margins, gas prices and multi-year data.
- Evaluate with walk-forward validation and P&L after transaction costs.

**12. What does the DA − RT spread of +$2.89/MWh mean?**
On average, buying day-ahead cost $2.89/MWh more than buying in real time this summer, a premium for certainty. But the average hides the tail: on spike hours RT can exceed DA by hundreds of dollars, as on June 5, when DA was $34.69 and RT $587.59.

**13. Explain the hedge in the simulator.**
The buyer floats at RT and enters a fixed-price swap on a share h of the load. The swap pays h·L·(RT − K), so the net cost is L·[h·K + (1−h)·RT]. At 100 MW, a 60% hedge at $40 cut daily cost volatility by 60% and 95% cost-at-risk from $129,880 to $109,552. It also cost $782,848 more than staying unhedged, because the realized average price was $34.09.

**14. So was hedging a bad decision?**
Not necessarily. It looks bad only against a realized price that wasn't known when the hedge was placed. The hedge's job is to reduce variance and tail cost. At K = $30 the same hedge would have saved $541,952. You judge a hedge on the risk it removed at a fair ex-ante price, not on hindsight P&L.

**15. Why is the cost–risk trade-off a straight line?**
With constant load and no basis risk, the hedged leg is a fixed daily cost. Daily cost becomes an affine function of the unhedged cost with slope (1−h), so standard deviation and every percentile scale by (1−h). A load that rises in hot hours, basis risk or collateral costs would curve it.

**16. What is basis risk and how would it change your results?**
The hedge settles at HB_HOUSTON, but a real facility pays its own load zone or node price. When local congestion makes the node spike more than the hub, the hedge under-covers. Including it would add an unhedgeable component and lower the achievable volatility reduction.

**17. What surprised you in the data?**
- The largest spike, $587.59 at 13:00 on June 5, happened at below-average net load, so it isn't explained by the fundamentals I had.
- Temperature is a weaker indicator than I expected: the hottest hours are mid-afternoon, while solar is still producing.

**18. How confident are you in "31.6% spike rate when evening, high net load and low wind"?**
Moderately. It is 18 of 57 hours, with a Wilson 95% interval of 21–45%. The conditions overlap and were chosen using quantiles of the same data, so it is a descriptive frequency, not an out-of-sample probability.

**19. Why Wilson intervals and day-block bootstrap?**
Wilson behaves well for small counts and rates near 0, where the textbook ±1.96·SE interval breaks down. Day-block bootstrap respects clustering: spikes come in multi-hour episodes, so resampling individual hours would treat dependent hours as independent and understate uncertainty.

**20. With more time, what would you add?**
- Multiple years and seasons.
- ERCOT's own load and renewable forecasts, to make it a true forecast.
- Outage and reserve data.
- Load-zone and nodal prices for basis.
- A temperature-dependent load profile in the hedging simulator.
- Options-style hedges (caps) to compare with swaps.
- Transaction and collateral costs.
