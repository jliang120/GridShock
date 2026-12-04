# GridShock

**Electricity market intelligence and price-spike risk analysis for ERCOT (Texas).**

GridShock studies when the ERCOT Houston Hub real-time price spikes, what system conditions accompany those spikes, and how much a buyer's cost and cost risk change when part of the exposure is hedged. It combines official ERCOT, EIA and Open-Meteo data into a validated hourly dataset, an analytics engine, an interpretable spike-risk model, and a hedging simulator. A five-page Streamlit dashboard presents the results.

Study period: **June 1 – August 31, 2025** (92 ERCOT market days, 2,208 hours).

For a full explanation of the market, formulas, code and findings, see [LEARN.md](LEARN.md).

---

## Motivation

ERCOT is an energy-only market with a price cap of $5,000/MWh. Most hours clear cheaply, and a small number of scarcity hours carry a large share of cost and risk. In this sample, the 2.3% of hours priced at or above $100/MWh made up **9.8%** of a flat buyer's energy cost. Growing solar has also moved the tightest hours from mid-afternoon to the early evening. At that point solar output falls away while demand is still high, so the load left for other generation (net load) climbs steeply. Traders, retailers and large consumers need to know when and why the market tightens, and what managing that exposure costs.

## Research questions

1. Under what market conditions do Houston Hub real-time prices spike?
2. How is the evening decline in solar output related to net-load ramps and price spikes?
3. How well can same-hour fundamentals separate spike hours from normal hours, compared with a naive baseline?
4. For a buyer with constant load, what is the historical trade-off between procurement cost and cost risk as the hedge ratio changes?

## Features

The dashboard is a light-mode research interface with five tools that share one top bar. The bar holds the GridShock wordmark, the page links and a spike-threshold control ($50–$300/MWh, default $100) that applies to every page. A context line beneath it states the market, price definition, period, active threshold and data sources. Each page has one dominant chart, secondary charts in a grid, and short research notes computed from the data.

| Page (URL) | Role | What it shows |
|---|---|---|
| **Market Overview** (`/`) | Market monitor | KPI strip; RT vs DA price with spike markers and 1W/2W/1M range buttons; demand, net load, wind and solar; average daily profile; daily mean vs max; distribution statistics; period filter |
| **Scarcity Intelligence** (`/scarcity`) | Research workbench | Date × hour price heatmap with spike hours outlined; spike frequency by hour and by day; price vs net load; evening-ramp and solar-decline analysis; conditional spike frequencies with 95% Wilson intervals; temperature; negative prices; correlation matrix |
| **Event Explorer** (`/events`) | Event tape | Selectable list of spike episodes. For the selected episode: 15-minute, hourly and DA prices, system conditions and weather from 24 hours before to 12 hours after the peak, with percentile context and a written interpretation |
| **Risk Simulator** (`/risk`) | Scenario tool | Inputs for one hour's conditions; empirical spike frequency among comparable historical hours (with n and CI); calibrated logistic probability; random-forest score; out-of-distribution warnings; full model evaluation |
| **Hedging Desk** (`/hedging`) | Procurement desk | Data-center position (load, hedge ratio, fixed price, period); cumulative cost of unhedged, partial and full hedges; daily cost against the 95% cost-at-risk line; strategy table; hedge-ratio sensitivity from 0% to 100% |

`/overview` redirects to `/`.

## Architecture

```
fetch_data.py   download -> standardize to UTC -> validate -> data/merged_data.csv
analytics.py    spike detection, volatility, sensitivity, conditional frequencies, ramp analysis
risk_model.py   chronological train/test, logistic regression, random forest, baseline, scenario tool
hedging.py      procurement cost, cost-at-risk, hedge-ratio sensitivity
app.py          Streamlit entry point: page routing (st.navigation), top bar, data-load error handling
ui.py           design system: colour tokens, CSS, Plotly styling, KPI/insight blocks, cached loaders
views/          one file per page: overview.py, scarcity.py, events.py, risk.py, hedging.py
.streamlit/     config.toml theme (light, Inter, cobalt accent)
tests/          44 pytest tests: calculations, leakage guards, DST handling, every page at two thresholds
```

Data flows one way: `fetch_data.py` → CSV → `analytics.py` / `risk_model.py` / `hedging.py` → `views/`. The view files only format and plot what the analytics modules return; every number on screen comes from a tested function. The dataset and models are cached across pages and users (`st.cache_data` and `st.cache_resource`).

The dashboard reads only `data/merged_data.csv`, which is committed. It needs no API key or network access to run.

## Data sources

| Data | Source | Access |
|---|---|---|
| HB_HOUSTON real-time settlement point prices, 15-minute | ERCOT MIS report NP6-785-ER *Historical RTM Load Zone and Hub Prices* | Public; no key |
| HB_HOUSTON day-ahead prices, hourly | ERCOT MIS report NP4-180-ER *Historical DAM Load Zone and Hub Prices* | Public; no key |
| ERCOT demand, wind and solar generation, hourly | U.S. EIA Hourly Electric Grid Monitor (Form EIA-930), balancing authority ERCO, via EIA API v2 | Free API key |
| Houston temperature, relative humidity, 10 m wind speed | Open-Meteo Historical Weather API (ERA5 reanalysis), [open-meteo.com](https://open-meteo.com/), CC BY 4.0 | Public; no key |

**Cross-check.** The EIA API series match EIA's keyless six-month bulk CSVs exactly: 0 differing hours on all three series.

**Time standardization.** Every row is a UTC hour-start interval `[t, t+1h)`. ERCOT's hour-ending Central Prevailing Time (HE01–HE24), including the DST repeated-hour flag, and EIA's UTC hour-ending labels are both shifted back one hour. Weather is the instantaneous value at the end of each hour. Tests cover the November DST fall-back case.

**Units.** Prices are in $/MWh. The hourly RT price is the mean of the four 15-minute prices; the hourly maximum and minimum 15-minute prices are also kept. Demand, wind and solar are in MW, which over one hour equals MWh. Temperature is in °F, humidity in %, wind speed in mph.

**Validation.** The run checks:
- Exactly 2,208 unique, strictly hourly timestamps
- Four RT intervals in every hour
- No missing values
- Prices within ERCOT's offer floor and cap
- Physical ranges for every other series
- Time-alignment checks: solar averages 0.8 MW overnight, solar peaks at 12:00 CPT, demand at 16:00 and temperature at 14:00

**Missing data.** Prices are never interpolated. Gaps of up to 2 hours in demand, generation or weather would be interpolated and flagged; none occurred.

## Findings (June–August 2025, HB_HOUSTON RT, spike = hourly price ≥ $100/MWh)

All results are historical associations from one summer. They do not establish causation.

**Prices**
- Mean RT price **$34.09/MWh**, median $27.37, 95th percentile $71.96, 99th percentile $124.74.
- Largest hourly price $587.59; largest 15-minute price **$1,754.63**.
- Mean DA price $36.98. DA exceeded RT by **$2.89/MWh** on average.
- Hourly price changes have a standard deviation of $23.05/MWh. The median within-day value is $9.25.

**When spikes happen**
- **51 spike hours** (2.3% of hours) fell on **21 of 92 days**. Those hours made up 9.8% of flat-load energy cost.
- **88% of spikes** fell between 17:00 and 22:59 CPT, which is 25% of hours. Spike rate in those hours was 8.2%, against 0.4% otherwise.
- On average, solar peaks at 12:00, demand at 16:00, and both net load and price at **20:00 CPT**.

**What accompanies spikes**
- Net load tracks price far more closely than temperature: Spearman 0.80 against 0.24.
- The relationship is convex. The spike rate was 4% at 50–55 GW of net load, 27% at 60–65 GW and 50% at 65–70 GW (the last bin has only 16 hours).

**Conditional spike frequencies** (95% Wilson intervals)

| Condition | Hours | Spike rate | 95% CI |
|---|---|---|---|
| All hours | 2,208 | 2.3% | 1.8–3.0% |
| Net load ≥ 90th percentile (54.3 GW) | 221 | 15.4% | 11.2–20.7% |
| Evening and net load ≥ 90th percentile | 195 | 16.9% | 12.3–22.8% |
| Evening, net load ≥ 90th pct and wind ≤ 25th pct (7.0 GW) | 57 | **31.6%** | 21.0–44.5% |

**Evening ramp** (17:00–22:59 CPT only)
- When the preceding 3-hour rise in net load was in the top third (+7.2 to +18.2 GW), the spike rate was **15.8%**. In the bottom third it was 2.2%.
- The largest 3-hour solar declines saw a spike rate of 12.5%, against 3.3% for the smallest.
- Across days, the largest evening ramp and the evening maximum price have only a modest rank correlation (Spearman 0.26).

**Notable events**
- The largest hourly price ($587.59, June 5 HE13) occurred at a **below-average 35.0 GW net load**, with a day-ahead price of only $34.69. Drivers missing from this dataset, such as outages, transmission constraints or reserve shortfalls, are the likely explanation.
- Negative prices were rare: one negative hourly price (−$0.02) and two hours with a negative 15-minute interval, all on June 22 mid-morning.

## Risk model

**This is contemporaneous risk estimation, not price forecasting.** The features are same-hour actual values. A real forecast would have to use load, weather and renewable forecasts made in advance, and would perform worse.

**Methodology**
- **Label:** hourly RT price ≥ $100/MWh.
- **Features:** temperature, demand, wind, solar, net load and hour of day. No price-derived features are used.
  - Logistic regression leaves out demand because demand = net load + wind + solar exactly, and encodes hour as sine and cosine.
  - The random forest (300 shallow trees, minimum leaf size 15) uses all six features.
- **Split:** chronological. Train on June–July (1,464 hours, 37 spikes); test on August (744 hours, 14 spikes).
- **Leakage controls:** the scaler and models are fit on training data only. Hyper-parameters were fixed in advance, not tuned on the test month. The baseline's hour-of-day rates come from training data only.
- **Class imbalance:** class-balanced weights. Logistic probabilities are then prior-corrected (log-odds minus log(n_neg/n_pos)) to undo the weighting's inflation.
- **Uncertainty:** 1,000 day-block bootstrap resamples of the test month, because spikes cluster within days.

**Test-month results (August 2025)**

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Precision@14 | Precision / recall at 0.5 | Hours flagged |
|---|---|---|---|---|---|
| Hour-of-day baseline | 0.879 (0.73–0.95) | 0.107 (0.03–0.22) | 0.129 | 0.060 / 0.929 | 217 |
| Logistic regression | 0.952 (0.92–0.98) | 0.313 (0.10–0.62) | 0.357 | 0.066 / 1.000 | 212 |
| Random forest | 0.964 (0.92–0.99) | 0.381 (0.11–0.85) | 0.429 | 0.085 / 1.000 | 165 |

A no-skill model scores PR-AUC 0.019, the test-month spike rate.

**How to read these results**
- Both models rank hours better than the hour-of-day baseline. Among the 14 hours each model scored highest, 5 (logistic) and 6 (forest) were actual spikes; the baseline caught 1.8 on average (its scores tie heavily, so ties are shared proportionally).
- The intervals are wide because the test month has only 14 positives.
- At the default 0.5 cut-off, the models catch every spike but flag 165–212 hours to do so. They work as a screen, not a trading signal.
- **Calibration is weak.** Prior-corrected logistic probabilities sum to 32.3 expected August spikes against 14 observed. The Brier score (0.0175) is no better than the baseline's (0.0172). For that reason the Risk Simulator leads with the **empirical frequency among comparable historical hours**, shown with its sample size.
- **Interpreting the models:** in the forest, shuffling net load costs the most test PR-AUC (0.22), followed by hour of day (0.19) and wind (0.17). In the logistic model, the large negative solar coefficient largely captures time of day, since solar is near zero in the evening. With correlated features, individual coefficients should not be read as independent effects.
- The scenario tool uses models refit on all three months. It warns when inputs fall outside the observed range, sit in the extreme 1% tails, are physically implausible (solar at night), or have fewer than 20 comparable historical hours.
- If the selected spike threshold leaves too few spikes, the app skips the random forest, then the classifier entirely, and falls back to empirical conditional frequencies.

## Hedging methodology

A hypothetical data center buys a constant load at the HB_HOUSTON real-time price and fixes the price on a share *h* of that volume at *K* $/MWh:

`hourly cost = load × [h × K + (1 − h) × RT price]`

**Metrics**
- Total cost
- Effective price (total cost ÷ MWh)
- Daily cost volatility (standard deviation across market days)
- Worst daily expenditure
- 95% daily cost-at-risk (the 95th percentile of daily cost)
- Savings vs unhedged
- Volatility reduction
- Break-even hedge price
- A 0–100% hedge-ratio sensitivity table

**Assumptions:** constant consumption; the hedge settles at the same hub RT price (no basis risk); no transaction costs, bid-ask spread, credit, collateral or margin. *K* is a user input, not a quoted forward price. Because the hedged leg has a fixed cost, every metric moves linearly with *h*. That follows from the assumptions; it is not a market finding.

**Example: 100 MW, June–August 2025**

| Strategy (K = $40/MWh) | Total cost | Effective price | Daily cost std | 95% daily CaR | Worst day |
|---|---|---|---|---|---|
| Unhedged | $7.53M | $34.09 | $24,378 | $129,880 | $173,783 (Jun 5) |
| 60% hedged | $8.31M | $37.64 | $9,751 | $109,552 | $127,113 |
| 100% hedged | $8.83M | $40.00 | $0 | $96,000 | $96,000 |

The break-even hedge price was **$34.09/MWh**, the period's mean RT price.
- At K = $40, a 60% hedge cut daily cost volatility by 60% and 95% daily cost-at-risk by $20,328, but cost $782,848 more than staying unhedged. Each $1 of daily-std reduction cost $53.52 over the period.
- At K = $30, the same 60% hedge **saved** $541,952.

The outcome depends on *K* relative to the realized price, which is unknown when the hedge is placed. This is historical scenario analysis, not a recommendation or a claim of savings.

## Limitations

- **Sample size:** one summer and 51 spike hours on 21 days. Frequencies and model metrics carry wide intervals and may not generalize to other seasons or years, or to new storage and solar capacity.
- **Geographic mismatch:** ERCOT-wide demand and renewables are paired with a Houston hub price and Houston weather. Node-level congestion is not captured.
- **Omitted drivers:** generator outages, transmission constraints, ancillary-service and reserve shortfalls, gas prices and imports. Some spikes, such as June 5, are not explained by the available features.
- **Weather data:** ERA5 is gridded reanalysis at about 9–25 km resolution, not station observations.
- **Hourly averaging:** averaging 15-minute prices smooths intra-hour spikes. The 15-minute maximum is kept separately.
- **Associations only:** conditional frequencies and correlations describe co-occurrence, not cause.
- **Hedging model:** constant load, no basis, no costs and no collateral, so the risk/cost trade-off is linear by construction.

## Installation

```bash
git clone https://github.com/<your-username>/GridShock.git
cd GridShock
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt        # runtime deps + pytest
streamlit run app.py                       # uses the committed data/merged_data.csv
pytest                                     # 44 tests
```

**Optional: rebuild the dataset from source** (about 120 MB of downloads):

1. Get a free EIA key at https://www.eia.gov/opendata/register.php.
2. `cp .env.example .env` and set `EIA_API_KEY=...` in `.env`. Never commit `.env`; it is git-ignored.
3. `python fetch_data.py` to use cached raw files, or `python fetch_data.py --refresh` to re-download everything.

Without a key, `fetch_data.py` falls back to EIA's keyless bulk CSVs. The key is read with python-dotenv and is never printed or written to disk. Raw downloads go to `data/raw/`, which is git-ignored.

Other analyses can be run from the command line:
- `python analytics.py` prints all analytics findings.
- `python risk_model.py` prints the model evaluation.

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub, including `data/merged_data.csv`.
2. At https://share.streamlit.io choose **Create app**, then **Deploy a public app from GitHub**. Select your repository, branch `main` and main file `app.py`.
3. Under **Advanced settings**, set Python to 3.13 (the version tested here). No secrets are required.
4. Click **Deploy**. Theme settings come from `.streamlit/config.toml`. The first visit to the Risk Simulator trains the models in about 6 seconds, and the result is cached after that.
