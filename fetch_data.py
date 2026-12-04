"""
GridShock - data collection.

Builds a clean hourly dataset for ERCOT, summer 2025 (Jun 1 - Aug 31, ERCOT
market days in Central Prevailing Time), from three official/keyless sources:

1. ERCOT MIS public reports (no API key):
   - NP6-785-ER "Historical RTM Load Zone and Hub Prices"  (reportTypeId 13061)
     15-minute real-time Settlement Point Prices (SPP), $/MWh
   - NP4-180-ER "Historical DAM Load Zone and Hub Prices"  (reportTypeId 13060)
     hourly day-ahead SPP, $/MWh
   Document list:  https://www.ercot.com/misapp/servlets/IceDocListJsonWS?reportTypeId=<id>
   Download:       https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId=<DocID>

2. U.S. EIA Hourly Electric Grid Monitor (Form EIA-930) six-month bulk files (no key):
   Primary: EIA API v2  https://api.eia.gov/v2/electricity/rto/{region-data,fuel-type-data}
            (free key in .env as EIA_API_KEY, read with python-dotenv, never printed)
   Fallback / cross-check (no key): six-month bulk CSVs
   https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_<YYYY>_<Jan_Jun|Jul_Dec>.csv
   Balancing authority "ERCO" (ERCOT): demand, wind and solar net generation, MWh per hour.

3. Open-Meteo Historical Weather API (ERA5-based reanalysis, no key):
   https://archive-api.open-meteo.com/v1/archive  (Houston, TX)

Time conventions
----------------
Every row is one clock hour. `timestamp_utc` is the START of the hour in UTC
(the interval is [timestamp_utc, timestamp_utc + 1h)). `hour_ending_cpt` gives the
same interval in ERCOT's native hour-ending Central Prevailing Time notation.
- ERCOT reports hour-ending (HE01..HE24) in CPT; the DST fall-back duplicate hour
  is marked by "Repeated Hour Flag" = "Y" (the second, CST occurrence).
- EIA-930 rows are labelled by UTC hour ENDING (API `period`, bulk "UTC Time at End of Hour").
- Open-Meteo hourly temperature/humidity/wind are instantaneous values at the
  timestamp; we attach the value observed at the END of each hour (hour-ending,
  consistent with the market data).

Missing data policy
-------------------
The output is reindexed to the complete hourly grid, so gaps appear as NaN rather
than disappearing. Prices are never interpolated. Demand, generation and weather
gaps of <= MAX_FILL_HOURS consecutive hours are linearly interpolated and flagged
in `<column>_filled`; longer gaps stay NaN.

Usage:  python fetch_data.py [--refresh]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------- config
START_DATE = "2025-06-01"  # first ERCOT market day (CPT)
END_DATE = "2025-08-31"    # last ERCOT market day (CPT), inclusive
MARKET_TZ = "America/Chicago"
SETTLEMENT_POINT = "HB_HOUSTON"
EIA_BA = "ERCO"
HOUSTON_LAT, HOUSTON_LON = 29.7604, -95.3698
MAX_FILL_HOURS = 2

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_CSV = DATA_DIR / "merged_data.csv"

HEADERS = {"User-Agent": "GridShock-data-fetcher/1.0 (research project)"}
TIMEOUT = 300

ERCOT_DOCLIST_URL = "https://www.ercot.com/misapp/servlets/IceDocListJsonWS"
ERCOT_DOWNLOAD_URL = "https://www.ercot.com/misdownload/servlets/mirDownload"
ERCOT_RTM_HIST_REPORT = 13061  # NP6-785-ER
ERCOT_DAM_HIST_REPORT = 13060  # NP4-180-ER
EIA930_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_{half}.csv"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"


# --------------------------------------------------------------------------- helpers
def market_hour_grid() -> pd.DatetimeIndex:
    """All hour-start timestamps (UTC) covering the CPT market days START..END."""
    start = pd.Timestamp(START_DATE, tz=MARKET_TZ)
    end = pd.Timestamp(END_DATE, tz=MARKET_TZ) + pd.Timedelta(days=1)
    return pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"),
                         freq="h", inclusive="left", name="timestamp_utc")


def download(url: str, dest: Path, refresh: bool, params: dict | None = None) -> Path:
    """Download url to dest (cached unless refresh)."""
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        print(f"  cached  {dest.relative_to(DATA_DIR.parent)}")
        return dest
    print(f"  GET     {url}" + (f"  {params}" if params else ""))
    r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def cpt_hour_start_to_utc(local_naive: pd.Series, repeated_flag: pd.Series) -> pd.Series:
    """Localize naive CPT hour-start times to UTC.

    On the DST fall-back day the 01:00 hour start occurs twice; ERCOT flags the
    second (CST) occurrence with 'Y'. pandas `ambiguous` expects True = DST.
    Spring-forward never produces a nonexistent hour start because ERCOT skips HE03.
    """
    is_dst = (repeated_flag.astype(str).str.strip().str.upper() != "Y").to_numpy()
    localized = pd.DatetimeIndex(local_naive).tz_localize(
        MARKET_TZ, ambiguous=is_dst, nonexistent="raise")
    return pd.Series(localized.tz_convert("UTC"), index=local_naive.index)


# --------------------------------------------------------------------------- ERCOT
def ercot_annual_doc_id(report_type_id: int, year: int) -> tuple[str, str]:
    """Look up the DocID of the annual historical file for `year` in an ERCOT report list."""
    r = requests.get(ERCOT_DOCLIST_URL, params={"reportTypeId": report_type_id},
                     headers=HEADERS, timeout=60)
    r.raise_for_status()
    docs = [d["Document"] for d in r.json()["ListDocsByRptTypeRes"]["DocumentList"]]
    matches = [d for d in docs if d["FriendlyName"].endswith(f"_{year}")]
    if not matches:
        raise RuntimeError(f"No {year} file in ERCOT report {report_type_id}: "
                           f"{[d['FriendlyName'] for d in docs]}")
    newest = max(matches, key=lambda d: d["PublishDate"])
    return newest["DocID"], newest["FriendlyName"]


def ercot_annual_excel(report_type_id: int, year: int, refresh: bool) -> pd.ExcelFile:
    dest = RAW_DIR / f"ercot_{report_type_id}_{year}.zip"
    if refresh or not dest.exists():
        doc_id, name = ercot_annual_doc_id(report_type_id, year)
        print(f"  ERCOT report {report_type_id}: {name} (DocID {doc_id})")
        download(ERCOT_DOWNLOAD_URL, dest, refresh=True, params={"doclookupId": doc_id})
    else:
        print(f"  cached  {dest.relative_to(DATA_DIR.parent)}")
    with zipfile.ZipFile(dest) as z:
        xlsx = [n for n in z.namelist() if n.lower().endswith(".xlsx")]
        if len(xlsx) != 1:
            raise RuntimeError(f"Unexpected ERCOT archive contents: {z.namelist()}")
        return pd.ExcelFile(io.BytesIO(z.read(xlsx[0])))


def month_sheets() -> list[str]:
    months = pd.period_range(START_DATE, END_DATE, freq="M")
    return [m.strftime("%b") for m in months]


def fetch_ercot_rtm(refresh: bool) -> pd.DataFrame:
    """Hourly real-time HB_HOUSTON price from 15-min SPPs (mean, max, min, interval count)."""
    print("[1/4] ERCOT real-time hub prices (NP6-785-ER)")
    year = pd.Timestamp(START_DATE).year
    xls = ercot_annual_excel(ERCOT_RTM_HIST_REPORT, year, refresh)
    df = pd.concat([pd.read_excel(xls, sheet_name=s) for s in month_sheets()], ignore_index=True)
    df = df[df["Settlement Point Name"] == SETTLEMENT_POINT].copy()

    date = pd.to_datetime(df["Delivery Date"], format="%m/%d/%Y")
    hour_start = date + pd.to_timedelta(df["Delivery Hour"].astype(int) - 1, unit="h")
    df["timestamp_utc"] = cpt_hour_start_to_utc(hour_start, df["Repeated Hour Flag"])

    dupes = df.duplicated(["timestamp_utc", "Delivery Interval"]).sum()
    if dupes:
        raise RuntimeError(f"{dupes} duplicate RTM intervals for {SETTLEMENT_POINT}")

    hourly = df.groupby("timestamp_utc")["Settlement Point Price"].agg(
        rt_price=("mean"), rt_price_max_15min=("max"), rt_price_min_15min=("min"),
        rt_intervals=("count"))
    hourly["rt_price"] = hourly["rt_price"].round(4)
    return hourly


def fetch_ercot_dam(refresh: bool) -> pd.DataFrame:
    print("[2/4] ERCOT day-ahead hub prices (NP4-180-ER)")
    year = pd.Timestamp(START_DATE).year
    xls = ercot_annual_excel(ERCOT_DAM_HIST_REPORT, year, refresh)
    df = pd.concat([pd.read_excel(xls, sheet_name=s) for s in month_sheets()], ignore_index=True)
    df = df[df["Settlement Point"] == SETTLEMENT_POINT].copy()

    date = pd.to_datetime(df["Delivery Date"], format="%m/%d/%Y")
    he = df["Hour Ending"].astype(str).str.split(":").str[0].astype(int)  # "01:00".."24:00"
    hour_start = date + pd.to_timedelta(he - 1, unit="h")
    df["timestamp_utc"] = cpt_hour_start_to_utc(hour_start, df["Repeated Hour Flag"])

    if df["timestamp_utc"].duplicated().any():
        raise RuntimeError(f"Duplicate DAM hours for {SETTLEMENT_POINT}")
    return df.set_index("timestamp_utc")[["Settlement Point Price"]].rename(
        columns={"Settlement Point Price": "da_price"})


# --------------------------------------------------------------------------- EIA
EIA_API_URL = "https://api.eia.gov/v2/electricity/rto/{route}/data/"
EIA_SERIES = {  # output column -> (API route, facet name, facet value)
    "demand_mw": ("region-data", "type", "D"),
    "wind_mw": ("fuel-type-data", "fueltype", "WND"),
    "solar_mw": ("fuel-type-data", "fueltype", "SUN"),
}


def _eia_api_key() -> str | None:
    """Read EIA_API_KEY from .env / environment. The key is never printed or saved."""
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass
    key = os.environ.get("EIA_API_KEY", "").strip().strip('"').strip("'")
    return key or None


def _eia_api_series(key: str, route: str, facet: str, value: str) -> pd.Series:
    """One hourly EIA-930 series for ERCO. EIA `period` = UTC hour ENDING."""
    start_utc = market_hour_grid()[0] + pd.Timedelta(hours=1)
    end_utc = market_hour_grid()[-1] + pd.Timedelta(hours=1)
    rows, offset = [], 0
    while True:
        params = {
            "api_key": key, "frequency": "hourly", "data[0]": "value",
            "facets[respondent][]": EIA_BA, f"facets[{facet}][]": value,
            "start": start_utc.strftime("%Y-%m-%dT%H"), "end": end_utc.strftime("%Y-%m-%dT%H"),
            "sort[0][column]": "period", "sort[0][direction]": "asc",
            "offset": offset, "length": 5000,
        }
        try:
            r = requests.get(EIA_API_URL.format(route=route), params=params,
                             headers=HEADERS, timeout=TIMEOUT)
        except requests.RequestException as e:  # message may contain the URL -> key
            raise RuntimeError(f"EIA API request failed ({route}/{value}): {type(e).__name__}") from None
        if r.status_code != 200:
            raise RuntimeError(f"EIA API returned HTTP {r.status_code} for {route}/{value}. "
                               "Check EIA_API_KEY in .env.")
        resp = r.json()["response"]
        rows += resp["data"]
        offset += len(resp["data"])
        if not resp["data"] or offset >= int(resp["total"]):
            break
    units = {row["value-units"] for row in rows}
    if units != {"megawatthours"}:
        raise RuntimeError(f"Unexpected EIA units for {value}: {units}")
    s = pd.Series(pd.to_numeric([row["value"] for row in rows], errors="coerce"),
                  index=pd.to_datetime([row["period"] for row in rows], format="%Y-%m-%dT%H", utc=True)
                  - pd.Timedelta(hours=1))  # hour-ending -> hour-start
    if s.index.duplicated().any():
        raise RuntimeError(f"Duplicate EIA API hours for {value}")
    return s.sort_index()


def fetch_eia_api(key: str, refresh: bool) -> pd.DataFrame:
    cache = RAW_DIR / "eia_api_erco.csv"  # data only; the key is not stored
    if cache.exists() and not refresh:
        print(f"  cached  {cache.relative_to(DATA_DIR.parent)}")
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    out = pd.DataFrame({name: _eia_api_series(key, *spec) for name, spec in EIA_SERIES.items()})
    out.index.name = "timestamp_utc"
    for name, (route, facet, value) in EIA_SERIES.items():
        print(f"  EIA API {route} {facet}={value}: {out[name].notna().sum()} hours (MWh per hour)")
    out.to_csv(cache)
    return out


def fetch_eia_bulk(refresh: bool) -> pd.DataFrame:
    """Same series from the keyless EIA-930 six-month bulk CSVs (used as fallback / cross-check)."""
    halves = sorted({(m.year, "Jan_Jun" if m.month <= 6 else "Jul_Dec")
                     for m in pd.period_range(START_DATE, END_DATE, freq="M")})
    frames = []
    for year, half in halves:
        url = EIA930_URL.format(year=year, half=half)
        path = download(url, RAW_DIR / f"EIA930_BALANCE_{year}_{half}.csv", refresh)
        raw = pd.read_csv(path, thousands=",", low_memory=False)
        frames.append(raw[raw["Balancing Authority"] == EIA_BA])
    raw = pd.concat(frames, ignore_index=True)
    idx = (pd.to_datetime(raw["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
           - pd.Timedelta(hours=1))
    out = pd.DataFrame(index=pd.DatetimeIndex(idx, name="timestamp_utc"))
    cols = raw.columns
    pick = {  # EIA "(Adjusted)" columns = the published series served by the API
        "demand_mw": [c for c in cols if c == "Demand (MW) (Adjusted)"],
        # with + without integrated battery storage ('witho' is an EIA header typo)
        "wind_mw": [c for c in cols if "from Wind" in c and "(Adjusted)" in c],
        "solar_mw": [c for c in cols if "from Solar" in c and "(Adjusted)" in c],
    }
    for name, c in pick.items():
        if not c:
            raise RuntimeError(f"EIA bulk columns for {name} not found")
        out[name] = raw[c].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1).to_numpy()
    if out.index.duplicated().any():
        raise RuntimeError("Duplicate EIA-930 bulk hours")
    return out.sort_index()


def fetch_eia930(refresh: bool) -> pd.DataFrame:
    """ERCOT demand, wind and solar (MW averaged over the hour = MWh) from EIA-930."""
    print("[3/4] EIA-930 ERCOT demand, wind & solar")
    key = _eia_api_key()
    if key is None:
        print("  EIA_API_KEY not set -> using keyless EIA-930 bulk files")
        out = fetch_eia_bulk(refresh)
        out["eia_source"] = "bulk"
        return out
    out = fetch_eia_api(key, refresh)
    out["eia_source"] = "api"
    # Independent cross-check against the bulk file when it is already cached.
    bulk_files = list(RAW_DIR.glob("EIA930_BALANCE_*.csv"))
    if bulk_files:
        bulk = fetch_eia_bulk(refresh=False).reindex(out.index)
        for c in EIA_SERIES:
            diff = (out[c] - bulk[c]).abs()
            print(f"    cross-check {c:<10} API vs bulk: {int((diff > 0.5).sum())} hours differ, "
                  f"max |diff| {diff.max():.0f} MW")
    return out


# --------------------------------------------------------------------------- weather
def fetch_weather(refresh: bool) -> pd.DataFrame:
    print("[4/4] Open-Meteo Houston weather")
    # Request one extra day either side so hour-ending alignment has full coverage.
    params = {
        "latitude": HOUSTON_LAT, "longitude": HOUSTON_LON,
        "start_date": (pd.Timestamp(START_DATE) - pd.Timedelta(days=1)).date().isoformat(),
        "end_date": (pd.Timestamp(END_DATE) + pd.Timedelta(days=1)).date().isoformat(),
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "timezone": "GMT",
    }
    path = download(OPEN_METEO_URL, RAW_DIR / "open_meteo_houston.json", refresh, params=params)
    js = json.loads(path.read_text())
    if "hourly" not in js:
        raise RuntimeError(f"Open-Meteo error: {js}")
    units = js["hourly_units"]
    expected = {"temperature_2m": "°F", "relative_humidity_2m": "%", "wind_speed_10m": "mp/h"}
    for k, u in expected.items():
        if units[k] not in (u, "mph"):
            raise RuntimeError(f"Unexpected Open-Meteo unit for {k}: {units[k]}")
    print(f"    grid point {js['latitude']:.4f}, {js['longitude']:.4f}, units {units}")

    w = pd.DataFrame(js["hourly"])
    w["obs_time"] = pd.to_datetime(w["time"]).dt.tz_localize("UTC")
    # Instantaneous value at the END of each market hour -> label by hour start.
    w["timestamp_utc"] = w["obs_time"] - pd.Timedelta(hours=1)
    return w.set_index("timestamp_utc").rename(columns={
        "temperature_2m": "temp_f",
        "relative_humidity_2m": "rel_humidity_pct",
        "wind_speed_10m": "wind_speed_mph",
    })[["temp_f", "rel_humidity_pct", "wind_speed_mph"]]


# --------------------------------------------------------------------------- merge
def fill_short_gaps(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        isna = df[c].isna()
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("sum")
        fillable = isna & (run_len <= MAX_FILL_HOURS)
        interp = df[c].interpolate(method="time", limit_area="inside")
        df[c] = df[c].where(~fillable, interp)
        df[f"{c}_filled"] = fillable & df[c].notna()
    return df


def build_dataset(refresh: bool) -> pd.DataFrame:
    grid = market_hour_grid()
    rt = fetch_ercot_rtm(refresh)
    da = fetch_ercot_dam(refresh)
    eia = fetch_eia930(refresh)
    wx = fetch_weather(refresh)

    df = pd.DataFrame(index=grid)
    for part in (rt, da, eia, wx):
        df = df.join(part, how="left")

    local_start = df.index.tz_convert(MARKET_TZ)
    local_end = (df.index + pd.Timedelta(hours=1)).tz_convert(MARKET_TZ)
    df.insert(0, "timestamp_local_cpt", local_start.strftime("%Y-%m-%d %H:%M%z"))
    # ERCOT notation: market date + hour ending (HE24 = midnight end of day)
    he = np.where(local_end.hour == 0, 24, local_end.hour)
    mdate = (local_end - pd.Timedelta(minutes=1)).strftime("%Y-%m-%d")
    df.insert(1, "hour_ending_cpt", [f"{d} HE{h:02d}" for d, h in zip(mdate, he)])

    df["rt_intervals"] = df["rt_intervals"].fillna(0).astype(int)
    df["da_rt_spread"] = (df["da_price"] - df["rt_price"]).round(4)

    df = fill_short_gaps(df, ["demand_mw", "wind_mw", "solar_mw",
                              "temp_f", "rel_humidity_pct", "wind_speed_mph"])
    df["net_load_mw"] = df["demand_mw"] - df["wind_mw"] - df["solar_mw"]  # after filling

    order = ["timestamp_local_cpt", "hour_ending_cpt",
             "rt_price", "rt_price_max_15min", "rt_price_min_15min", "rt_intervals",
             "da_price", "da_rt_spread",
             "demand_mw", "wind_mw", "solar_mw", "net_load_mw",
             "temp_f", "rel_humidity_pct", "wind_speed_mph"]
    rest = [c for c in df.columns if c not in order]
    return df[order + rest]


# --------------------------------------------------------------------------- validation
UNITS = {
    "rt_price": "$/MWh (mean of four 15-min RT SPPs)", "rt_price_max_15min": "$/MWh",
    "rt_price_min_15min": "$/MWh", "da_price": "$/MWh", "da_rt_spread": "$/MWh",
    "demand_mw": "MW (hourly avg = MWh)", "wind_mw": "MW", "solar_mw": "MW",
    "net_load_mw": "MW", "temp_f": "°F", "rel_humidity_pct": "%", "wind_speed_mph": "mph",
}


def validate(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    n_expected = len(market_hour_grid())

    def check(ok: bool, msg: str):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            problems.append(msg)

    check(len(df) == n_expected, f"{len(df)} rows == {n_expected} expected hours")
    check(df.index.is_unique and df.index.is_monotonic_increasing, "timestamps unique & sorted")
    check((df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all(), "strict hourly spacing")
    check((df["rt_intervals"] == 4).all(), "every hour has 4 RT 15-min intervals")
    check(df["rt_price"].notna().all() and df["da_price"].notna().all(), "no missing prices")
    check(df["rt_price"].between(-251, 5001).all(), "RT prices within ERCOT offer floor/cap (-$250..$5000)")
    check(df["da_price"].between(-251, 5001).all(), "DA prices within ERCOT floor/cap")
    check(df["demand_mw"].between(30_000, 95_000).all(), "ERCOT demand within 30-95 GW")
    check((df[["wind_mw", "solar_mw"]] >= -500).all().all(), "wind/solar not materially negative")
    check(df["temp_f"].between(55, 115).all(), "Houston summer temps within 55-115 °F")
    check(df["rel_humidity_pct"].between(0, 100).all(), "humidity within 0-100 %")

    # Time-alignment sanity checks using physics: if timestamps were shifted the
    # diurnal shapes would land on the wrong local hours.
    local_hour = df.index.tz_convert(MARKET_TZ).hour
    night_solar = df.loc[(local_hour >= 0) & (local_hour < 5), "solar_mw"].mean()
    peak_solar_hr = df.groupby(local_hour)["solar_mw"].mean().idxmax()
    peak_load_hr = df.groupby(local_hour)["demand_mw"].mean().idxmax()
    peak_temp_hr = df.groupby(local_hour)["temp_f"].mean().idxmax()
    check(night_solar < 50, f"solar ~0 overnight (00-05 CPT mean {night_solar:.1f} MW)")
    check(11 <= peak_solar_hr <= 14, f"solar peaks midday (hour starting {peak_solar_hr}:00 CPT)")
    check(15 <= peak_load_hr <= 19, f"demand peaks late afternoon (hour starting {peak_load_hr}:00 CPT)")
    check(13 <= peak_temp_hr <= 17, f"temperature peaks afternoon (hour starting {peak_temp_hr}:00 CPT)")
    corr = df["rt_price"].corr(df["da_price"])
    check(corr > 0.3, f"RT/DA price correlation {corr:.2f} > 0.3")
    return problems


def summarize(df: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("DATASET SUMMARY")
    print("=" * 78)
    print(f"Rows (hours):   {len(df)}")
    print(f"UTC range:      {df.index.min()}  ->  {df.index.max() + pd.Timedelta(hours=1)} (exclusive)")
    print(f"CPT range:      {df['hour_ending_cpt'].iloc[0]}  ->  {df['hour_ending_cpt'].iloc[-1]}")
    print(f"Settlement pt:  {SETTLEMENT_POINT};  load/gen: EIA-930 BA {EIA_BA};  weather: Houston (ERA5)")

    rows = []
    for c, unit in UNITS.items():
        s = df[c]
        filled = int(df[f"{c}_filled"].sum()) if f"{c}_filled" in df else 0
        rows.append({"column": c, "unit": unit, "non_null": int(s.notna().sum()),
                     "missing": int(s.isna().sum()), "filled": filled,
                     "min": s.min(), "mean": s.mean(), "max": s.max()})
    t = pd.DataFrame(rows).set_index("column")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:,.2f}".format):
        print(t)

    print(f"  EIA source: {', '.join(sorted(df['eia_source'].dropna().unique()))}")
    spikes = (df["rt_price_max_15min"] >= 1000).sum()
    print(f"  Hours with any 15-min RT price >= $1,000/MWh: {spikes}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--refresh", action="store_true", help="re-download raw files")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = build_dataset(args.refresh)

    print("\nVALIDATION")
    problems = validate(df)
    summarize(df)

    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.to_csv(OUTPUT_CSV, index_label="timestamp_utc")
    print(f"\nWrote {OUTPUT_CSV.relative_to(DATA_DIR.parent)}  ({len(out)} rows x {out.shape[1] + 1} cols)")
    if problems:
        print(f"\n{len(problems)} validation check(s) FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("All validation checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
