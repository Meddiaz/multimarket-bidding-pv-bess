"""ECMWF IFS HRES (9 km) forecasts for delivery day D as issued before a gate (Open-Meteo Single Runs API).

`lead=1, hour=0`: the 00 UTC run of D-1, valid hours on D = lead 24-47 h, as Klyve et al. (2023).
`lead=2, hour=6`: the 06 UTC run of D-2 (lead 42-66 h), the latest run issued before the first gate (FCR-N D-2, 17:30
local = 15:30/16:30 UTC). ECMWF disseminates steps 0-90 of the IFS (HRES / medium-range control) 00/06 UTC runs at
05:45-06:12 / 11:45-12:12 UTC (ECMWF dissemination schedule, Set I; checked 3 Dec 2026). The Previous Runs API's
`_previous_day1` is not used:
it takes, for each valid hour, the run initialised exactly 24 h earlier, so day-D daylight hours come from the
D-1 06/12 UTC runs, published after the gate (design_rationale entry 16).

Raw: data/raw/openmeteo/ifs_d<lead>_<hh>z/<yyyy-mm>.parquet, hourly UTC index (valid time), columns ghi (W/m2, mean over
the preceding hour), temp (deg C, instantaneous), run (UTC init time).
Fetch:  uv run python -m mmbid.ingest.ifs_runs 2025-07-01 2026-12-31 [lead hour]   (delivery days; default 1 0)
"""
import json
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

from mmbid import paths


def raw_dir(lead: int = 1, hour: int = 0):
    return paths.RAW / "openmeteo" / f"ifs_d{lead}_{hour:02d}z"


URL = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs"  # IFS HRES 9 km; ecmwf_ifs025 has no single-run archive for our period
LAT, LON = 59.9423, 10.72  # Oslo-Blindern (MET SN18700); grid point 59.93 N 10.63 E


def _run(d: pd.Timestamp, lead: int = 1, hour: int = 0) -> pd.DataFrame:
    """Day-D hours of the D-`lead` `hour` UTC run."""
    run = (d - pd.Timedelta(days=lead) + pd.Timedelta(hours=hour)).strftime("%Y-%m-%dT%H:00")
    q = urllib.parse.urlencode({"latitude": LAT, "longitude": LON, "run": run, "models": MODEL,
                                "hourly": "shortwave_radiation,temperature_2m", "forecast_days": 2 + lead,
                                "timezone": "GMT", "timeformat": "unixtime"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{URL}?{q}", timeout=60) as r:
                h = json.load(r)["hourly"]
            break
        except urllib.error.HTTPError as e:
            if e.code == 400:  # run not available
                return pd.DataFrame()
            if attempt == 4:
                raise
        except Exception:
            if attempt == 4:
                raise
        time.sleep(5 * (attempt + 1))
    df = pd.DataFrame({"ghi": h["shortwave_radiation"], "temp": h["temperature_2m"]},
                      index=pd.to_datetime(h["time"], unit="s", utc=True).rename("ts")).astype(float)
    df["run"] = pd.Timestamp(run, tz="UTC")
    # day D in UTC: valid times (D 00:00, D+1 00:00]; radiation is interval-ending, so include D+1 00:00
    return df[(df.index > d) & (df.index <= d + pd.Timedelta(days=1))]


def fetch(start: str, end: str, lead: int = 1, hour: int = 0) -> None:
    raw = raw_dir(lead, hour)
    raw.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now(tz="UTC").floor("D")
    for m in pd.period_range(start, end, freq="M"):
        f = raw / f"{m}.parquet"
        days = [d for d in pd.date_range(m.start_time, m.end_time.floor("D"), freq="D", tz="UTC") if d <= today]
        if not days or (f.exists() and m.end_time.tz_localize("UTC") < today - pd.Timedelta(days=1)):
            continue
        parts = [_run(d, lead, hour) for d in days]
        df = pd.concat([p for p in parts if len(p)])
        df.to_parquet(f)
        n_ok = sum(len(p) > 0 for p in parts)
        print(f"ifs D-{lead} {hour:02d}z {m}: {len(df)} hours from {n_ok}/{len(days)} runs", flush=True)
        time.sleep(1)


def load_raw(lead: int = 1, hour: int = 0) -> pd.DataFrame:
    df = pd.concat(pd.read_parquet(f) for f in sorted(raw_dir(lead, hour).glob("*.parquet")))
    return df[~df.index.duplicated(keep="last")].sort_index()


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[3:5]]
    fetch(sys.argv[1], sys.argv[2], *a)
