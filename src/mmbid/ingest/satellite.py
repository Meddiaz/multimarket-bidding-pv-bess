"""Satellite irradiance (Open-Meteo Satellite Radiation API) -> 15-min GHI/DNI/DHI for the PV "actual".

An observation independent of the ECMWF forecast: Meteosat-derived irradiance (`satellite_radiation_seamless`,
which picks the best EUMETSAT source: MTG 10-min, MSG 15-min, ...). Raw files hold the native records
(data/raw/openmeteo/satellite/<yyyy-mm>.parquet); each value is the mean over the native interval ending at
its timestamp. `quarter_hour()` turns them into means over [ts, ts + 15 min).

Fetch:  uv run python -m mmbid.ingest.satellite 2025-10-01 2026-11-30
"""
import json
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from mmbid import paths

RAW = paths.RAW / "openmeteo" / "satellite"
URL = "https://satellite-api.open-meteo.com/v1/archive"
MODEL = "eumetsat_lsa_saf_msg"
VARIABLES = ("shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation")
LAT, LON = 59.9423, 10.72  # Oslo-Blindern (MET SN18700), the ground-truth station; cell 59.95 N 10.70 E
STEP = pd.Timedelta(minutes=5)  # common divisor of the 10/15/30-min native steps


def _get(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    q = urllib.parse.urlencode({
        "latitude": LAT, "longitude": LON, "hourly": ",".join(VARIABLES), "models": MODEL,
        "temporal_resolution": "native", "start_date": start.date().isoformat(),
        "end_date": end.date().isoformat(), "timezone": "GMT", "timeformat": "unixtime",
    })
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{URL}?{q}", timeout=120) as r:
                h = json.load(r)["hourly"]
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
    idx = pd.to_datetime(h.pop("time"), unit="s", utc=True)
    return pd.DataFrame(h, index=idx.rename("ts")).astype(float)


def fetch(start: str, end: str) -> None:
    """Fetch month by month; months already on disk are skipped unless they are the current month."""
    RAW.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now(tz="UTC").floor("D")
    for m in pd.period_range(start, end, freq="M"):
        f = RAW / f"{m}.parquet"
        a = m.start_time.tz_localize("UTC")
        b = min(m.end_time.tz_localize("UTC").floor("D"), today - pd.Timedelta(days=1))
        if b < a or (f.exists() and m.end_time.tz_localize("UTC") < today):
            continue
        _get(a, b).to_parquet(f)
        print(f"satellite {m}: saved", flush=True)


def load_raw() -> pd.DataFrame:
    df = pd.concat(pd.read_parquet(f) for f in sorted(RAW.glob("*.parquet")))
    return df[~df.index.duplicated(keep="last")].sort_index()


def quarter_hour(raw: pd.DataFrame) -> pd.DataFrame:
    """Native interval-ending means -> 15-min means labelled by interval start. A quarter needs full data."""
    raw = raw.dropna(subset=["shortwave_radiation"]).copy()
    cols = ["direct_normal_irradiance", "diffuse_radiation"]
    raw[cols] = raw[cols].fillna(0)  # null only at night
    dt = pd.Series(raw.index, index=raw.index).diff().bfill()
    # native step = most common spacing in the surrounding records (gaps would otherwise look like long steps)
    step = dt.where(dt <= pd.Timedelta(minutes=30)).ffill().bfill()
    n = (step / STEP).round().astype(int).to_numpy()
    starts = raw.index.repeat(n) - np.concatenate([np.arange(k, 0, -1) for k in n]) * STEP  # 5-min slot starts
    fine = pd.DataFrame(np.repeat(raw.to_numpy(), n, axis=0), index=starts, columns=raw.columns)
    fine = fine[~fine.index.duplicated(keep="last")]
    g = fine.groupby(fine.index.floor("15min"))
    q = g.mean().where(g.count() == 3)
    return q.asfreq("15min")


if __name__ == "__main__":
    fetch(sys.argv[1], sys.argv[2])
