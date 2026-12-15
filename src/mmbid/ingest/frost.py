"""MET Norway Frost API: measured irradiance at Oslo-Blindern (SN18700) for the PV "actual".

Ground truth for the PV series: 1-min mean global horizontal irradiance (pyranometer) and 10-min air temperature
at 2 m. Raw monthly files: data/raw/frost/SN18700/<yyyy-mm>.parquet (columns ghi, temp, qc_ghi).
Credentials: FROST_CLIENT_ID in .env (or the environment). Same station as Klyve et al. (2023), Solar Energy 255.

Fetch:  uv run python -m mmbid.ingest.frost 2025-01-01 2026-12-01

Timestamps: Frost labels a 1-min mean by its reference time. We treat it as the start of the minute; at 15-min
aggregation a one-minute ambiguity shifts quarter means by at most 1/15 of an interval.
"""
import base64
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from mmbid import paths

STATION = "SN18700"
LAT, LON, ELEV = 59.9423, 10.72, 94.0
RAW = paths.RAW / "frost" / STATION
URL = "https://frost.met.no/observations/v0.jsonld"
GHI = "mean(surface_downwelling_shortwave_flux_in_air PT1M)"
TEMP = "air_temperature"


def _client_id() -> str:
    cid = os.environ.get("FROST_CLIENT_ID")
    env = paths.ROOT / ".env"
    if not cid and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("FROST_CLIENT_ID="):
                cid = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not cid:
        raise RuntimeError("FROST_CLIENT_ID missing (set it in .env)")
    return cid


def _get(element: str, a: pd.Timestamp, b: pd.Timestamp, extra: dict | None = None) -> list[dict]:
    q = {"sources": STATION, "elements": element,
         "referencetime": f"{a:%Y-%m-%dT%H:%M}/{b:%Y-%m-%dT%H:%M}", **(extra or {})}
    req = urllib.request.Request(f"{URL}?{urllib.parse.urlencode(q)}")
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{_client_id()}:".encode()).decode())
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["data"]
        except urllib.error.HTTPError as e:
            if e.code == 404:  # Frost: no data in the window
                return []
            if attempt == 4:
                raise
        except Exception:
            if attempt == 4:
                raise
        time.sleep(10 * (attempt + 1))
    return []


def _frame(data: list[dict], col: str, level: float | None = None) -> pd.DataFrame:
    rows = []
    for d in data:
        for o in d["observations"]:
            if level is not None and o.get("level", {}).get("value") != level:
                continue
            rows.append((d["referenceTime"], o["value"], o.get("qualityCode")))
    df = pd.DataFrame(rows, columns=["ts", col, f"qc_{col}"])
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    return df.drop_duplicates("ts").set_index("ts")


def fetch(start: str, end: str) -> None:
    """Month by month; complete months already on disk are skipped."""
    RAW.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").floor("h")
    for m in pd.period_range(start, end, freq="M"):
        f = RAW / f"{m}.parquet"
        a = m.start_time.tz_localize("UTC")
        b = min((m + 1).start_time.tz_localize("UTC"), now)
        if b <= a or (f.exists() and (m + 1).start_time.tz_localize("UTC") <= now):
            continue
        ghi = _frame(_get(GHI, a, b), "ghi")
        temp = _frame(_get(TEMP, a, b, {"timeresolutions": "PT10M"}), "temp", level=2.0)
        df = ghi.join(temp["temp"], how="outer").astype({"ghi": float, "temp": float})
        df.to_parquet(f)
        print(f"frost {m}: {ghi['ghi'].notna().sum()} ghi, {temp['temp'].notna().sum()} temp", flush=True)


def load_raw() -> pd.DataFrame:
    df = pd.concat(pd.read_parquet(f) for f in sorted(RAW.glob("*.parquet")))
    return df[~df.index.duplicated(keep="last")].sort_index()


def quarter_hour(raw: pd.DataFrame, min_minutes: int = 12) -> pd.DataFrame:
    """1-min GHI -> 15-min means (labelled by interval start), with the Long & Dutton (2010) plausibility limits
    used by Klyve et al. (2023): -4 W/m2 < G < 1.5 * 1360 * cos(z)^1.2 + 100 when the sun is up. A quarter needs
    at least `min_minutes` valid minutes. Night quarters are 0. Temperature: 15-min mean, interpolated."""
    import pvlib

    g = raw["ghi"].dropna()
    if "qc_ghi" in raw:
        g = g[raw["qc_ghi"].reindex(g.index).fillna(0) <= 3]  # MET quality codes 0-3 = usable
    z = pvlib.solarposition.get_solarposition(g.index + pd.Timedelta(seconds=30), LAT, LON)["apparent_zenith"]
    z.index = g.index
    cosz = np.cos(np.radians(z.clip(upper=90)))
    up = z < 90
    upper = 1.5 * 1360 * cosz ** 1.2 + 100
    bad = up & ((g > upper) | (g < -4))
    g = g.mask(~up, 0.0).clip(lower=0)[~bad]
    grp = g.groupby(g.index.floor("15min"))
    ghi = grp.mean().where(grp.count() >= min_minutes)
    t = raw["temp"].dropna()
    temp = t.groupby(t.index.floor("15min")).mean()
    idx = pd.date_range(ghi.index.min(), ghi.index.max(), freq="15min")
    temp = temp.reindex(idx.union(temp.index)).interpolate(limit=8).reindex(idx)
    return pd.DataFrame({"ghi": ghi.reindex(idx), "temp": temp}, index=idx)


if __name__ == "__main__":
    fetch(sys.argv[1], sys.argv[2])
