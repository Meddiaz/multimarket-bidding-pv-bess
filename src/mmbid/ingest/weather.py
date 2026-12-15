"""PV capacity factor per quarter-hour for one NO1 site: data/market/pv.parquet.

Default pair (since 3 Dec 2026, design_rationale entry 16), both through the same chain `pv_from_ghi`:
- `forecast_d2_06z` (G^F): ECMWF IFS HRES 9 km, the D-2 06 UTC run (mmbid.ingest.ifs_runs; disseminated by
  12:12 UTC D-2), issued before every gate incl. FCR-N D-2. Alternative: `forecast_00z`, the D-1 00 UTC run (before
  the DA gate only; used by the 3 Dec 2026 *_pv00z runs).
- `actual_station` (G): measured GHI at Oslo-Blindern (mmbid.ingest.frost); gaps up to 3 h filled by interpolating
  the clear-sky index, longer gaps stay NaN.
Chain (as Klyve et al. 2023): 15-min GHI -> DISC decomposition -> Perez POA (tilt 40°, south, albedo 0.2) -> SAPM cell
temperature (wind 1 m/s) -> PVWatts DC (DC/AC 1.2, -0.4 %/K, 10 % losses) -> inverter 96 %, clipped at AC rating.
Output is per MW AC installed (capacity factor).

Legacy columns, kept so runs before Dec 2026 stay reproducible (frozen raw files, no longer fetched):
`forecast` (Previous Runs API `_previous_day1`, IFS 0.25°, Open-Meteo's own DNI/DHI; leaks post-gate runs into day-D
daylight hours), `actual` (Historical Forecast API proxy, the forecast model checking itself) and `actual_sat`
(Meteosat, comparison only). Raw data/raw/openmeteo/{actuals,day1} came from scripts/fetch_v1_sources.py.
"""
import shutil

import numpy as np
import pandas as pd
import pvlib

from mmbid import paths
from mmbid.ingest import frost, ifs_runs, satellite
from mmbid.schemas import Dataset
from mmbid.store import register_dataset

RAW = paths.RAW / "openmeteo"
V1_RAW = paths.ROOT / "archive" / "modelling_v1" / "bess-multimarket" / "data" / "raw" / "openmeteo"
V1_DIRS = {"actuals": "actuals_ecmwf_ifs025_59.91_10.75_t40_a0", "day1": "day1_ecmwf_ifs025_59.91_10.75_t40_a0"}
LAT, LON, TILT, AZIMUTH = 59.91, 10.75, 40.0, 180.0
SAPM = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_polymer"]
CENTRE = pd.Timedelta(minutes=7.5)
INTERVAL_ENDING_SHIFT = pd.Timedelta(minutes=-30)  # radiation = mean over the preceding hour


def sync_from_v1() -> None:
    """Legacy columns only: copy raw files from the archived v1 fetchers if that directory is still present."""
    if not V1_RAW.exists():
        return
    for kind, src in V1_DIRS.items():
        for f in sorted((V1_RAW / src).glob("*.parquet")):
            dst = RAW / kind / f.name
            if not dst.exists() or dst.stat().st_mtime < f.stat().st_mtime:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)


def _interp(s: pd.Series, grid: pd.DatetimeIndex, shift=pd.Timedelta(0)) -> pd.Series:
    s = s.dropna().sort_index()
    x = (s.index + shift).as_unit("ns").asi8.astype(float)
    return pd.Series(np.interp((grid + CENTRE).as_unit("ns").asi8.astype(float), x, s.to_numpy()), index=grid)


def pv_capacity_factor(w: pd.DataFrame) -> pd.Series:
    """Hourly NWP weather (radiation interval-ending) -> 15-min capacity factor."""
    grid = pd.date_range(w.index.min(), w.index.max() + pd.Timedelta(hours=1), freq="15min", inclusive="left")
    rad = {c: _interp(w[c], grid, INTERVAL_ENDING_SHIFT) for c in RAD_COLS}
    return _pv_from_quarters(grid, rad, _interp(w["temperature_2m"], grid))


def pv_capacity_factor_sat(q: pd.DataFrame, temp: pd.Series) -> pd.Series:
    """15-min satellite irradiance means (labelled by interval start) -> capacity factor; NaN where data is missing."""
    rad = {c: q[c] for c in RAD_COLS}
    cf = _pv_from_quarters(q.index, rad, temp.reindex(q.index))
    return cf.where(q["shortwave_radiation"].notna())


def pv_from_ghi(ghi: pd.Series, temp: pd.Series) -> pd.Series:
    """15-min GHI means (labelled by interval start) + 2 m air temperature -> capacity factor; NaN where GHI is NaN.
    Only GHI is used, so DNI comes from the DISC model (max zenith 86.3 deg) and DHI from closure (Klyve et al. 2023).
    Forecast and measurement go through this same function, so the chain's own errors cancel in G - G^F to first
    order (not exactly: the chain is nonlinear, e.g. DISC/Perez amplify GHI differences at low sun)."""
    grid = ghi.index
    pos = pvlib.solarposition.get_solarposition(grid + CENTRE, LAT, LON)
    pos.index = grid
    g = ghi.fillna(0)
    centre = grid + CENTRE
    zen = pd.Series(pos["apparent_zenith"].to_numpy(), index=centre)
    dni = pvlib.irradiance.disc(pd.Series(g.to_numpy(), index=centre), zen, centre, max_zenith=86.3)["dni"]
    dni.index = grid
    dhi = (g - dni * np.cos(np.radians(pos["apparent_zenith"]))).clip(lower=0)
    rad = {"shortwave_radiation": g, "direct_normal_irradiance": dni.fillna(0), "diffuse_radiation": dhi}
    cf = _pv_from_quarters(grid, rad, temp.reindex(grid).interpolate(limit_direction="both"))
    return cf.where(ghi.notna())


def fill_gaps(ghi: pd.Series, max_quarters: int = 12) -> pd.Series:
    """Fill station gaps of at most `max_quarters` by linear interpolation of the clear-sky index (Haurwitz clear sky),
    so a missing quarter does not drop the day. Gaps are short (0.5 % of daylight quarters, longest 11 quarters)."""
    pos = pvlib.solarposition.get_solarposition(ghi.index + CENTRE, LAT, LON)
    cs = pvlib.clearsky.haurwitz(pd.Series(pos["apparent_zenith"].to_numpy(), index=ghi.index))["ghi"]
    kt = (ghi / cs.where(cs > 10)).clip(0, 1.5)
    kt = kt.where(cs > 10, 0.0)  # night: known (0), so interpolation stops at sunrise/sunset
    gap = ghi.isna()
    filled = kt.interpolate(limit=max_quarters, limit_area="inside") * cs.where(cs > 10, 0.0)
    run = (gap != gap.shift()).cumsum()
    short = gap & (gap.groupby(run).transform("size") <= max_quarters)
    return ghi.where(~short, filled)


def pv_capacity_factor_station(st: pd.DataFrame) -> pd.Series:
    """Measured 15-min GHI + air temperature (frost.quarter_hour) -> capacity factor, short gaps filled."""
    return pv_from_ghi(fill_gaps(st["ghi"]), st["temp"])


def pv_capacity_factor_ifs(w: pd.DataFrame) -> pd.Series:
    """Hourly IFS run (ifs_runs.load_raw: ghi interval-ending, temp instantaneous) -> 15-min capacity factor."""
    grid = pd.date_range(w.index.min() - pd.Timedelta(hours=1), w.index.max(), freq="15min", inclusive="left")
    return pv_from_ghi(_interp(w["ghi"], grid, INTERVAL_ENDING_SHIFT), _interp(w["temp"], grid))


RAD_COLS = ("shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation")


def _pv_from_quarters(grid: pd.DatetimeIndex, rad: dict[str, pd.Series], temp: pd.Series) -> pd.Series:
    pos = pvlib.solarposition.get_solarposition(grid + CENTRE, LAT, LON)
    pos.index = grid
    sun = pos["apparent_elevation"] > 0
    rad = {c: s.fillna(0).clip(lower=0).where(sun, 0.0) for c, s in rad.items()}
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=TILT, surface_azimuth=AZIMUTH, solar_zenith=pos["apparent_zenith"], solar_azimuth=pos["azimuth"],
        dni=rad["direct_normal_irradiance"], ghi=rad["shortwave_radiation"], dhi=rad["diffuse_radiation"],
        dni_extra=pvlib.irradiance.get_extra_radiation(grid),
        airmass=pvlib.atmosphere.get_relative_airmass(pos["apparent_zenith"]), albedo=0.2, model="perez",
    )["poa_global"].fillna(0).clip(lower=0).where(sun, 0.0)
    t_cell = pvlib.temperature.sapm_cell(poa, temp, 1.0, **SAPM)
    pdc = np.clip(pvlib.pvsystem.pvwatts_dc(poa, t_cell, pdc0=1.2, gamma_pdc=-0.004) * 0.9, 0, None)
    pac = pvlib.inverter.pvwatts(np.asarray(pdc), pdc0=1 / 0.96, eta_inv_nom=0.96)
    return pd.Series(np.clip(np.nan_to_num(np.asarray(pac, float)), 0, 1), index=grid)


def _weather(kind: str) -> pd.DataFrame:
    df = pd.concat(pd.read_parquet(f) for f in sorted((RAW / kind).glob("*.parquet")))
    df = df.rename(columns=lambda c: c.removesuffix("_previous_day1"))
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    return df[~df.index.duplicated(keep="last")].sort_index()


def ingest() -> None:
    sync_from_v1()
    wx = _weather("actuals")
    actual, forecast = pv_capacity_factor(wx), pv_capacity_factor(_weather("day1"))
    # rows: where the default pair exists; legacy columns are NaN outside their (frozen) range
    df = pd.DataFrame({"forecast_00z": pv_capacity_factor_ifs(ifs_runs.load_raw()),
                       "actual_station": pv_capacity_factor_station(frost.quarter_hour(frost.load_raw()))}).dropna()
    df["forecast_d2_06z"] = pv_capacity_factor_ifs(ifs_runs.load_raw(lead=2, hour=6)).reindex(df.index)
    df["actual"], df["forecast"] = actual.reindex(df.index), forecast.reindex(df.index)
    sat_q = satellite.quarter_hour(satellite.load_raw())
    df["actual_sat"] = pv_capacity_factor_sat(sat_q, _interp(wx["temperature_2m"], sat_q.index)).reindex(df.index)
    df = df.rename_axis("ts").reset_index()
    register_dataset(Dataset(
        id="pv", title="PV capacity factor, NO1 site (measured PV, day-ahead forecast, legacy variants)",
        description="PV AC output per MW installed: measured GHI at Oslo-Blindern and the ECMWF D-2 06Z forecast "
                    "through one pvlib chain (DISC, Perez, PVWatts); legacy proxy/satellite columns.",
        file="market/pv.parquet",
        source="MET Norway Frost (SN18700); Open-Meteo (ECMWF IFS HRES single runs; legacy: IFS 0.25° previous runs "
               "and historical forecast, EUMETSAT LSA SAF MSG) + pvlib",
        source_url="https://frost.met.no",
        raw=["raw/frost/SN18700/*.parquet", "raw/openmeteo/ifs_d1_00z/*.parquet", "raw/openmeteo/ifs_d2_06z/*.parquet",
             "raw/openmeteo/actuals/*.parquet",
             "raw/openmeteo/day1/*.parquet", "raw/openmeteo/satellite/*.parquet"],
        ingest="mmbid ingest weather", resolution="15min",
        value_columns={"actual_station": "MW/MW (measured GHI at Oslo-Blindern; default G; NaN in gaps > 3 h)",
                       "forecast_00z": "MW/MW (ECMWF IFS HRES D-1 00Z run, lead 24-47 h; before the DA gate only)",
                       "forecast_d2_06z": "MW/MW (ECMWF IFS HRES D-2 06Z run, lead 42-66 h; default G^F, "
                                          "issued before every gate)",
                       "actual": "MW/MW (legacy: ECMWF short-range proxy)",
                       "forecast": "MW/MW (legacy: previous-runs value ~24 h ahead, post-gate runs in daylight)",
                       "actual_sat": "MW/MW (legacy/comparison: satellite irradiance; NaN where missing)"},
        notes=["Default pair (Case.data): actual_station + forecast_d2_06z, same chain: GHI -> DISC -> Perez -> "
               "SAPM -> PVWatts (as Klyve et al. 2023). Fetch: python -m mmbid.ingest.frost <start> <end> "
               "(FROST_CLIENT_ID); python -m mmbid.ingest.ifs_runs <start> <end> 2 6 (D-2 06Z; '1 0' = D-1 00Z).",
               "forecast_d2_06z = D-2 06 UTC run (ECMWF disseminates steps 0-90 at 11:45-12:12 UTC, before the FCR-N "
               "D-2 gate); forecast_00z = D-1 00 UTC run (lead 24-47 h, before the DA gate only); 9 km grid point "
               "59.93 N 10.63 E; Open-Meteo's single-run archive starts late 2024.",
               "actual_station: 1-min pyranometer GHI -> 15-min (>= 12 valid minutes, Long & Dutton QC); gaps <= 3 h "
               "filled by interpolating the clear-sky index; station 2 m temperature.",
               "Legacy (frozen, runs before Dec 2026): 'actual' = stitched short-range forecasts of the same model, "
               "understates forecast error ~3x; 'forecast' = Previous Runs API _previous_day1 with Open-Meteo DNI/DHI; "
               "'actual_sat' = Meteosat LSA SAF MSG (design_rationale entry 16)."],
    ), df)
