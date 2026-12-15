"""All market data of one bidding zone, aligned on UTC quarter-hours and hours, with day-level accessors.

Days are local (Europe/Oslo) calendar days. A day has 92/96/100 quarters and 23/24/25 hours. For the forecast
models, days are also represented as fixed-length "slot" vectors (96 quarters / 24 hours of local time; the
extra autumn hour is averaged, the missing spring hour is interpolated).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property

import numpy as np
import pandas as pd

from mmbid.store import read_dataset

TZ = "Europe/Oslo"
DT = 0.25  # h per quarter


def day_quarters(d: date) -> pd.DatetimeIndex:
    start, end = pd.Timestamp(d, tz=TZ), pd.Timestamp(d + timedelta(days=1), tz=TZ)  # local midnights (DST-safe)
    return pd.date_range(start, end, freq="15min", inclusive="left").tz_convert("UTC")


def day_hours(d: date) -> pd.DatetimeIndex:
    q = day_quarters(d)
    return q[q.minute == 0]


@dataclass
class Day:
    """Realised data of one delivery day (arrays over the day's quarters Q or hours H)."""

    date: date
    quarters: pd.DatetimeIndex
    hours: pd.DatetimeIndex
    hq: np.ndarray  # hour index of each quarter
    da: np.ndarray  # EUR/MWh
    p_up: np.ndarray  # marginal mFRR up activation price (= DA if no up activation), whatever the direction
    p_dn: np.ndarray  # marginal mFRR down activation price (= DA if no down activation)
    u_up: np.ndarray  # 1 if the dominating direction (eSett, net balancing energy) is up: sets the imbalance price
    u_dn: np.ndarray
    imb: np.ndarray  # single imbalance price
    pv: np.ndarray  # PV capacity factor, realised
    pv_fc: np.ndarray  # PV capacity factor, day-ahead forecast
    e: dict[str, np.ndarray]  # FCR activation per MW: e_n_up, e_n_down, e_d_up
    fcr: dict[tuple[str, int], np.ndarray]  # (product, auction 1=D-2 / 2=D-1) -> EUR/MW/h per hour
    cm: dict[str, np.ndarray]  # "up"/"down" -> EUR/MW/h per hour

    @property
    def n_q(self) -> int:
        return len(self.quarters)

    @property
    def n_h(self) -> int:
        return len(self.hours)


class MarketData:
    def __init__(self, area: str = "NO1", pv_actual: str = "actual_station", pv_forecast: str = "forecast_d2_06z"):
        self.area = area
        self.da = read_dataset("da_price", area=area).set_index("ts")["price"]
        imb = read_dataset("imbalance", area=area).set_index("ts")
        self.imbalance = imb
        pv = read_dataset("pv").set_index("ts")
        # realised PV and forecast (Case.data). Station gaps <= 3 h are filled at ingest; longer gaps (rare) fall back
        # to the satellite and then the ECMWF proxy, so a missing quarter does not drop the whole day.
        self.pv = pv[pv_actual] if pv_actual == "actual" else \
            pv[pv_actual].fillna(pv["actual_sat"]).fillna(pv["actual"])
        self.pv_fc = pv[pv_forecast]
        self.act = read_dataset("fcr_activation").set_index("ts")
        fcr = read_dataset("fcr", area=area)
        fcr["a"] = fcr.auction.map({"D-2": 1, "D-1": 2})
        fcr["product"] = fcr["product"].map({"FCR-N": "N", "FCR-D": "DU"})  # FCR-D in the data is FCR-D up
        # FCR-D: published price even without volume; missing price = nothing cleared -> 0
        self.fcr = fcr.pivot_table(index="ts", columns=["product", "a"], values="price").fillna(0.0)
        cm = read_dataset("mfrr_cm", area=area)
        self.cm = cm.pivot_table(index="ts", columns="direction", values="price").rename(columns=str.lower)

    # ------------------------------------------------------------------ availability
    @cached_property
    def last_complete_day(self) -> date:
        """Last local day for which every series is complete."""
        ends = [self.da.index.max(), self.imbalance.index.max(), self.pv.index.max(), self.act.index.max(),
                self.fcr.index.max(), self.cm.index.max()]
        end = min(ends).tz_convert(TZ)
        last = end.date()
        return last if end.hour >= 23 else last - timedelta(days=1)

    # ------------------------------------------------------------------ day access
    def day(self, d: date) -> Day:
        q, h = day_quarters(d), day_hours(d)
        imb = self.imbalance.reindex(q)
        direction = imb["direction"].fillna(0).to_numpy()
        da = self.da.reindex(q).to_numpy(float)
        u_up, u_dn = (direction > 0).astype(float), (direction < 0).astype(float)
        # mFRR is also activated (and paid) against the dominating direction, e.g. down while aFRR makes the net
        # adjustment up (29 % of up-dominated NO1 quarters, Jan-Aug 2026): keep both prices; the direction only selects
        # the imbalance price (eSett handbook §7.1; design_rationale entry 22). Before 3 Dec 2026 the price
        # against the direction was set to DA.
        p_up = np.maximum(imb["up_price"].fillna(imb["imbalance_price"]).to_numpy(float), da)
        p_dn = np.minimum(imb["down_price"].fillna(imb["imbalance_price"]).to_numpy(float), da)
        p_up, p_dn = np.where(np.isnan(p_up), da, p_up), np.where(np.isnan(p_dn), da, p_dn)
        act = self.act.reindex(q)
        fcr = self.fcr.reindex(h)
        out = Day(
            date=d, quarters=q, hours=h, hq=np.searchsorted(h, q, side="right") - 1,
            da=da, p_up=p_up, p_dn=p_dn, u_up=u_up, u_dn=u_dn, imb=imb["imbalance_price"].to_numpy(float),
            pv=self.pv.reindex(q).to_numpy(float), pv_fc=self.pv_fc.reindex(q).to_numpy(float),
            e={k: act[k].to_numpy(float) for k in ("e_n_up", "e_n_down", "e_d_up")},
            fcr={(p, a): fcr[(p, a)].to_numpy(float) if (p, a) in fcr else np.zeros(len(h))
                 for p in ("N", "DU") for a in (1, 2)},
            cm={c: self.cm[c].reindex(h).to_numpy(float) for c in ("up", "down")},
        )
        missing = [k for k, v in {"da": out.da, "imb": out.imb, "pv": out.pv, "pv_fc": out.pv_fc,
                                  "e": out.e["e_n_up"], "fcr N": out.fcr[("N", 1)], "fcr N2": out.fcr[("N", 2)],
                                  "cm up": out.cm["up"], "cm down": out.cm["down"]}.items() if np.isnan(v).any()]
        if missing:
            raise ValueError(f"{d}: missing data in {missing}")
        return out

    def is_complete(self, d: date) -> bool:
        try:
            self.day(d)
            return True
        except ValueError:
            return False

    # ------------------------------------------------------------------ slot matrices for forecasting
    @staticmethod
    def slots(s: pd.Series, days: list[date], per_day: int) -> np.ndarray:
        """(len(days), per_day) matrix of a UTC series by local time-of-day slot."""
        local = s.tz_convert(TZ)
        loc = local[(local.index.date >= days[0]) & (local.index.date <= days[-1])]
        minutes = 24 * 60 // per_day
        slot = (loc.index.hour * 60 + loc.index.minute) // minutes
        df = pd.DataFrame({"d": loc.index.date, "slot": slot, "v": loc.to_numpy()})
        mat = df.pivot_table(index="d", columns="slot", values="v", aggfunc="mean")
        mat = mat.reindex(index=days, columns=range(per_day))
        return mat.interpolate(axis=1, limit_direction="both").to_numpy(float)

    @staticmethod
    def from_slots(values: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
        """Map a slot vector back onto actual UTC times of a day."""
        local = times.tz_convert(TZ)
        minutes = 24 * 60 // len(values)
        return values[(local.hour * 60 + local.minute) // minutes]
