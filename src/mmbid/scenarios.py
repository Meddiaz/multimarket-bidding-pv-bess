"""Planning scenario tree: point forecasts + past-only error paths -> stage-wise k-medoids tree (tree.py contract).

Each candidate path j is one past day of the training window. Its forecast errors are added to day D's point
forecasts (FCR D-2, mFRR CM, DA, FCR D-1), and its day-D quantities (mFRR direction and spreads to DA, FCR
activation, PV forecast error) are taken over jointly, so cross-correlations are kept without a model.
PV errors are matched by clock slot or, with `planning.pv_error_map = "daylight"`, by position within the daylight
period (sunrise -> sunset), so a past day with shorter daylight still lends errors to the target day's edge hours.

Information: everything is built at gate 1 (D-2 ~17:00). Training days end at D-2; day-D realisations come only
from days <= D-3. At a later gate g the blocks of stages < g are replaced by their realised values in every
candidate before the reduction, and the mFRR/imbalance prices are recomputed on the realised DA price.

The generator sits behind `ScenarioGenerator`, so a Markov-lattice generator can be plugged in later.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Protocol

import numpy as np
import pandas as pd
import pvlib

from mmbid.case import Case, Market
from mmbid.forecast import LearForecaster, SeriesForecast, forecast_da, forecast_reserve, train_days
from mmbid.market import Day, MarketData, day_hours, day_quarters
from mmbid.tree import DAY_KEYS, STAGE_KEYS, STAGES, Tree

DAYLIGHT = 0.005  # PV capacity factor above which the forecast counts as daylight
CAND_KEYS = ("fcr1", "cm", "da", "fcr2", "s_up", "s_dn", "u_up", "u_dn", "e_n_up", "e_n_down", "e_d_up", "pv")
CM_DIRS = ("up", "down")


def reserve_keys(mk: Market) -> list[tuple]:
    """Reserve price series of the case: FCR per auction (1 = D-2, 2 = D-1) and product, mFRR CM per direction."""
    return ([("fcr", p, 1) for p in mk.fcr_d2_products] + [("fcr", p, 2) for p in mk.fcr_d1_products]
            + [("cm", cd) for cd in CM_DIRS])


class ScenarioGenerator(Protocol):
    """Interface of a planning scenario generator (forecast + residual model -> tree)."""

    def prepare(self, d: date) -> dict: ...

    def tree(self, prep: dict, gate: int, revealed: dict[str, np.ndarray]) -> Tree: ...

    def ev_tree(self, prep: dict, gate: int, revealed: dict[str, np.ndarray], k_sigma: float = 0.0) -> Tree: ...

    def realised(self, d: date, eam_offsets: dict[str, np.ndarray]) -> Tree: ...


# ---------------------------------------------------------------------------------------------- helpers
PV_LAT, PV_LON = 59.9423, 10.72  # PV site (Oslo-Blindern, mmbid.ingest.weather)


def daylight_fraction(quarters: pd.DatetimeIndex) -> np.ndarray:
    """Position of each quarter's centre within the day's daylight period: 0 at sunrise, 1 at sunset (outside (0, 1)
    = night). From the solar hour angle and the sunset hour angle (Spencer 1971 declination and equation of time)."""
    t = quarters + pd.Timedelta(minutes=7.5)
    doy = t.day_of_year
    decl = pvlib.solarposition.declination_spencer71(doy)
    eot = pvlib.solarposition.equation_of_time_spencer71(doy)
    ha = np.radians(pvlib.solarposition.hour_angle(t, PV_LON, eot))
    ha = (ha + np.pi) % (2 * np.pi) - np.pi
    h0 = np.arccos(np.clip(-np.tan(np.radians(PV_LAT)) * np.tan(decl), -1, 1))
    return np.asarray((ha + h0) / (2 * h0), float)


def pv_error_daylight(err: np.ndarray, tau_src: np.ndarray, tau_tgt: np.ndarray) -> np.ndarray:
    """PV error path of a past day mapped onto the target day by daylight fraction (linear interpolation); 0 at
    night."""
    src = (tau_src > 0) & (tau_src < 1)
    o = np.argsort(tau_src[src])
    tgt = (tau_tgt > 0) & (tau_tgt < 1)
    return np.where(tgt, np.interp(tau_tgt, tau_src[src][o], err[src][o]), 0.0)


def add_mfrr_prices(c: dict[str, np.ndarray]) -> None:
    """mFRR marginal prices and the single imbalance price from DA + spreads (in place).

    s_up / s_dn are the activation spreads of the historical day in each direction, whatever the dominating
    direction (mFRR can be activated against it); u_up / u_dn (dominating direction) only pick the imbalance
    price, which is the mFRR price in that direction, or DA without a direction (eSett handbook §7.1)."""
    c["p_up"] = c["da"] + c["s_up"]
    c["p_dn"] = c["da"] - c["s_dn"]
    c["imb"] = np.where(c["u_up"] > 0, c["p_up"], np.where(c["u_dn"] > 0, c["p_dn"], c["da"]))


def revealed_from_day(day: Day, upto_stage: int, market: Market | None = None) -> dict[str, np.ndarray]:
    """Realised blocks fcr1, cm, da, fcr2 of stages <= upto_stage (tree.py shapes without the S axis)."""
    m = market or Market()
    blocks = {
        "fcr1": lambda: np.array([day.fcr[(p, 1)] for p in m.fcr_d2_products]),
        "cm": lambda: np.array([day.cm[c] for c in CM_DIRS]),
        "da": lambda: day.da.copy(),
        "fcr2": lambda: np.array([day.fcr[(p, 2)] for p in m.fcr_d1_products]),
    }
    return {key: blocks[key]() for k in STAGES if k <= min(upto_stage, 4) for key in STAGE_KEYS[k]}


def kmedoids(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 20, d: np.ndarray | None = None,
             ) -> tuple[np.ndarray, np.ndarray]:
    """Simple alternating k-medoids with k-means++ seeding. Returns (medoid row indices, label per row).
    `d` = precomputed distance matrix of x (optional)."""
    if d is None:
        d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    med = [int(rng.integers(len(x)))]
    while len(med) < k:
        dist = d[:, med].min(1)
        if dist.sum() > 0:
            med.append(int(rng.choice(len(x), p=dist**2 / (dist**2).sum())))
        else:  # all remaining rows coincide with a medoid
            med.append(int(rng.choice(np.setdiff1d(np.arange(len(x)), med))))
    med = np.array(med)
    for _ in range(iters):
        lab = d[:, med].argmin(1)
        lab[med] = np.arange(k)  # every medoid labels itself (ties)
        new = np.array([np.flatnonzero(lab == c)[d[np.ix_(lab == c, lab == c)].sum(1).argmin()] for c in range(k)])
        if np.array_equal(new, med):
            break
        med = new
    lab = d[:, med].argmin(1)
    lab[med] = np.arange(k)
    return med, lab


def _standardise(blocks: list[np.ndarray]) -> np.ndarray:
    """Standardise each column; each block gets equal total weight."""
    out = []
    for v in blocks:
        v = v.reshape(len(v), -1)
        sd = v.std(0)
        out.append((v - v.mean(0)) / np.where(sd > 1e-9, sd, 1.0) / np.sqrt(v.shape[1]))
    return np.hstack(out)


def _day_block(c: dict[str, np.ndarray], rows: np.ndarray, da: np.ndarray) -> dict[str, np.ndarray]:
    """Day-D data of candidate rows on top of the DA path `da` (the node's DA)."""
    out = {k: c[k][rows] for k in ("s_up", "s_dn", "u_up", "u_dn", "e_n_up", "e_n_down", "e_d_up", "pv")}
    out["da"] = np.broadcast_to(da, out["pv"].shape)
    add_mfrr_prices(out)
    return out


def _tail_score(c: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """Extremeness of a day: largest mFRR spread to DA (= max |imbalance price - DA|)."""
    return np.maximum(c["s_up"][rows].max(1), c["s_dn"][rows].max(1))


def _unique_distances(x: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix of x computed on its unique rows only (bootstrap pools repeat rows; this avoids
    the (n, n, dim) intermediate of `kmedoids` on a pool of ~1000 rows)."""
    u, inv = np.unique(x, axis=0, return_inverse=True)
    inv = inv.ravel()
    du = np.sqrt(((u[:, None, :] - u[None, :, :]) ** 2).sum(-1))
    return du[np.ix_(inv, inv)]


def reduce_tree(c: dict[str, np.ndarray], branching: list[int], gate: int, seed: int, tail_share: float = 0.0,
                bootstrap: bool = False, stats: dict | None = None,
                ) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """Stage-wise k-medoids from `gate` to stage 5 (branching[k-1] children per stage-k node).

    Default: a node with fewer members than its branching factor gets one child per member, so the tree can have
    fewer than prod(branching) leaves (about 88 candidate days support at most ~88 leaves).

    `bootstrap=True` (empirical bootstrap expansion): before a stage-k node is split, its member multiset is
    topped up to R_k = prod(branching[k-1:]) entries (the leaves requested below it) by drawing from its own
    members with replacement; all original members are kept once. Members are candidate row indices, so a
    drawn copy carries the full source path of that historical day and clustering/probabilities work on the
    multiset (a cluster's probability = its share of entries). Copies of one path are distinct leaves with
    identical data: repeated, not independent, observations. Every node then has >= R_k entries, so it gets
    exactly branching[k-1] non-empty children and the tree has exactly prod(branching[gate-1:]) leaves.
    Resampling stays inside the node's members, so stage-<k fragments and non-anticipativity are unchanged.
    `stats` (optional dict) receives the number of drawn copies.

    Returns (prob (S,), node {k: (S,)}, rows (S, 5) candidate row whose stage-k block scenario s uses).
    """
    if bootstrap and tail_share > 0:
        raise ValueError("bootstrap expansion and tail_share cannot be combined (tail leaves break the exact count)")
    rng = np.random.default_rng(seed)
    n = len(c["da"])
    clusters = [(np.arange(n), 1.0, {}, np.zeros(5, int))]  # (members, prob, {stage: node id}, medoid row per stage)
    counters = dict.fromkeys(STAGES, 0)
    n_drawn = 0
    for k in [k for k in STAGES if k >= gate]:
        nxt = []
        for members, p, nodes, meds in clusters:
            nodes = {**nodes, k: counters[k]}
            counters[k] += 1
            need = int(np.prod(branching[k - 1:]))
            if bootstrap and len(members) < need:
                extra = rng.choice(members, need - len(members), replace=True)
                n_drawn += len(extra)
                members = np.sort(np.concatenate([members, extra]), kind="stable")
            if k == 5:
                day = _day_block(c, members, c["da"][meds[2]])
                feats = [day[key] for key in DAY_KEYS]
            else:
                feats = [c[key][members] for key in STAGE_KEYS[k]]
            pool, tail = np.arange(len(members)), np.array([], int)
            if k == 5 and tail_share > 0 and len(members) > branching[k - 1]:
                n_tail = min(max(1, int(round(tail_share * len(members)))), len(members) - branching[k - 1])
                order = np.argsort(-_tail_score(c, members), kind="stable")
                tail, pool = np.sort(order[:n_tail]), np.sort(order[n_tail:])
            b = min(branching[k - 1], len(pool))
            if b == len(pool):
                med, lab = np.arange(b), np.arange(b)
            elif bootstrap:
                x = _standardise([f[pool] for f in feats])
                med, lab = kmedoids(x, b, rng, d=_unique_distances(x))
            else:
                med, lab = kmedoids(_standardise([f[pool] for f in feats]), b, rng)
            groups = [(pool[med[i]], pool[lab == i]) for i in range(b)] + [(t, np.array([t])) for t in tail]
            for m, sub in groups:
                row = meds.copy()
                row[k - 1:] = members[m]  # later stages inherit until overwritten
                nxt.append((members[sub], p * len(sub) / len(members), nodes, row))
        clusters = nxt
    prob = np.array([cl[1] for cl in clusters])
    node = {k: np.array([cl[2][k] for cl in clusters]) for k in STAGES if k >= gate}
    rows = np.array([cl[3] for cl in clusters])
    if stats is not None:
        stats["bootstrap_draws"] = n_drawn
    return prob / prob.sum(), node, rows


def tree_stats(rows: np.ndarray, gate: int, branching: list[int]) -> dict:
    """Leaf counts and source-path diversity of a tree built at `gate` (rows from `reduce_tree`).

    unique_paths = distinct leaf source paths (candidate rows of stages gate..5; identical paths give identical
    scenario data); unique_leaf_days = distinct day-D source days; duplication = leaves / unique_paths.
    """
    path = rows[:, gate - 1:]
    n_paths = len(np.unique(path, axis=0))
    return {"nominal_leaves": int(np.prod(branching[gate - 1:])), "leaves": len(rows), "unique_paths": n_paths,
            "unique_leaf_days": len(np.unique(rows[:, 4])), "duplication": len(rows) / n_paths}


def _eam_offsets(spreads: np.ndarray, n: int) -> np.ndarray:
    """n evenly spaced quantiles (5 %..95 %) of positive spreads, strictly positive and strictly increasing."""
    pos = spreads[spreads > 1e-6]
    q = np.quantile(pos, np.linspace(0.05, 0.95, n)) if len(pos) else np.linspace(1.0, 10.0, n)
    q = np.maximum(np.round(q, 2), 0.01)
    for i in range(1, n):
        q[i] = max(q[i], q[i - 1] + 0.01)
    return q


def draw_day(hist: list[date], d: date, r: int) -> date:
    """Simulated-day test: the candidate day that happens in round r >= 1. One permutation per D, so every policy
    gets the same day and no day is drawn twice for the same D."""
    return hist[np.random.default_rng(d.toordinal()).permutation(len(hist))[r - 1]]


# ---------------------------------------------------------------------------------------------- generator
class ScenarioBuilder:
    """Historical-error-path generator: candidates for day D once (gate 1), the tree at each gate."""

    def __init__(self, md: MarketData, case: Case, n_jobs: int = -1):
        self.md, self.case = md, case
        self._day_cache: dict[date, Day | None] = {}
        self._forecaster: LearForecaster | None = None
        self.n_jobs = n_jobs

    @property
    def forecaster(self) -> LearForecaster:
        if self._forecaster is None:
            self._forecaster = LearForecaster(self.md, tuple(self.case.forecast.lear_windows), n_jobs=self.n_jobs)
        return self._forecaster

    def warm_up(self, days: list[date]) -> None:
        """Compute the stored LEAR forecasts every day in `days` needs (its own and its training days'), in parallel.
        Call once before splitting days over worker processes, so the workers only read the cache."""
        if self.case.forecast.method != "lear":
            return
        w = self.case.window
        need = {t for d in days for t in (d, *train_days(d, w.days, w.data_start, lag=2))}
        self.forecaster.ensure(["da", *reserve_keys(self.case.market)], sorted(need))

    def past_day(self, j: date) -> Day | None:
        if j not in self._day_cache:
            try:
                self._day_cache[j] = self.md.day(j)
            except ValueError:
                self._day_cache[j] = None
        return self._day_cache[j]

    @staticmethod
    def _slots(values: np.ndarray, day: Day, per_day: int) -> np.ndarray:
        return MarketData.slots(pd.Series(values, index=day.quarters if len(values) == day.n_q else day.hours),
                                [day.date], per_day)[0]

    def prepare(self, d: date, exclude: date | None = None) -> dict:
        """Forecasts and candidate paths for day D, using only information available at D-2. `exclude` drops one
        candidate day (simulated-day test): its path, PV error and activation spreads."""
        case, md, mk = self.case, self.md, self.case.market
        days = train_days(d, case.window.days, case.window.data_start, lag=2)
        res_keys = reserve_keys(mk)
        res: dict[tuple, SeriesForecast] = {}
        if case.forecast.method == "lear":
            # point forecasts of D and of every training day, each made at its own gate 1; errors out of sample
            fc = self.forecaster
            fc.ensure(["da", *res_keys], [d, *days])
            da_fc = fc.series_forecast("da", d, days)
            for key in res_keys:
                res[key] = fc.series_forecast(key, d, days)
        else:
            da_fc = forecast_da(md, d, days)
            # reserve models take the DA price as a feature: train on the in-sample LEAR fit (realised z minus its
            # residual), not on realised DA, since only the DA forecast is known when predicting at D-2
            z_fit = np.arcsinh(MarketData.slots(md.da, days, 96) / da_fc.scale) - da_fc.z_errors
            da_hourly = {t: (np.sinh(z) * da_fc.scale).reshape(24, 4).mean(1) for t, z in zip(days, z_fit, strict=True)}
            da_hourly[d] = da_fc.point.reshape(24, 4).mean(1)
            for key in res_keys:
                res[key] = forecast_reserve(md, key, d, days, da_hourly)

        Q, H = day_quarters(d), day_hours(d)  # no observation of day D is read here
        pv_fc = md.pv_fc.reindex(Q).to_numpy(float)
        if np.isnan(pv_fc).any():
            raise ValueError(f"{d}: missing PV forecast")
        hist = [j for j in days if j <= d - timedelta(days=3) and j != exclude and self.past_day(j) is not None]
        pv_mw = case.asset.pv_mw
        light = pv_fc > DAYLIGHT
        by_daylight = case.planning.pv_error_map == "daylight"
        tau = daylight_fraction(Q) if by_daylight else None

        def hourly(key, j_idx):
            return MarketData.from_slots(res[key].scenario(j_idx).clip(0), H)

        cands: dict[str, list] = {k: [] for k in CAND_KEYS}
        pv_err, sp_up, sp_dn = [], [], []
        for j in hist:
            ji, pj = days.index(j), self.past_day(j)
            cands["fcr1"].append(np.array([hourly(("fcr", p, 1), ji) for p in mk.fcr_d2_products]))
            cands["cm"].append(np.array([hourly(("cm", cd), ji) for cd in CM_DIRS]))
            cands["da"].append(MarketData.from_slots(
                np.clip(da_fc.scenario(ji), mk.da_price_min, mk.da_price_max), Q))
            cands["fcr2"].append(np.array([hourly(("fcr", p, 2), ji) for p in mk.fcr_d1_products]))
            sl = {k: self._slots(v, pj, 96) for k, v in {
                "u_up": pj.u_up, "u_dn": pj.u_dn, "s_up": pj.p_up - pj.da, "s_dn": pj.da - pj.p_dn,
                "pv_err": pj.pv - pj.pv_fc, **pj.e}.items()}
            sl = {k: MarketData.from_slots(v, Q) for k, v in sl.items()}
            u_up, u_dn = (sl["u_up"] > 0.5).astype(float), (sl["u_dn"] > 0.5).astype(float)
            cands["u_up"].append(u_up)
            cands["u_dn"].append(u_dn)
            cands["s_up"].append(np.maximum(sl["s_up"], 0))  # activation spreads in both directions (add_mfrr_prices)
            cands["s_dn"].append(np.maximum(sl["s_dn"], 0))
            if by_daylight:
                e_pv = pv_error_daylight(pj.pv - pj.pv_fc, daylight_fraction(pj.quarters), tau)
            else:
                e_pv = np.where(light, sl["pv_err"], 0)
            cands["pv"].append(pv_mw * np.clip(pv_fc + e_pv, 0, 1))
            for k in ("e_n_up", "e_n_down", "e_d_up"):
                cands[k].append(sl[k])
            pv_err.append(e_pv if by_daylight else
                          MarketData.from_slots(
                              self._slots(np.where(pj.pv_fc > DAYLIGHT, pj.pv - pj.pv_fc, 0), pj, 96), Q))
            sp_up.append(pj.p_up - pj.da)  # _eam_offsets keeps the positive (activated) spreads
            sp_dn.append(pj.da - pj.p_dn)

        sigma_pv = pv_mw * np.array(pv_err).std(0) * light
        eam = {"up": np.array(mk.eam_offsets_up, float) if mk.eam_offsets_up is not None
               else _eam_offsets(np.concatenate(sp_up), mk.eam_grid_points),
               "dn": np.array(mk.eam_offsets_dn, float) if mk.eam_offsets_dn is not None
               else _eam_offsets(np.concatenate(sp_dn), mk.eam_grid_points)}
        point = {
            "fcr1": np.array([MarketData.from_slots(res[("fcr", p, 1)].point, H) for p in mk.fcr_d2_products]),
            "cm": np.array([MarketData.from_slots(res[("cm", cd)].point, H) for cd in CM_DIRS]),
            "da": MarketData.from_slots(np.clip(da_fc.point, mk.da_price_min, mk.da_price_max), Q),
            "fcr2": np.array([MarketData.from_slots(res[("fcr", p, 2)].point, H) for p in mk.fcr_d1_products]),
        }
        return {
            "date": d, "candidates": {k: np.array(v) for k, v in cands.items()}, "point": point,
            "days": days, "hist_days": hist, "da_forecast": da_fc, "reserves": res,
            "hq": np.searchsorted(H, Q, side="right") - 1, "pv_fc": pv_mw * pv_fc,
            "sigma_pv": sigma_pv, "eam_offsets": eam,
        }

    @staticmethod
    def _overwrite(c: dict[str, np.ndarray], revealed: dict[str, np.ndarray], gate: int) -> None:
        allowed = {key for k in STAGES if k < gate for key in STAGE_KEYS[k]}
        for k, v in revealed.items():
            if k not in allowed:
                raise ValueError(f"key {k} is not revealed before gate {gate}")
            c[k] = np.broadcast_to(np.asarray(v, float), c[k].shape).copy()

    def tree(self, prep: dict, gate: int, revealed: dict[str, np.ndarray]) -> Tree:
        """Tree for gate `gate` (1..5); `revealed` holds the realised blocks of stages < gate."""
        pl = self.case.planning
        c = {k: v.copy() for k, v in prep["candidates"].items()}
        self._overwrite(c, revealed, gate)
        stats: dict = {}
        branching = list(pl.branching)
        if pl.root_branching is not None:
            branching[gate - 1] = pl.root_branching
        if pl.fan_from is not None and gate >= pl.fan_from:
            branching[gate - 1:] = [len(c["da"])] + [1] * (len(STAGES) - gate)
        prob, node, rows = reduce_tree(c, branching, gate, pl.seed, pl.tail_share, pl.bootstrap_expand, stats)
        data = {key: c[key][rows[:, k - 1]] for k in (1, 2, 3, 4) for key in STAGE_KEYS[k]}
        data.update({k: v for k, v in _day_block(c, rows[:, 4], data["da"]).items() if k in DAY_KEYS})
        hist = prep["hist_days"]
        meta = {"n_candidates": len(hist), "branching": branching, "tail_share": pl.tail_share,
                "candidate_days": hist, "leaf_days": [hist[r] for r in rows[:, 4]], "date": prep["date"],
                **tree_stats(rows, gate, branching), "bootstrap_expand": pl.bootstrap_expand,
                "bootstrap_draws": stats["bootstrap_draws"]}
        return Tree(prob, node, data, prep["hq"], prep["pv_fc"], prep["eam_offsets"], gate, meta)

    def ev_tree(self, prep: dict, gate: int, revealed: dict[str, np.ndarray], k_sigma: float = 0.0,
                prices: dict[str, np.ndarray] | None = None) -> Tree:
        """Deterministic tree (one scenario): point forecasts of the auction prices (Planning.d_prices:
        "scenario_mean" = candidate mean), and for day D the medoid candidate day (decisions.md R).

        Day D is one real historical day (the candidate closest to all others, on the same standardised features
        as the stage-5 clustering), placed on the point/revealed DA path. Averaging day-D quantities instead would
        regulate every quarter both up and down at once, and the model would earn both mFRR spreads with zero net
        energy (found on 2026-03-03). PV = max(base - k_sigma * sigma_pv, 0), base = Planning.d_pv (mean of the PV
        candidates by default). `prices` replaces the forecast of the closing auction (Planning.ev_curves).
        """
        c = prep["candidates"]
        mean = self.case.planning.d_prices == "scenario_mean"
        data = {k: c[k].mean(0) if mean else v.copy() for k, v in prep["point"].items()}
        self._overwrite(data, revealed, gate)
        data.update(prices or {})
        rows = np.arange(len(c["da"]))
        day = _day_block(c, rows, data["da"])
        x = _standardise([day[key] for key in DAY_KEYS])
        med = int(np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)).sum(1).argmin())
        data.update({k: day[k][med] for k in DAY_KEYS if k != "pv"})
        d_pv = self.case.planning.d_pv
        base = c["pv"].mean(0) if d_pv == "scenario_mean" else prep["pv_fc"]  # see Planning.d_pv
        data["pv"] = np.maximum(base - k_sigma * prep["sigma_pv"], 0.0)
        return Tree.single(data, prep["hq"], prep["pv_fc"], prep["eam_offsets"], gate,
                           {"ev": True, "medoid_day": prep["hist_days"][med], "k_sigma": k_sigma,
                            "d_pv": d_pv, "date": prep["date"]})

    @staticmethod
    def simulated(prep: dict, j: date, eam_offsets: dict[str, np.ndarray]) -> Tree:
        """Candidate path j of `prep` as the day that happens (same shape as `realised`)."""
        c, rows = prep["candidates"], np.array([prep["hist_days"].index(j)])
        data = {k: c[k][rows[0]] for k in ("fcr1", "cm", "da", "fcr2")}
        data.update({k: v[0] for k, v in _day_block(c, rows, data["da"]).items() if k in DAY_KEYS})
        return Tree.single(data, prep["hq"], prep["pv_fc"], eam_offsets, gate=6,
                           meta={"realised": True, "date": prep["date"], "sim_day": j})

    def realised(self, d: date, eam_offsets: dict[str, np.ndarray]) -> Tree:
        """The realised day D as a one-scenario tree with every stage revealed (gate 6, no decision nodes)."""
        day, pv_mw = self.md.day(d), self.case.asset.pv_mw
        data = revealed_from_day(day, 4, self.case.market)
        data.update(p_up=day.p_up, p_dn=day.p_dn, imb=day.imb, u_up=day.u_up, u_dn=day.u_dn, pv=pv_mw * day.pv,
                    **day.e)
        return Tree.single(data, day.hq, pv_mw * day.pv_fc, eam_offsets, gate=6, meta={"realised": True, "date": d})

