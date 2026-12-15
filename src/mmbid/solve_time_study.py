"""Solution times and the binary test of report section 6.2, as `params.runner: mmbid.solve_time_study:run`.

study: {mode: timing}  planning time per day for EV, SEQ and S on three trees, one variant at a time on the same node.
                       S_1000 has 1 000 distinct scenarios: the bootstrap tree repeats about 80 paths, so noise is
                       added per node (the same for all leaves that share the revealed data).
study: {mode: milp}    S with charge/discharge binaries in every leaf, per gate: gap at 300 s and at the time limit.
                       Later gates see the bids of the binary model. days: [offset, step] picks every step-th day.
"""
from __future__ import annotations

import dataclasses
import logging
import multiprocessing
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from mmbid import model
from mmbid.backtest import backtest_days, plan_day, setup_day
from mmbid.case import Case
from mmbid.market import MarketData
from mmbid.scenarios import ScenarioBuilder
from mmbid.tree import STAGE_KEYS, STAGE_MARKETS, STAGES, Tree

log = logging.getLogger(__name__)
NOISE = 0.05
VARIANTS = {  # planning model, planning params (S and SEQ without the balanced plan, as in the report)
    "EV": ("D", {"balanced_plan": True}),
    "SEQ": ("SEQ", {"balanced_plan": False}),
    "S_21": ("S", {"balanced_plan": False, "branching": [2, 2, 2, 2, 2]}),
    "S_53": ("S", {"balanced_plan": False}),
    "S_1000_repeated": ("S", {"balanced_plan": False, "branching": [5, 5, 4, 5, 2], "bootstrap_expand": True}),
    "S_1000": ("S", {"balanced_plan": False, "branching": [5, 5, 4, 5, 2], "bootstrap_expand": True}),
}


def distinct(t: Tree, rng: np.random.Generator) -> Tree:
    """Noise on prices and PV, equal within a node, so that non-anticipativity holds and every leaf is different."""
    def z(stage: int, shape: tuple) -> np.ndarray:
        ids = t.node[stage + 1] if stage < 5 else np.arange(t.n)
        return rng.normal(0.0, NOISE, shape)[ids]

    data = dict(t.data)
    for s in STAGES[t.gate - 1:4]:
        for k in STAGE_KEYS[s]:
            data[k] = t.data[k] * (1 + z(s, t.data[k].shape))
    for k in ("p_up", "p_dn", "imb"):  # noise on the spread to DA, so that no activation still means the DA price
        spread = t.data[k] - t.data["da"]
        data[k] = data["da"] + spread * (1 + z(5, spread.shape))
    data["pv"] = np.minimum(t.data["pv"] * (1 + z(5, t.data["pv"].shape)), max(float(t.data["pv"].max()), 0.0))
    return dataclasses.replace(t, data=data)


def n_unique(t: Tree) -> int:
    return len(np.unique(np.concatenate([np.asarray(v).reshape(t.n, -1) for v in t.data.values()], 1), axis=0))


class DistinctBuilder(ScenarioBuilder):
    def tree(self, prep, gate, revealed):
        t = distinct(super().tree(prep, gate, revealed), np.random.default_rng([prep["date"].toordinal(), gate]))
        if gate == 1:
            assert n_unique(t) == t.n, "scenarios are not distinct"
        return t


def _builder(case: Case, cls=ScenarioBuilder) -> ScenarioBuilder:
    return cls(MarketData(case.asset.area, case.data.pv_actual, case.data.pv_forecast), case)


def _guard(fn, d: date, base: dict) -> list[dict]:
    try:
        return fn()
    except Exception as e:  # one bad day must not lose the study
        log.exception("%s failed", d)
        return [{**base, "date": d, "error": f"{type(e).__name__}: {e}"[:400]}]


def timing_days(cfg, name: str, days: list[date]) -> list[dict]:
    policy, pl = VARIANTS[name]
    case = Case.from_run(cfg)
    case = case.model_copy(update={"planning": case.planning.model_copy(update=pl)})
    sb = _builder(case, DistinctBuilder if name == "S_1000" else ScenarioBuilder)

    def one(d):
        cd = case.for_day(d)
        prep, real = setup_day(sb, cd, d)
        _, diag = plan_day(sb, cd, prep, real, policy)
        log.info("%s %s: %.1f s", name, d, diag["solve_time_s"])
        return [{"date": d, "variant": name, "solve_time_s": diag["solve_time_s"], "leaves": diag.get("leaves"),
                 "unique": diag.get("unique_paths") if name != "S_1000" else diag.get("leaves")}]
    return [r for d in days for r in _guard(lambda d=d: one(d), d, {"variant": name})]


def gap_at(text: str, limit: float) -> float:
    """Last gap (%) a Gurobi MIP log reports at or before `limit` seconds; nan if there was no incumbent."""
    rows = [(float(g), int(s)) for g, s in re.findall(r"\s(\d+(?:\.\d+)?)%\s+\S+\s+(\d+)s", text)]
    rows = [g for g, s in rows if s <= limit]
    return rows[-1] if rows else float("nan")


def milp_days(cfg, name: str, days: list[date]) -> list[dict]:
    case = Case.from_run(cfg)
    limit = float(cfg.params["study"]["time_limit"])
    sb = _builder(case)

    def one(d):
        cd = case.for_day(d)
        ci = cd.model_copy(update={"exclusivity": cd.exclusivity.model_copy(update={"leaves": "binary"}),
                                   "mip_time_limit": limit, "mip_gap": 1e-3})
        prep, real = setup_day(sb, cd, d)
        fixed, rows = {}, []
        for g in STAGES:
            tree = sb.tree(prep, g, {k: real.data[k][0] for s in STAGES if s < g for k in STAGE_KEYS[s]})
            lp = model.solve(tree, cd, fixed=fixed, mode="plan")
            with tempfile.TemporaryDirectory() as tmp:
                f = Path(tmp) / "grb.log"
                res = model.solve(tree, ci, fixed=fixed, mode="plan",
                                  params={"OutputFlag": 1, "LogToConsole": 0, "LogFile": str(f)})
                text = f.read_text() if f.exists() else ""
            rows.append({"date": d, "variant": name, "gate": g, "leaves": tree.n, "lp_obj": lp.objective,
                         "lp_time_s": lp.solve_time, "obj": res.objective, "gap": res.mip_gap, "gap300_pct": gap_at(text, 300),
                         "solve_time_s": res.solve_time, "relaxed": res.relaxed})
            log.info("%s gate %d: gap %.4f (300 s: %.3f %%), %.0f s", d, g, res.mip_gap, rows[-1]["gap300_pct"],
                     res.solve_time)
            fixed.update({m: res.bid(m, 0) for m in STAGE_MARKETS[g] if m in res.bids})
        return rows
    return [r for d in days for r in _guard(lambda d=d: one(d), d, {"variant": name})]


def _log_setup() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(message)s")
    logging.getLogger("gurobipy").setLevel(logging.WARNING)


def run(cfg) -> tuple[pd.DataFrame, None]:
    _log_setup()
    st, workers = cfg.params["study"], int(cfg.params.get("workers", 1))
    offset, step = st.get("days", [0, 1])
    days = backtest_days(cfg)[offset::step]
    fn, names = (timing_days, st.get("variants", list(VARIANTS))) if st["mode"] == "timing" else (milp_days, ["S_binary"])
    rows = []
    for name in names:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_log_setup) as ex:
            for part in [ex.submit(fn, cfg, name, [d]) for d in days]:
                rows += part.result()
    out = pd.DataFrame(rows)
    out["profit_total"] = 0.0  # the run store's summary expects the column; this study has no realised profit
    return out, None


if __name__ == "__main__":  # self-check of the log parser
    s = " 0 0 100.0 0 9 90.0 100.0 11.1% - 12s\nH 5 3 95.0 100.0 5.26% 80.1 250s\n 9 4 1 2 96.0 99.0 3.1% 75 400s\n"
    assert gap_at(s, 300) == 5.26 and gap_at(s, 3600) == 3.1 and np.isnan(gap_at(s, 5))
