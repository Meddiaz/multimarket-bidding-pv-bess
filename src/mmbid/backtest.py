"""Rolling out-of-sample backtest of a planning policy (decisions.md R).

For each day D (independent days: SoC_0 = SoC_T = 50 %):
  1. prepare forecasts and candidate paths with information of D-2 (scenarios.ScenarioBuilder.prepare);
  2. at each gate g = 1..5: build the tree (S, SEQ) or the EV tree (D) with the realised data of the stages
     before g, solve the planning LP with the bids of earlier gates fixed, and submit the root node's curves
     of the markets closing at g;
  3. score: solve the realised day with all bids fixed (penalised slacks), and the perfect-foresight day with
     all markets free (same LP, upper bound).

Policies: S = stochastic coordinated; D = EV tree, capacity and DA volumes submitted price-taking, EAM curves
as planned, PV cut by k·sigma_PV; SEQ = stochastic, each gate optimises only its own markets (later ones off).
"""
from __future__ import annotations

import logging
import multiprocessing
import sys
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from mmbid import kpis, model
from mmbid.bids import Bid
from mmbid.case import Case
from mmbid.market import DT, MarketData, day_quarters
from mmbid.scenarios import ScenarioBuilder, draw_day, revealed_from_day
from mmbid.schemas import RunConfig
from mmbid.tree import STAGE_KEYS, STAGE_MARKETS, STAGES, Tree

log = logging.getLogger(__name__)
PROFIT = ("da", "fcrn2", "fcrn1", "fcrd1", "cm_up", "cm_dn", "eam_up", "eam_dn", "fcr_activation")
COST = ("imbalance", "fees", "degradation", "grid_tariff", "penalty")
PRICE_TAKING = ("fcrn2", "cm_up", "cm_dn", "da", "fcrn1", "fcrd1")  # D: EAM curves are kept as planned


def _price_taking(bid: Bid, res: model.Result, case: Case) -> Bid:
    """Deterministic benchmark: submit the EV award as a price-independent volume (classic EEV)."""
    vol = res.y[bid.market][0]
    if bid.market == "da":
        return Bid.price_taking("da", vol, case.market.da_price_min, case.market.da_price_max)
    return Bid.price_taking(bid.market, vol, 0.0, 1e6)


def ev_curves(sb: ScenarioBuilder, case: Case, prep: dict, g: int, revealed: dict[str, np.ndarray],
              fixed: dict[str, Bid]) -> tuple[dict[str, Bid], list[model.Result]]:
    """Bid curves of the deterministic benchmark at gate g (Planning.ev_curves). The EV problem is solved once per
    price profile of the auction closing at g; per period, the volumes regressed on the price (isotonic, so the
    curve is non-decreasing) give the curve at the price points S uses (quantiles; flat outside them)."""
    mk, key = case.market, STAGE_KEYS[g][0]
    cand = prep["candidates"][key]
    n = mk.da_grid_points if key == "da" else mk.cap_grid_points
    levels = np.quantile(cand, np.linspace(0, 1, n), axis=0)
    trees = [sb.ev_tree(prep, g, revealed, case.planning.k_sigma, prices={key: p})
             for p in (levels if case.planning.ev_curves == "levels" else cand)]
    results = [model.solve(t, case, fixed=fixed, mode="plan") for t in trees]
    out = {}
    for m in STAGE_MARKETS[g]:
        if m not in results[0].bids:
            continue
        price = np.concatenate([model.market_price(t, case, m) for t in trees])  # (profiles, T)
        vol = np.concatenate([r.y[m] for r in results])
        grid = np.quantile(price, np.linspace(0, 1, n), axis=0).T  # (T, n)
        x = np.stack([IsotonicRegression(out_of_bounds="clip").fit(price[:, t], vol[:, t]).predict(grid[t])
                      for t in range(grid.shape[0])])
        x = np.round(x if m == "da" else np.maximum(x, 0), 6)
        if m == "da":  # technical limits as end points, as in model.price_grid
            grid = np.clip(grid, mk.da_price_min + model.JITTER, mk.da_price_max - 1.0)
            grid = np.pad(grid, ((0, 0), (1, 1)), constant_values=((0, 0), (mk.da_price_min, mk.da_price_max)))
            x = np.pad(x, ((0, 0), (1, 1)), mode="edge")
        else:
            grid = np.concatenate([np.minimum(0.0, grid[:, :1] - 1.0), grid], -1)
            x = np.pad(x, ((0, 0), (1, 0)), mode="edge")
        out[m] = Bid(m, model._strict(grid), x)
    return out, results


POLICY_TEXT = {
    "S": "Stochastic, coordinated: one multistage LP over all markets on the scenario tree, re-solved at each gate.",
    "D": "Deterministic benchmark: one-scenario tree (point forecasts + medoid historical day); capacity and DA "
         "volumes submitted price-taking, EAM curves as planned.",
    "SEQ": "Stochastic, sequential: same tree as S, but each gate optimises only the markets closing then (later "
           "markets off; a CM award is reserved as an EAM obligation without EAM revenue).",
}
EXCL_TEXT = {"none": "LP (none)", "cap": "LP with p_ch + p_dis <= P", "sos1": "SOS1", "binary": "binary"}
GATES = {1: "D-2 17:30", 2: "D-1 07:30", 3: "D-1 12:00", 4: "D-1 18:00", 5: "D-1 23:15"}


def describe(cfg: RunConfig) -> dict:
    """Resolved configuration and methods of a run (RunConfig.setup): every value the backtest uses, defaults
    included, grouped by topic. Text fields name the method; numbers are the settings actually used."""
    import gurobipy as gp

    case = Case.from_run(cfg)
    mk, co, pl, w = case.market, case.costs, case.planning, case.window
    policy = cfg.policy.planning
    nominal = int(np.prod(pl.branching))
    return {
        "policy": {"id": policy, "description": POLICY_TEXT.get(policy, ""),
                   "price_taking_markets": list(PRICE_TAKING) if policy == "D" and pl.ev_curves == "none" else [],
                   **({"ev_curves": pl.ev_curves + ": capacity and DA curves from EV re-solved over price profiles "
                                                   "of the closing auction, isotonic per period"}
                      if policy == "D" and pl.ev_curves != "none" else {}),
                   "later_markets_off": policy == "SEQ"},
        "stages": [{"stage": k, "gate": GATES[k], "markets": list(STAGE_MARKETS[k])} for k in STAGES]
        + [{"stage": 6, "gate": "day D", "markets": [], "note": "operation, perfect foresight per leaf"}],
        "forecasting": {
            "made_at": "gate 1 (D-2), information up to D-2",
            "training_window_days": w.days, "data_start": str(w.data_start),
            **({"method": "lear", "lear_windows": list(case.forecast.lear_windows),
                "da_price": "LEAR (Lago et al. 2021), recalibrated daily: one LASSO per quarter slot on all slots of "
                            "D-1, D-2, D-3, D-7 + weekday; median/MAD + asinh scaling; penalty by AIC (LARS); "
                            f"average over {case.forecast.lear_windows}-day calibration windows; no exogenous inputs",
                "reserve_prices": "same LEAR recipe per series (FCR per auction, mFRR CM per direction), per hour; lag "
                                  "days shifted to the latest known auction day; exogenous input = DA forecast of "
                                  "D, D-1, D-7",
                "errors": "out-of-sample errors of the same forecasts on the training days (asinh space), "
                          "as Klæboe et al. (2022)"}
               if case.forecast.method == "lear" else
               {"method": "legacy",
                "da_price": "reduced LEAR: LASSO with BIC per quarter slot on asinh(p/50); same slot D-1, D-2, D-7, "
                            "24 hourly means and mean/min/max of D-1, day-of-week dummies",
                "reserve_prices": "ARX: pooled ridge per series (FCR per auction, mFRR CM per direction) on "
                                  "asinh(p/10); latest known same hour, its 7-day mean, D-1 daily mean, DA forecast, "
                                  "hour dummies",
                "errors": "in-sample residuals on the training days (transformed space)"}),
            "pv": f"G^F = pv.{case.data.pv_forecast}, realised G = pv.{case.data.pv_actual} (pvlib; "
                  "forecast_d2_06z / forecast_00z = ECMWF IFS HRES D-2 06 / D-1 00 UTC run, "
                  "actual_station = measured GHI at "
                  "Oslo-Blindern; PV errors mapped by " + case.planning.pv_error_map + ")",
        },
        "scenarios": {
            "generator": "historical error paths: forecast + residuals of one past day; day-D quantities (mFRR "
                         "direction and spreads, FCR activation, PV error) taken jointly from a day <= D-3",
            "reduction": "stage-wise k-medoids on standardised stage blocks (k-means++ seeding)"
            if policy != "D" else "none: point forecasts + medoid historical day (one scenario)",
            "branching": list(pl.branching) if policy != "D" else [1] * len(STAGES),
            "nominal_leaves": nominal if policy != "D" else 1,
            "tail_share": pl.tail_share, "seed": pl.seed,
            "rebuilt_each_gate": True,
            **({"fan_from": pl.fan_from, "fan": f"from gate {pl.fan_from}: two-stage fan, every candidate day its own "
                                                "scenario, no reduction (branching applies before that gate)"}
               if pl.fan_from is not None and policy != "D" else {}),
            **({"root_branching": pl.root_branching} if pl.root_branching is not None and policy != "D" else {}),
            "bootstrap_expand": pl.bootstrap_expand and policy != "D",
            **({"bootstrap": "empirical bootstrap expansion: a node with fewer candidate entries than the leaves "
                             "requested below it is topped up by drawing its own members (historical source "
                             "paths) with replacement; exactly prod(branching) leaves per gate tree, built from "
                             "~90 historical days, so leaves repeat/recombine paths (not independent draws); "
                             "per-gate leaves and unique source paths in days.parquet"}
               if pl.bootstrap_expand and policy != "D" else {}),
        },
        "bids": {
            "curves": "price-quantity curves, clearing weights of Boomsma, Juul & Fleten (2014)"
                      + ("; capacity and DA: one volume at every price (volume_bids)" if pl.volume_bids else ""),
            "da_grid": f"{mk.da_grid_points} node quantiles + limits [{mk.da_price_min}, {mk.da_price_max}] EUR/MWh"
                       + "".join(f"; floor {v} from {k}" for k, v in sorted(mk.da_price_min_changes.items())),
            "capacity_grid": f"{mk.cap_grid_points} node quantiles incl. min"
                             + (f" + floor point {mk.cap_price_floor} EUR/MW/h (flat tail below the scenarios)"
                                if mk.cap_price_floor is not None else ""),
            "eam_grid": f"DA +/- {mk.eam_grid_points} offsets"
                        + (" (given)" if mk.eam_offsets_up is not None else " (5-95 % quantiles of past spreads)"),
            "untested_points": "copy the nearest tested point on the expensive side; EAM: 0 on the cheap side",
            "da_grid_points": mk.da_grid_points, "cap_grid_points": mk.cap_grid_points,
            "cap_price_floor": mk.cap_price_floor, "eam_grid_points": mk.eam_grid_points,
            "prequalified_mw": mk.prequalified_mw,
            "fcr_d2_products": mk.fcr_d2_products, "fcr_d1_products": mk.fcr_d1_products,
        },
        "battery": {
            "mw": case.asset.bess_mw, "mwh": case.asset.bess_mwh,
            "eta_charge": case.asset.eta_charge, "eta_discharge": case.asset.eta_discharge,
            "soc_min_frac": case.soc_min_frac, "soc_max_frac": case.soc_max_frac,
            "soc0_frac": pl.soc0_frac, "socT_frac": pl.socT_frac,
            "terminal": "fixed SoC_T, hard in planning and scoring; no terminal value",
            "relaxation": "charge/discharge exclusivity per place: " + ", ".join(
                f"{k} {EXCL_TEXT[v]}" for k, v in case.exclusivity.model_dump().items())
            + "; no FCR minimum bid, continuous mFRR volumes",
            "exclusivity": case.exclusivity.model_dump(),
            "fcr_reservation": {k: v.model_dump() for k, v in mk.fcr.items()},
        },
        "imbalance": {
            "band": "none: no band, every deviation from the plan is imbalance beyond the band" if co.imbalance_mode
                    == "none" else "imbalance bounded by the PV error against the PV point forecast (G - G^F)",
            "price": "single price: mFRR price in the dominant direction, else DA",
            "mode": co.imbalance_mode,
            "planning": "free: any imbalance, imbalance price + fees only" if co.imbalance_mode == "free" else
                        ("beyond the band" if co.imbalance_mode == "band" else "no band: any imbalance") +
                        (": lexicographic, expected deviation (MWh) minimised first, then profit"
                         if co.plan_rule == "lexicographic" else f": deviation at C_dev = {co.c_plan_slack} EUR/MWh")
                        + (" (in every problem: plan_soft)" if co.plan_soft else " (once a market is fixed)"),
            "scoring": "free: maximise profit, any imbalance settled at the imbalance price + fees (no priority on "
                       "delivery)" if co.imbalance_mode == "free" else
                       (f"one solve, deviation at C_dev = {co.c_plan_slack} EUR/MWh" if co.score_rule == "penalty" else
                        "lexicographic: first minimise deviation from commitments in MWh, then maximise profit "
                        "(real cash flows only)") + "; undelivered energy settled at the imbalance price + fees",
            "fee_imb": co.fee_imb, "fee_vol": co.fee_vol,
        },
        "penalties": {
            "structure": "decisions.md R, 'Held capacity' (4 Dec 2026): only the imbalance band is relaxed (energy "
                         "beyond it, MWh); all other rows hard, the reserve terms use the held capacity y - u (FCR u x "
                         "1 h; mFRR CM-backed and other offered EAM u x 0.25 h). Equal weights by default. Real cash "
                         "cuts stay in profit; SoC_T hard",
            "plan_rule": co.plan_rule, "score_rule": co.score_rule,
            "c_plan_slack": co.c_plan_slack, "dev_weight": co.dev_weight, "plan_soft": co.plan_soft,
            "fcr_shortfall": f"payment lost (+ {co.fcr_penalty_factor} x FCR price), FCR-N at the dearer of D-2/D-1 "
                             "(FCR terms art. 21)",
            "fcr_penalty_factor": co.fcr_penalty_factor,
            "cm_not_offered": f"{co.cm_penalty_factor} x CM price (method art. 44(1))",
            "cm_penalty_factor": co.cm_penalty_factor,
        },
        "costs": {"c_deg": co.c_deg, "c_tar_imp": co.c_tar_imp, "c_tar_exp": co.c_tar_exp},
        "deterministic": {"k_sigma": pl.k_sigma, "day_d": "medoid historical day", "d_prices": pl.d_prices}
        if policy == "D" else {},
        **({"simulated_days": {"round": pl.sim_round, "note": "a drawn candidate path happens instead of day D and "
                                                              "is removed from the candidates"}}
           if pl.sim_round else {}),
        "solver": {"name": "gurobi " + ".".join(map(str, gp.gurobi.version())), "params": model.DEFAULT_PARAMS,
                   "threads": case.solver_threads},
        "case": case.model_dump(mode="json"),
    }


def setup_day(sb: ScenarioBuilder, case: Case, d: date) -> tuple[dict, Tree]:
    """What the policies plan on (`prep`) and what then happens (`real`, one scenario): the realised day D, or in
    the simulated-day test (planning.sim_round >= 1) a drawn candidate path that `prep` does not contain."""
    r = case.planning.sim_round
    if not r:
        prep = sb.prepare(d)
        return prep, sb.realised(d, prep["eam_offsets"])
    full = sb.prepare(d)
    j = draw_day(full["hist_days"], d, r)
    prep = sb.prepare(d, exclude=j)
    return prep, sb.simulated(full, j, prep["eam_offsets"])


def plan_day(sb: ScenarioBuilder, case: Case, prep: dict, real: Tree, policy: str) -> tuple[dict[str, Bid], dict]:
    """Run gates 1..5; each gate sees `real`'s blocks of the earlier stages. Returns the bids and diagnostics."""
    fixed: dict[str, Bid] = {}
    diag: dict = {"solve_time_s": 0.0, "n_solves": 0, "plan_slack": 0.0, "plan_mip_gap_max": 0.0,
                  "plan_relaxed_solves": 0}
    for g in STAGES:
        revealed = {key: real.data[key][0] for k in STAGES if k < g for key in STAGE_KEYS[k]}
        if policy == "D":
            tree = sb.ev_tree(prep, g, revealed, case.planning.k_sigma)
        else:
            tree = sb.tree(prep, g, revealed)
        off = {m for k in STAGES if k > g for m in STAGE_MARKETS[k]} if policy == "SEQ" else set()
        res = model.solve(tree, case, fixed=fixed, off=off, mode="plan")
        diag["solve_time_s"] += res.solve_time
        diag["n_solves"] += 1
        diag["plan_mip_gap_max"] = max(diag["plan_mip_gap_max"], res.mip_gap)
        diag["plan_relaxed_solves"] += int(res.relaxed)
        diag["plan_slack"] += float(sum(res.prob @ v for v in res.slacks.values()))
        diag["plan_deviation_mwh"] = diag.get("plan_deviation_mwh", 0.0) + float(
            sum(res.prob @ v for v in res.deviation.values()))
        if np.isfinite(res.dev_dual):  # lexicographic planning: profit per expected MWh of deviation (max over gates)
            diag["plan_dev_dual_max"] = max(diag.get("plan_dev_dual_max", 0.0), res.dev_dual)
        diag["insample_obj" if g == 1 else f"insample_obj_gate{g}"] = res.objective
        if g == 1:
            diag["leaves"] = tree.n
        if case.planning.bootstrap_expand and policy != "D":  # per-gate tree audit (columns only in bootstrap runs)
            sfx = "" if g == 1 else f"_gate{g}"
            for key in ("nominal_leaves", "leaves", "unique_paths", "unique_leaf_days", "bootstrap_draws"):
                if g > 1 or key != "leaves":
                    diag[key + sfx] = tree.meta[key]
        curves = {}
        if policy == "D" and case.planning.ev_curves != "none" and g < 5:  # gate 5: EAM curves as planned
            curves, extra = ev_curves(sb, case, prep, g, revealed, fixed)
            diag["solve_time_s"] += sum(r.solve_time for r in extra)
            diag["n_solves"] += len(extra)
        for m in STAGE_MARKETS[g]:
            if m not in res.bids:  # market off (product not configured)
                continue
            if m in curves:
                fixed[m] = curves[m]
                continue
            bid = res.bid(m, 0)
            fixed[m] = _price_taking(bid, res, case) if policy == "D" and m in PRICE_TAKING else bid
    return fixed, diag


def insample_day(sb: ScenarioBuilder, case: Case, d: date, bids: dict[str, Bid], prep: dict) -> dict:
    """In-sample value of a policy's bids, per gate g: the bids of stages 1..g fixed, solved on the stochastic tree S
    plans on at gate g (same revealed information and seed for every policy), later markets and operation optimised
    per leaf. Gate 1 is the textbook EEV for D (RP = S's insample_obj); for S it reproduces its own planning objective.
    `insample_profit` = gate 1; `insample_profit_gate{g}` for g = 2..5."""
    day = sb.past_day(d) or sb.md.day(d)
    out: dict = {"insample_eval_time_s": 0.0}
    for g in STAGES:
        tree = sb.tree(prep, g, revealed_from_day(day, g - 1, case.market))
        fixed = {m: b for m, b in bids.items() if any(m in STAGE_MARKETS[k] for k in STAGES if k <= g)}
        res = model.solve(tree, case, fixed=fixed, mode="plan")
        sfx = "" if g == 1 else f"_gate{g}"
        out["insample_profit" + sfx] = float(res.expected("total"))  # expected cash profit
        out["insample_eval_obj" + sfx] = float(res.objective)  # incl. the planning deviation cost
        out["insample_deviation_mwh" + sfx] = float(sum(res.prob @ v for v in res.deviation.values()))
        out["insample_eval_time_s"] += res.solve_time
        if g == 1:  # wait-and-see: every leaf its own node at every stage (no non-anticipativity), no bids fixed
            ws_tree = Tree(tree.prob, {k: np.arange(tree.n) for k in STAGES}, tree.data, tree.hq, tree.pv_fc,
                           tree.eam_offsets, gate=1, meta=tree.meta)
            ws = model.solve(ws_tree, case, mode="plan")
            out["insample_ws_obj"] = float(ws.objective)  # WS; EVPI = WS - RP (S's insample_obj)
            out["insample_ws_profit"] = float(ws.expected("total"))
            out["insample_eval_time_s"] += ws.solve_time
    return out


def bids_frame(d: date, bids: dict[str, Bid]) -> pd.DataFrame:
    """Submitted curves of one day in the bids.parquet layout (schemas.BID_COLUMNS)."""
    rows = []
    for m, bid in bids.items():
        T, n_pts = bid.prices.shape
        rows.append(pd.DataFrame({"date": d, "market": m, "period": np.repeat(np.arange(T), n_pts),
                                  "point": np.tile(np.arange(n_pts), T), "price": bid.prices.ravel(),
                                  "volume": bid.volumes.ravel()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def score_day(case: Case, d: date, bids: dict[str, Bid], real: Tree) -> tuple[dict, pd.DataFrame, float]:
    """Realised profit with the bids fixed, the trajectories, and the perfect-foresight profit."""
    res = model.solve(real, case, fixed=bids, mode="score")
    row = {f"profit_{k}": float(res.components[k][0]) for k in PROFIT if k in res.components}
    row |= {f"cost_{k}": -float(res.components[k][0]) for k in COST if k in res.components}
    row["profit_total"] = float(res.components["total"][0])  # cash profit (no artificial deviation cost)
    row["score_objective"] = float(res.objective)  # cash - C_dev x deviation
    row["dev_dual"] = res.dev_dual  # EUR per MWh of deviation: the exact-penalty threshold (deviation KPIs: kpis.py)
    row["solve_time_s"] = res.solve_time
    # energy committed but not deliverable: imbalance beyond the PV-error band (MWh), and in-band imbalance
    row["undelivered_mwh"] = float(sum(res.slacks[k][0] for k in ("band_up", "band_dn") if k in res.slacks))
    row["imbalance_mwh"] = float(res.ops["z_plus"][0].sum() + res.ops["z_minus"][0].sum())
    row |= kpis.day_kpis(real, res, case.asset.bess_mwh)  # energy, battery, imbalance, reserves (mmbid.kpis)
    both = np.minimum(res.ops["p_ch"][0], res.ops["p_dis"][0])  # LP relaxation: simultaneous charge/discharge
    row["simultaneous_mwh"] = float(DT * both.sum())
    row["simultaneous_quarters"] = int((both > 1e-3).sum())
    row["committed_mwh"] = committed_energy(real, res)
    row["undelivered_share"] = row["undelivered_mwh"] / row["committed_mwh"] if row["committed_mwh"] > 0 else 0.0
    for m, y in res.y.items():
        row[f"avg_{m}_mw"] = float(np.mean(y[0]))
    pf_tree = Tree(real.prob, {k: np.zeros(1, int) for k in STAGES}, real.data, real.hq, real.pv_fc,
                   real.eam_offsets, gate=1, meta=real.meta)
    # same constraints as planning (incl. balanced plan); one scenario, so the operation is exact like scoring
    pf_case = case.model_copy(update={"exclusivity": case.exclusivity.model_copy(
        update={"leaves": case.exclusivity.scoring})})
    pf = model.solve(pf_tree, case=pf_case, mode="plan")
    row |= {f"pf_profit_{k}": float(pf.components[k][0]) for k in PROFIT if k in pf.components}
    row |= {f"pf_cost_{k}": -float(pf.components[k][0]) for k in COST if k in pf.components}
    traj = _trajectories(real, res, day_quarters(d))
    return row, traj, float(pf.objective)


def committed_energy(real: Tree, res: model.Result) -> float:
    """MWh the portfolio committed to deliver on the realised day: |DA position| + activated mFRR (both ways)
    + FCR activation energy (|up| + |down| per MW awarded). Denominator of undelivered_share."""
    y, d, hq = res.y, real.data, real.hq
    e = DT * np.abs(y["da"][0]).sum() if "da" in y else 0.0
    e += DT * sum(y[m][0].sum() for m in ("eam_up", "eam_dn") if m in y)
    for m, keys in (("fcrn2", ("e_n_up", "e_n_down")), ("fcrn1", ("e_n_up", "e_n_down")), ("fcrd1", ("e_d_up",))):
        if m in y:
            e += sum(float((d[k][0] * y[m][0][hq]).sum()) for k in keys)
    return float(e)


def _trajectories(real: Tree, res: model.Result, ts: pd.DatetimeIndex) -> pd.DataFrame:
    hq = real.hq
    cols = {k: v[0] for k, v in res.ops.items()}
    cols["soc"] = res.ops["soc"][0][1:]  # end of quarter
    for m, y in res.y.items():
        cols[m] = y[0][hq] if y.shape[-1] != len(hq) else y[0]
    for m, b in res.offered.items():
        cols[f"{m}_offer"] = b[0][hq] if b.shape[-1] != len(hq) else b[0]
    cols |= {"price_da": real.data["da"][0], "price_up": real.data["p_up"][0], "price_down": real.data["p_dn"][0],
             "price_imb": real.data["imb"][0], "pv_avail": real.data["pv"][0], "pv_forecast": real.pv_fc}
    rows = [pd.DataFrame({"ts": ts, "variable": k, "value": np.asarray(v, float)[: len(ts)].astype("float32")})
            for k, v in cols.items() if np.ndim(v) == 1 and len(v) >= len(ts)]
    return pd.concat(rows, ignore_index=True)


def run_days(cfg: RunConfig, days: list[date]) -> tuple[pd.DataFrame, pd.DataFrame]:
    case = Case.from_run(cfg)
    md = MarketData(case.asset.area, case.data.pv_actual, case.data.pv_forecast)
    sb = ScenarioBuilder(md, case)
    policy = cfg.policy.planning
    out, trajs, bid_rows = [], [], []
    for d in days:
        t0 = time.perf_counter()
        try:
            case_d = case.for_day(d)  # date-dependent rules (DA price floor)
            prep, real = setup_day(sb, case_d, d)
            bids, diag = plan_day(sb, case_d, prep, real, policy)
            if case_d.planning.insample_eval and not case_d.planning.sim_round:
                diag |= insample_day(sb, case_d, d, bids, prep)
            row, traj, pf = score_day(case_d, d, bids, real)
            if case_d.planning.sim_round:
                row |= {"sim_round": case_d.planning.sim_round, "sim_day": real.meta["sim_day"]}
        except Exception as e:  # one bad day must not lose the run: keep a row with the error, profit NaN
            log.exception("%s %s failed", policy, d)
            out.append({"date": d, "profit_total": np.nan, "error": f"{type(e).__name__}: {e}"[:500]})
            continue
        row["solve_time_s"] += diag.pop("solve_time_s")
        soc = traj.loc[traj.variable == "soc", "value"]
        out.append({"date": d, **row, **diag, "perfect_foresight": pf, "soc_start": case.soc0,
                    "soc_end": float(soc.iloc[-1]) if len(soc) else np.nan, "wall_time_s": time.perf_counter() - t0})
        trajs.append(traj)
        if cfg.storage.bids:
            bid_rows.append(bids_frame(d, bids))
        log.info("%s %s (%d/%d in this worker): profit %.0f, pf %.0f, %.0f s", policy, d, len(out), len(days),
                 row["profit_total"], pf, time.perf_counter() - t0)
    return (pd.DataFrame(out), pd.concat(trajs, ignore_index=True) if trajs else None,
            pd.concat(bid_rows, ignore_index=True) if bid_rows else None)


def backtest_days(cfg: RunConfig, md: MarketData | None = None) -> list[date]:
    data = Case.from_run(cfg).data
    md = md or MarketData(cfg.asset.area, data.pv_actual, data.pv_forecast)
    end = min(cfg.backtest.end, md.last_complete_day)
    n = (end - cfg.backtest.start).days
    return [cfg.backtest.start + timedelta(days=i) for i in range(0, n + 1, cfg.backtest.step_days)
            if md.is_complete(cfg.backtest.start + timedelta(days=i))]


def _log_setup() -> None:
    """Progress to stderr: one line per finished day, also from worker processes (spawned workers start without
    logging handlers, so this runs as the pool initializer too)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(message)s", stream=sys.stderr)
    logging.getLogger("gurobipy").setLevel(logging.WARNING)


def run(cfg: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Runner entry point. params.workers > 1 splits the days over processes (days are independent)."""
    _log_setup()
    days = backtest_days(cfg)
    workers = int(cfg.params.get("workers", 1))
    log.info("%s: %d days, %d workers", cfg.policy.planning, len(days), workers)
    # stored LEAR forecasts for every day and its training days, computed once in parallel before the days are
    # split (workers then only read .cache/forecasts). params.forecast_jobs = joblib processes; default = the run's
    # core budget (workers x solver_threads), so a cluster job stays within its cores; -1 = all cores
    case = Case.from_run(cfg)
    md = MarketData(case.asset.area, case.data.pv_actual, case.data.pv_forecast)
    budget = workers * case.solver_threads if workers > 1 and case.solver_threads > 0 else -1
    t0 = time.perf_counter()
    ScenarioBuilder(md, case, n_jobs=int(cfg.params.get("forecast_jobs", budget))).warm_up(days)
    log.info("forecasts ready (%.0f s)", time.perf_counter() - t0)
    if workers <= 1:
        return run_days(cfg, days)
    from concurrent.futures import ProcessPoolExecutor

    chunks = [days[i::workers] for i in range(workers)]
    # spawn, not Linux's fork: the parent has used DuckDB already, and forked workers deadlock in it
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_log_setup) as ex:
        parts = list(ex.map(run_days, [cfg] * len(chunks), chunks))
    d = pd.concat([p[0] for p in parts]).sort_values("date").reset_index(drop=True)
    t = [p[1] for p in parts if p[1] is not None]
    bd = [p[2] for p in parts if p[2] is not None]
    return (d, pd.concat(t, ignore_index=True).sort_values(["variable", "ts"]) if t else None,
            pd.concat(bd, ignore_index=True) if bd else None)
