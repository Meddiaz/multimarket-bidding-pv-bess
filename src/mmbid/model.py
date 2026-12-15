"""Planning model: multistage stochastic LP in node form (the report formulation, with
the changes of the reduced model), solved with Gurobi (matrix API).

One bid-curve copy x^m (n_k, T, I) per stage-k node (non-anticipativity by construction, eq:ex-na-bids); the
operation of day D is one perfect-foresight stage with one copy per leaf (= scenario). Markets of stages
< tree.gate are `fixed` (submitted curves cleared against every scenario's price: awards are constants), markets
in `off` are zero, all others are free. mode="score" evaluates fixed curves on a realised one-scenario tree.

Constraint blocks -> .tex labels (all per scenario s, quarter t; hourly products are mapped with tree.hq):
    commitment y = W x (bids.weights)                eq:ex-commitment, ex-W-up, ex-W-down, ex-W-int
    monotone curves                                  eq:ex-monotone-up, ex-monotone-down
    0 <= x <= min(prequalified, export + import)     eq:ex-prequalified (+ grid-range cap, archive lesson 2)
    DA volumes in [-import, export]                  eq:ex-position (no IDA: reduces to a bound on the curve)
    flat untested curve tails                        archive S.md (11); not in the .tex (capacity: a price
                                                     point at cap_price_floor, flat on both sides; EAM: 0 on
                                                     the untested cheap side)
    offered EAM >= CM award, per quarter             eq:ex-cm-to-eam (EAM off, i.e. SEQ before gate 5: the
                                                     CM award is the offered EAM volume, no EAM revenue)
    p_W, p_act, p_res, e_FCR, e_mFRR                 eq:ex-pW, ex-pact, ex-pres, ex-efcr, ex-emfrr (Q_t: eq:ex-Q)
    energy balance                                   eq:ex-balance
    battery / grid headroom                          eq:ex-battery-headroom, ex-grid-headroom
    energy headroom at start / end of quarter        eq:ex-energy-start, ex-energy-end
    PV, battery power (b^ch: case.exclusivity), SoC  eq:ex-renewable, ex-battery-power, ex-soc, ex-grid
    withdrawal / export for the energy tariff        eq:ex-withdrawal (+ export side, decisions.md R)
    imbalance band vs G^F = tree.pv_fc               eq:ex-imbalance
    balanced plan (base schedule, no activation)     archive S.md (10), per stage-4 node; not in the .tex
    SoC_0 = SoC_T = case.soc0 / case.socT            decisions.md R (replaces V(SoC_T) in eq:ex-objective)
Objective: eq:ex-objective, ex-Z-total, ex-Z-market, ex-Z-fcrn, ex-Z-imbalance, ex-Z-asset, plus penalties.

Deviations from commitments (decisions.md R, "Deviation penalties" 3 Dec 2026 and "Held capacity" 4 Dec 2026).
Only one constraint of the formulation is relaxed: the imbalance band eq:ex-imbalance (energy beyond it, MWh).
Every other row is hard. Instead, the reserve terms eq:ex-pact, ex-pres, ex-efcr, ex-emfrr use the held capacity
y - u, where u >= 0 is capacity not held: per FCR market and hour (u <= award; loses the payment, FCR-N at the
dearer of D-2/D-1, FCR terms art. 21), and per mFRR direction and quarter, split into CM-backed (u <= CM award,
cut at cm_penalty_factor x CM price, method art. 44(1)) and other offered EAM (u <= offered - CM). Deviation =
MWh beyond the band + u x period length (MW·h). Withholding every reserve leaves the battery idle at SoC_0 and the
band slack takes the rest, so every problem with fixed bids is feasible (relatively complete recourse). The
deviations exist in every problem (costs.plan_soft, default True since 4 Dec 2026). Weights per category
(energy, fcr, mfrr, cm): costs.dev_weight (equal by default). SoC_0 and SoC_T are hard.
  Planning (mode="plan", costs.plan_rule) and scoring (mode="score", costs.score_rule; same reservation rules):
  "penalty" (default for both since 3 Dec 2026): one solve, profit - C_dev x weighted deviation, C_dev =
  costs.c_plan_slack (a stated modelling price, not claimed exact); the artificial cost is the component
  "deviation", outside profit. "lexicographic" (sensitivity): (1) minimise weighted deviation (expected over the
  scenarios in planning), (2) maximise profit with step 1's minimum fixed; the dual of that bound
  (Result.dev_dual) is the profit per MWh of deviation. See design_rationale entry 23.

Expressions are built with `Lin` (coefficient and column-index arrays) and added as one sparse matrix, which is
an order of magnitude faster than gurobipy MLinExpr arithmetic at this size.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Literal

import gurobipy as gp
import numpy as np
import scipy.sparse as sp

from mmbid.bids import KIND, Bid, weights
from mmbid.case import Case
from mmbid.market import DT
from mmbid.paths import CACHE
from mmbid.tree import HOURLY_MARKETS, MARKET_STAGE, Tree

MARKETS = ("fcrn2", "cm_up", "cm_dn", "da", "fcrn1", "fcrd1", "eam_up", "eam_dn")
FCR = {"fcrn2": ("fcr1", "fcr_d2_products", "N"), "fcrn1": ("fcr2", "fcr_d1_products", "N"),
       "fcrd1": ("fcr2", "fcr_d1_products", "DU")}  # market -> (data key, product list, product)
ACTIVATION = {"N": ("e_n_up", "e_n_down"), "DU": ("e_d_up", None)}  # MWh/MW per quarter, up / down
COMPONENTS = ("da", "fcrn2", "fcrn1", "fcrd1", "cm_up", "cm_dn", "eam_up", "eam_dn", "fcr_activation",
              "imbalance", "fees", "degradation", "grid_tariff", "penalty")
# "penalty" holds real cash cuts (FCR payment lost, mFRR CM not offered); "deviation" is the artificial
# C_dev x deviation of planning (and of scoring in score_rule "penalty"). It is in the objective, not in profit.
DEV_COMPONENT = "deviation"
JITTER = 0.01  # EUR/MWh between coinciding price points
# barrier on the dual (the leaf rows outnumber the columns; the primal factor fills in), no crossover
DEFAULT_PARAMS = {"Method": 2, "Crossover": 0, "BarOrder": 0, "PreDual": 1}
_ENV: gp.Env | None = None
_log = logging.getLogger(__name__)


def _mip_params(case: Case) -> dict:
    """MILP: barrier root relaxation (Gurobi's default root took ~80 s on a 50-leaf tree, barrier ~1 s), with
    crossover, since branching needs a basis."""
    p = {"Method": 2, "Crossover": -1, "BarOrder": 0, "PreDual": 1, "MIPGap": case.mip_gap}
    return {**p, "TimeLimit": case.mip_time_limit} if case.mip_time_limit else p


RETRY = (gp.GRB.NUMERIC, gp.GRB.INF_OR_UNBD, gp.GRB.INFEASIBLE)


def _optimize(mdl: gp.Model) -> float:
    """optimize(); on a numerical failure (or an infeasibility verdict from barrier without crossover) retry with
    the homogeneous barrier, stricter numerics and crossover, then with dual simplex. Returns the runtime (s)."""
    t = 0.0
    for retry in ({}, {"BarHomogeneous": 1, "NumericFocus": 2, "Crossover": -1},
                  {"Method": 1, "NumericFocus": 3}):
        for k, v in retry.items():
            mdl.setParam(k, v)
        try:
            mdl.optimize()
            t += mdl.Runtime
        except gp.GurobiError as e:
            _log.warning("Gurobi error (%s), retrying with %s", e, retry or "defaults")
            continue
        if mdl.Status not in RETRY:
            break
        _log.warning("Gurobi status %d, retrying with stricter numerics", mdl.Status)
    return t


def _env() -> gp.Env:
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(empty=True)
        _ENV.setParam("OutputFlag", 0)
        _ENV.start()
    return _ENV


# ---- expression layer ---------------------------------------------------------------------------------------
class Lin:
    """Array of linear expressions: sum_k coef_k * v[cols_k] + const (all broadcastable to `shape`)."""

    __array_ufunc__ = None  # numpy defers to Lin's reflected operators

    def __init__(self, shape, terms=(), const=0.0):
        self.shape, self.terms, self.const = tuple(shape), list(terms), const

    @staticmethod
    def of(x) -> Lin:
        return x if isinstance(x, Lin) else Lin(np.shape(x), (), np.asarray(x, float))

    def __add__(self, o):
        o = Lin.of(o)
        return Lin(np.broadcast_shapes(self.shape, o.shape), self.terms + o.terms, self.const + o.const)

    __radd__ = __add__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        return self + (-Lin.of(o))

    def __rsub__(self, o):
        return Lin.of(o) - self

    def __mul__(self, c):
        c = np.asarray(c, float)
        return Lin(np.broadcast_shapes(self.shape, c.shape), [(k * c, j) for k, j in self.terms], self.const * c)

    __rmul__ = __mul__

    def __truediv__(self, c):
        return self * (1.0 / np.asarray(c, float))

    def __getitem__(self, idx):
        b = lambda a: np.broadcast_to(a, self.shape)[idx]  # noqa: E731
        terms = [(b(k), b(j)) for k, j in self.terms]
        const = b(self.const)
        return Lin(const.shape, terms, const)

    def value(self, xv: np.ndarray) -> np.ndarray:
        out = np.broadcast_to(np.asarray(self.const, float), self.shape).copy()
        for k, j in self.terms:
            out += k * xv[j]
        return out


def _zero(x) -> bool:
    if isinstance(x, Lin):
        return not x.terms and not np.any(x.const)
    return not np.any(x)


class _Builder:
    """Collects variables and constraint blocks; adds all constraints as one sparse matrix."""

    def __init__(self, mdl: gp.Model):
        self.mdl, self.n, self.m = mdl, 0, 0
        self.rows, self.cols, self.vals, self.sense, self.rhs = [], [], [], [], []

    def var(self, shape, lb=0.0, ub=gp.GRB.INFINITY, name="", vtype=gp.GRB.CONTINUOUS) -> Lin:
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        size = math.prod(shape)
        self.mdl.addMVar(size, lb=np.broadcast_to(lb, shape).ravel(), ub=np.broadcast_to(ub, shape).ravel(),
                         vtype=vtype, name=name)
        cols = np.arange(self.n, self.n + size).reshape(shape)
        self.n += size
        return Lin(shape, [(np.ones(()), cols)])

    def add(self, e, sense: str, rhs=0.0):
        """Constraint block e (sense) rhs, sense in '<', '>', '='."""
        e = Lin.of(e)
        size = math.prod(e.shape)
        rows = np.arange(self.m, self.m + size).reshape(e.shape)
        for k, j in e.terms:
            k, j = np.broadcast_to(k, e.shape).ravel(), np.broadcast_to(j, e.shape).ravel()
            nz = k != 0
            self.rows.append(rows.ravel()[nz])
            self.cols.append(j[nz])
            self.vals.append(k[nz])
        self.rhs.append(np.broadcast_to(np.asarray(rhs, float) - e.const, e.shape).ravel())
        self.sense.append(np.full(size, sense))
        self.m += size

    def finish(self):
        self.mdl.update()
        A = sp.csr_matrix((np.concatenate(self.vals), (np.concatenate(self.rows), np.concatenate(self.cols))),
                          shape=(self.m, self.n))
        self.mdl.addMConstr(A, None, np.concatenate(self.sense), np.concatenate(self.rhs))


# ---- results ------------------------------------------------------------------------------------------------
@dataclass
class Result:
    status: int
    objective: float  # expected profit incl. penalties (EUR)
    solve_time: float
    build_time: float
    prob: np.ndarray
    components: dict[str, np.ndarray]  # name -> (S,) profit per scenario; "total" is their sum
    bids: dict[str, dict[str, np.ndarray]]  # free market -> {"prices", "volumes"}: (n_nodes_k, T, I)
    y: dict[str, np.ndarray]  # market -> (S, T) award (EAM: activated volume)
    offered: dict[str, np.ndarray]  # eam_up/eam_dn -> (S, Q) total offered volume
    ops: dict[str, np.ndarray]  # p_R, p_ch, p_dis, z_plus, z_minus, p_imp, p_exp (S, Q); soc (S, Q+1)
    slacks: dict[str, np.ndarray]  # name -> (S,) total slack (MW-quarters, MWh or MW-hours)
    status_by_market: dict[str, str] = field(default_factory=dict)  # "free" | "fixed" | "off"
    mip_gap: float = 0.0  # final relative gap when the model is a MILP (case.exclusivity), else 0
    relaxed: bool = False  # MILP found no solution within mip_time_limit; this is the LP relaxation's solution
    deviation: dict[str, np.ndarray] = field(default_factory=dict)  # slack -> (S,) deviation in MWh (unweighted)
    dev_dual: float = float("nan")  # lexicographic scoring: dual of the step-1 bound (EUR per MWh of deviation)
    slacks_q: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (S, Q) per-quarter slack

    def expected(self, name: str) -> float:
        return float(self.prob @ self.components[name])

    def bid(self, market: str, node: int = 0) -> Bid:
        """Curve of one node of the market's stage (node 0 = root of the gate stage, the one to submit)."""
        b = self.bids[market]
        return Bid(market, b["prices"][node].copy(), b["volumes"][node].copy())


# ---- market data and price grids ----------------------------------------------------------------------------
def market_price(tree: Tree, case: Case, m: str) -> np.ndarray | None:
    """(S, T) clearing price of market m, or None if the product is not configured."""
    d = tree.data
    if m in FCR:
        key, attr, prod = FCR[m]
        prods = getattr(case.market, attr)
        if prod not in prods or prod not in case.market.fcr:
            return None
        return d[key][:, prods.index(prod)]
    return {"cm_up": lambda: d["cm"][:, 0], "cm_dn": lambda: d["cm"][:, 1], "da": lambda: d["da"],
            "eam_up": lambda: d["p_up"], "eam_dn": lambda: d["p_dn"]}[m]()


def _strict(g: np.ndarray, eps: float = JITTER) -> np.ndarray:
    """Sort the last axis and make it strictly increasing by pushing coinciding points up by eps."""
    i = np.arange(g.shape[-1]) * eps
    return np.maximum.accumulate(np.sort(g, -1) - i, axis=-1) + i


def _node_quantiles(price: np.ndarray, node: np.ndarray, n: int, levels: np.ndarray) -> np.ndarray:
    """(n, T, L) quantiles of the scenario prices (S, T) under each node."""
    return np.stack([np.quantile(price[node == k], levels, axis=0).T for k in range(n)])


def price_grid(tree: Tree, case: Case, m: str, price: np.ndarray) -> np.ndarray:
    """(n_k, T, I) node-specific price points of a free market (decisions.md R)."""
    mk, k = case.market, MARKET_STAGE[m]
    node, n = tree.node[k], tree.n_nodes(k)
    if m == "da":  # quantiles (incl. min and max) of the child scenarios + technical limits as end points
        inner = _node_quantiles(price, node, n, np.linspace(0, 1, mk.da_grid_points))
        inner = np.clip(inner, mk.da_price_min + JITTER, mk.da_price_max - 1.0)
        lo, hi = np.full(inner.shape[:2] + (1,), mk.da_price_min), np.full(inner.shape[:2] + (1,), mk.da_price_max)
        return _strict(np.concatenate([lo, inner, hi], -1))
    if m.startswith("eam"):  # DA price of the node (revealed at stage 3) +/- offsets, eq:ex-eam-grid
        da = tree.node_value(k, "da")[..., None]
        off = np.sort(np.asarray(tree.eam_offsets["up" if m == "eam_up" else "dn"], float))
        return _strict(da + off if m == "eam_up" else da - off[::-1])
    # capacity: quantiles incl. the minimum, so the lowest step can be accepted in every child scenario
    q = _node_quantiles(price, node, n, np.linspace(0, 1, mk.cap_grid_points))
    if mk.cap_price_floor is not None:  # a point below every scenario price (its volume: flat tail)
        q = np.concatenate([np.minimum(mk.cap_price_floor, q[..., :1] - 1.0), q], -1)
    return _strict(q)


def _accepted(kind: str, grid: np.ndarray, price: np.ndarray):
    """bids.weights as at most two points per period: y = w1 x[i1] + w2 x[i2]. Returns (W, i1, w1, i2, w2)."""
    W = weights(kind, grid, price).astype(float)
    i1 = (W > 0).argmax(-1)
    i2 = np.minimum(i1 + 1, W.shape[-1] - 1)
    w1 = np.take_along_axis(W, i1[..., None], -1)[..., 0]
    w2 = np.where(i2 > i1, np.take_along_axis(W, i2[..., None], -1)[..., 0], 0.0)
    return W, i1, w1, i2, w2


def _flat_tails(b: _Builder, x: Lin, kind: str, tested: np.ndarray, zero_cheap: bool = False):
    """Points that no child scenario reaches copy the nearest reached point on the extreme side (up: above the
    highest reached point; down: below the lowest; interp: both). A curve that is never reached is flat.
    zero_cheap (EAM): untested points on the cheap side (up: below the lowest reached point; down: above the
    highest) are 0, so no volume is offered at prices the model never tested."""
    n, T, ni = tested.shape
    any_, idx = tested.any(-1), np.arange(ni)
    lo = np.where(any_, tested.argmax(-1), ni - 1)[..., None]
    hi = np.where(any_, ni - 1 - tested[..., ::-1].argmax(-1), 0)[..., None]
    ref = np.broadcast_to(idx, (n, T, ni))
    if kind in ("up", "interp"):
        ref = np.where(idx > hi, hi, ref)
    if kind in ("down", "interp"):
        ref = np.where(idx < lo, lo, ref)
    nn, tt, ii = np.nonzero(ref != idx)
    if len(nn):
        b.add(x[nn, tt, ii] - x[nn, tt, ref[nn, tt, ii]], "=")
    if zero_cheap:
        cheap = any_[..., None] & ((idx < lo) if kind == "up" else (idx > hi))
        nn, tt, ii = np.nonzero(cheap)
        if len(nn):
            b.add(x[nn, tt, ii], "=")


# ---- model --------------------------------------------------------------------------------------------------
def solve(tree: Tree, case: Case, fixed: dict[str, Bid] | None = None, off: set[str] = frozenset(),
          mode: Literal["plan", "score"] = "plan", log: bool = False, params: dict | None = None) -> Result:
    """Build and solve the planning LP (mode="plan") or score fixed bids on a realised tree (mode="score").

    fixed: submitted curves (cleared against every scenario's price); off: markets forced to zero; all other
    markets of stages >= tree.gate are free. params: Gurobi parameters (override DEFAULT_PARAMS).
    """
    t_build = time.perf_counter()
    fixed = fixed or {}
    a, mk, co = case.asset, case.market, case.costs
    S, Q, H = tree.n, tree.n_q, tree.n_h
    d, hq, prob = tree.data, np.asarray(tree.hq), tree.prob
    score = mode == "score"
    # lexicographic: step 1 minimises (expected) deviation, step 2 maximises profit; else C_dev in the objective
    lex = (co.score_rule if score else co.plan_rule) == "lexicographic"
    big = a.export_mw + a.import_mw
    hlen = np.bincount(hq, minlength=H) * DT  # h per hour (1.0)
    first = np.unique(hq, return_index=True)[1]
    q_left = np.bincount(hq, minlength=H)[hq] - (np.arange(Q) - first[hq])  # Q_t, eq:ex-Q

    mdl = gp.Model(env=_env())
    mdl.Params.OutputFlag = int(log)
    if case.solver_threads:
        mdl.Params.Threads = case.solver_threads
    B = _Builder(mdl)
    terms: dict[str, list] = {c: [] for c in COMPONENTS + (DEV_COMPONENT,)}
    sos_pairs: list[tuple[Lin, Lin]] = []
    integer = []  # set when a binary or SOS1 makes the model a MILP

    def exclusive(ch: Lin, dis: Lin, cap: float, excl: str, name: str):
        """No simultaneous charge and discharge (case.exclusivity)."""
        if excl == "cap":
            B.add(ch + dis, "<", cap)
        elif excl == "binary":
            u = B.var(ch.shape, 0.0, 1.0, f"u_{name}", vtype=gp.GRB.BINARY)  # 1 = charging allowed
            B.add(ch - cap * u, "<")
            B.add(dis + cap * u, "<", cap)
            integer.append(name)
        elif excl == "sos1":
            sos_pairs.append((ch, dis))
            integer.append(name)

    def add(comp, coef, x):  # profit term coef * x (per scenario, first axis of x)
        terms[comp].append((np.asarray(coef, float), x))

    # ---- markets: awards y (S, T) and per quarter yq (S, Q), offered EAM volume (S, Q) ------------------------
    y, yq, offered, curves, status = {}, {}, {}, {}, {}
    for m in MARKETS:
        price = market_price(tree, case, m)
        if price is None or m in off:
            status[m] = "off"
            continue
        kind, hourly = KIND[m], m in HOURLY_MARKETS
        T = H if hourly else Q
        if m in fixed:
            bid = fixed[m]
            if bid.prices.shape[0] != T:
                raise ValueError(f"fixed bid {m}: {bid.prices.shape[0]} periods, expected {T}")
            w = weights(kind, np.broadcast_to(bid.prices, (S,) + bid.prices.shape), price)
            y[m] = (w * bid.volumes).sum(-1)
            yq[m] = y[m][:, hq] if hourly else y[m]
            if m.startswith("eam"):
                offered[m] = np.broadcast_to(bid.offered, (S, T)).astype(float)
            status[m] = "fixed"
            continue
        k = MARKET_STAGE[m]
        if k < tree.gate:
            raise ValueError(f"market {m} (stage {k}) closed before gate {tree.gate}: pass it in `fixed` or `off`")
        node, grid = tree.node[k], price_grid(tree, case, m, price)
        n, _, ni = grid.shape
        if m == "da":
            lb, ub = -a.import_mw, a.export_mw  # eq:ex-position without intraday auctions
        else:
            lb, ub = 0.0, min(mk.prequalified_mw.get(FCR[m][2] if m in FCR else m, 0.0), big)
        x = B.var((n, T, ni), lb, ub, f"x_{m}")
        flat = case.planning.volume_bids and not m.startswith("eam")  # one volume at every price point
        B.add(x[..., :-1] - x[..., 1:], "=" if flat else ">" if kind == "down" else "<")  # eq:ex-monotone-*
        W, i1, w1, i2, w2 = _accepted(kind, grid[node], price)
        tested = np.zeros((n, T, ni), bool)
        np.logical_or.at(tested, node, W > 0)
        eam = m.startswith("eam")
        cap_floor = mk.cap_price_floor is not None and m != "da" and not eam
        _flat_tails(B, x, "interp" if cap_floor else kind, tested, zero_cheap=eam)
        nidx, tidx = np.broadcast_to(node[:, None], (S, T)), np.broadcast_to(np.arange(T), (S, T))
        e = w1 * x[nidx, tidx, i1]  # commitment y = W x, eq:ex-commitment
        if np.any(w2):
            e = e + w2 * x[nidx, tidx, i2]
        if k < 5:  # a copy per scenario keeps columns shared by many leaves out of the leaf rows (sparser factor)
            y[m] = B.var((S, T), -gp.GRB.INFINITY, gp.GRB.INFINITY, f"y_{m}")
            B.add(y[m] - e, "=")
        else:
            y[m] = e
        yq[m] = y[m][:, hq] if hourly else y[m]
        if m.startswith("eam"):
            offered[m] = x[nidx, tidx, np.full((S, T), 0 if kind == "down" else ni - 1)]
        curves[m] = (grid, x)
        status[m] = "free"

    # deviations allowed in every problem (costs.plan_soft, default since 4 Dec 2026); plan_soft = False: only once
    # some market is fixed (the rule before 4 Dec; a model with only free markets is feasible with zero bids)
    soft = score or co.plan_soft or "fixed" in status.values()
    slack_vars: dict[str, Lin] = {}

    deviation: list[tuple[np.ndarray, Lin]] = []  # scoring step 1: (weighted MWh per unit, slack)
    dev_vars: dict[str, tuple[np.ndarray, Lin]] = {}  # category -> MWh per unit, slack (reported per category)

    def slack(name, shape, cash=0.0, dev=None, cat=None, ub=None, fix=None):
        """Non-negative slack for a deviation from a commitment (decisions.md R, "Deviation penalties").
        cash: real settlement in EUR per unit (FCR payment lost, CM cut); it is profit. dev: MWh per unit of slack
        (None = not a deviation, e.g. imbalance in mode "free"). A deviation costs C_dev x weight[cat] x dev in
        the objective (planning, and scoring with score_rule "penalty"), or is minimised first (lexicographic
        scoring). ub: upper bound (array or Lin of `shape`). fix: a constant deviation (array), e.g. CM that
        fixed EAM bids do not offer."""
        if fix is not None:
            fix = np.broadcast_to(np.asarray(fix, float), shape)
            v = B.var(shape, fix, fix, name=f"s_{name}")
        else:
            v = B.var(shape, name=f"s_{name}")
        slack_vars[name] = v
        if np.any(cash):
            add("penalty", -np.asarray(cash, float), v)
        if ub is not None:
            B.add(v - ub, "<")
        if dev is not None:
            w = np.asarray(dev, float) * co.dev_weight[cat]
            dev_vars[name] = (np.asarray(dev, float), v)
            if lex:  # expected deviation over the tree's scenarios (scoring: one scenario, prob 1)
                deviation.append((w * prob.reshape((-1,) + (1,) * (len(v.shape) - 1)), v))
            else:
                add(DEV_COMPONENT, -co.c_plan_slack * w, v)
        return v

    # ---- shared-resource terms ------------------------------------------------------------------------------
    p_act, res_up, res_dn, e_fcr_up, e_fcr_dn, e_mf_up, e_mf_dn = (0.0,) * 7
    n_on = [m for m in ("fcrn2", "fcrn1") if status.get(m, "off") != "off"]
    p_n_max = np.maximum.reduce([market_price(tree, case, m) for m in n_on]) if n_on else None
    for m in FCR:
        if status.get(m, "off") == "off":
            continue
        prod = FCR[m][2]
        f = mk.fcr[prod]
        price = market_price(tree, case, m)
        add(m, price * hlen, y[m])  # capacity payment, eq:ex-Z-market / ex-Z-fcrn
        yf = yq[m]
        if soft:  # FCR capacity not held u (MW per hour): only y - u is reserved and activated; u loses the payment
            # (FCR terms art. 21(1)a); with D-2 and D-1 commitments the shortfall falls on the dearer one (21(1)b)
            pr = p_n_max if prod == "N" else price
            phi = slack(f"fcr_{m}", (S, H), (1 + co.fcr_penalty_factor) * pr * hlen, dev=hlen, cat="fcr", ub=y[m])
            yf = yf - phi[:, hq]
        k_up, k_dn = ACTIVATION[prod]
        a_up = d[k_up]
        a_dn = d[k_dn] if k_dn else np.zeros((S, Q))
        p_act = p_act + (a_up - a_dn) / DT * yf  # eq:ex-pact (FCR-D up activation delivered, unpaid)
        res_up, res_dn = res_up + f.f_up * yf, res_dn + f.f_dn * yf  # eq:ex-pres
        e_fcr_up, e_fcr_dn = e_fcr_up + f.d_up * yf, e_fcr_dn + f.d_dn * yf  # eq:ex-efcr
        if f.paid_activation:
            add("fcr_activation", d["p_up"] * a_up - d["p_dn"] * a_dn, yf)  # eq:ex-Z-fcrn

    # mFRR (decisions.md R, "Held capacity", 4 Dec 2026). The offered EAM volume O is reserved in full (eq:ex-pres,
    # ex-emfrr) and the CM award C for the rest of the hour. CM-to-EAM (eq:ex-cm-to-eam) is a hard row on the bids.
    # Capacity not held, per quarter: u_cm <= C (CM-backed, cut at cm_penalty_factor x CM price, method art. 44(1))
    # and u_mfrr <= O - C (other EAM, no cash). Only the held part O - u_cm - u_mfrr is reserved; activation is the
    # TSO's and stays in the energy balance, so an activation that is not delivered is imbalance beyond the band.
    for cm, eam, sign in (("cm_up", "eam_up", 1), ("cm_dn", "eam_dn", -1)):
        if eam in y:
            add(eam, sign * DT * d["p_up" if sign > 0 else "p_dn"], y[eam])  # eq:ex-Z-market, sigma = -1 down
            p_act = p_act + sign * y[eam]
        C = 0.0
        if cm in y:
            add(cm, market_price(tree, case, cm) * hlen, y[cm])
            C = yq[cm]
            if status[eam] == "off" and not score:  # SEQ before gate 5: the CM award is offered as EAM (obligation,
                offered[eam] = C  # no EAM revenue or activation), so its headroom is reserved and (6) holds
        O = offered.get(eam, 0.0)  # noqa: E741 (O^m and C^m as in the formulation, S.md)
        if _zero(O) and _zero(C):
            continue
        cut = co.cm_penalty_factor * market_price(tree, case, cm)[:, hq] * DT if cm in y else 0.0
        if isinstance(O, Lin) or isinstance(C, Lin):
            B.add(O - C, ">")  # eq:ex-cm-to-eam (a decision: hard)
        elif np.any(C - O > 1e-9):  # fixed bids that do not offer the CM award (only possible in tests / by hand)
            short = np.maximum(np.asarray(C, float) - np.broadcast_to(O, (S, Q)), 0.0)
            slack(f"cm_{cm}_not_offered", (S, Q), cut, dev=DT, cat="cm", fix=short)
            C = np.asarray(C, float) - short
        u_cm = u_mf = 0.0
        if soft and not _zero(C):
            u_cm = slack(f"cm_{cm}", (S, Q), cut, dev=DT, cat="cm", ub=C)
        if soft and O is not C and not _zero(O - C):
            u_mf = slack(f"mfrr_{eam}", (S, Q), dev=DT, cat="mfrr", ub=O - C)
        held = O - u_cm - u_mf
        e_mf = DT * held + DT * (q_left - 1) * (C - u_cm)  # eq:ex-emfrr with held capacity
        if sign > 0:
            res_up, e_mf_up = res_up + held, e_mf_up + e_mf  # eq:ex-pres
        else:
            res_dn, e_mf_dn = res_dn + held, e_mf_dn + e_mf

    p_w = 0.0
    if "da" in y:
        p_w = y["da"]  # eq:ex-pW
        add("da", DT * d["da"], y["da"])

    # ---- operation of day D (one copy per leaf) -------------------------------------------------------------
    G = d["pv"]
    eps = G - np.asarray(tree.pv_fc)[None, :]
    eps[np.abs(eps) < 1e-6] = 0.0  # no numerical noise in the imbalance band
    P, E_lo, E_hi = a.bess_mw, case.soc_min, case.soc_max
    etc, etd = a.eta_charge, a.eta_discharge
    soc_lb, soc_ub = np.full((S, Q + 1), E_lo), np.full((S, Q + 1), E_hi)
    soc_lb[:, 0] = soc_ub[:, 0] = case.soc0
    soc_lb[:, -1] = soc_ub[:, -1] = case.socT  # hard everywhere; a shortfall shows up as imbalance beyond the band

    p_r = B.var((S, Q), 0.0, G, "p_R")  # eq:ex-renewable
    p_ch = B.var((S, Q), 0.0, P, "p_ch")  # eq:ex-battery-power (b^ch: case.exclusivity)
    p_dis = B.var((S, Q), 0.0, P, "p_dis")
    exclusive(p_ch, p_dis, P, case.exclusivity.scoring if score else case.exclusivity.leaves, "op")
    soc = B.var((S, Q + 1), soc_lb, soc_ub, "soc")
    free_imb, no_band = co.imbalance_mode == "free", co.imbalance_mode == "none"
    eps_b = np.zeros_like(eps) if no_band else eps  # "none": no tolerated band, all deviation is imbalance
    z_p = B.var((S, Q), 0.0, DT * np.maximum(eps_b, 0), "z_plus")  # eq:ex-imbalance
    z_m = B.var((S, Q), 0.0, DT * np.maximum(-eps_b, 0), "z_minus")
    net = p_r + p_dis - p_ch

    bal = DT * net - DT * p_act - z_p + z_m - DT * p_w  # eq:ex-balance
    # imbalance beyond the band: settled (and in planning penalised; scoring minimises it first)
    if soft or free_imb or no_band:
        dev_band = None if free_imb else 1.0  # energy not delivered (MWh); "free": only the imbalance price and fees
        s_bp = slack("band_up", (S, Q), dev=dev_band, cat="energy")
        s_bm = slack("band_dn", (S, Q), dev=dev_band, cat="energy")
        bal = bal - s_bp + s_bm
        add("imbalance", d["imb"], s_bp)
        add("imbalance", -d["imb"], s_bm)
        add("fees", -co.fee_imbalance, s_bp)
        add("fees", -co.fee_imbalance, s_bm)
    B.add(bal, "=")
    if not (_zero(res_up) and _zero(res_dn) and _zero(p_act)):
        # the same headroom in planning and scoring: the held reserves around the reference schedule (dispatch
        # without activation). Hard: a shortfall is capacity not held (u), which lowers res_up / res_dn.
        up, dn = p_dis - p_ch - p_act + res_up, p_dis - p_ch - p_act - res_dn
        B.add(up, "<", P)  # eq:ex-battery-headroom
        B.add(dn, ">", -P)
        B.add(up + p_r, "<", a.export_mw)  # eq:ex-grid-headroom
        B.add(dn + p_r, ">", -a.import_mw)
    B.add(net, "<", a.export_mw)  # eq:ex-grid
    B.add(net, ">", -a.import_mw)
    B.add(soc[:, 1:] - soc[:, :-1] - DT * etc * p_ch + DT / etd * p_dis, "=")  # eq:ex-soc
    e_up, e_dn = e_fcr_up + e_mf_up, e_fcr_dn + e_mf_dn
    if not (_zero(e_up) and _zero(e_dn)):
        # hard: e_up / e_dn hold only the held capacity (u releases its energy reservation)
        B.add(etd * soc[:, :-1] - e_up, ">", etd * E_lo)  # eq:ex-energy-start
        B.add(soc[:, :-1] + etc * e_dn, "<", E_hi)
        if not (_zero(e_fcr_up) and _zero(e_fcr_dn)):  # FCR only (the mFRR reservation is a budget for the hour)
            B.add(etd * soc[:, 1:] - e_fcr_up, ">", etd * E_lo)  # eq:ex-energy-end
            B.add(soc[:, 1:] + etc * e_fcr_dn, "<", E_hi)

    p_imp = p_exp = None
    if co.c_tar_imp > 0:  # eq:ex-withdrawal
        p_imp = B.var((S, Q), name="p_imp")
        B.add(p_imp + net, ">")
        add("grid_tariff", -DT * co.c_tar_imp, p_imp)
    if co.c_tar_exp > 0:  # export side (decisions.md R)
        p_exp = B.var((S, Q), name="p_exp")
        B.add(p_exp - net, ">")
        add("grid_tariff", -DT * co.c_tar_exp, p_exp)
    add("imbalance", d["imb"], z_p)  # eq:ex-Z-imbalance
    add("imbalance", -d["imb"], z_m)
    add("fees", -co.fee_imbalance, z_p)
    add("fees", -co.fee_imbalance, z_m)
    add("degradation", -DT * co.c_deg, p_ch)  # eq:ex-Z-asset
    add("degradation", -DT * co.c_deg, p_dis)

    # balanced plan: per stage-4 node (DA price known), a base schedule with the PV point forecast and no reserve
    # activation must deliver the DA position exactly, within the battery, PV and SoC limits incl. SoC_T.
    if not score and status["da"] == "free" and case.planning.balanced_plan:
        rep = np.unique(tree.node[4], return_index=True)[1]
        nb = len(rep)
        b_lb, b_ub = np.full((nb, Q + 1), E_lo), np.full((nb, Q + 1), E_hi)
        b_lb[:, 0] = b_ub[:, 0] = case.soc0
        b_lb[:, -1] = b_ub[:, -1] = case.socT
        b_r = B.var((nb, Q), 0.0, np.broadcast_to(np.asarray(tree.pv_fc, float), (nb, Q)), "b_R")
        b_ch = B.var((nb, Q), 0.0, P, "b_ch")
        b_dis = B.var((nb, Q), 0.0, P, "b_dis")
        # no burning DA energy on paper through the round-trip losses
        exclusive(b_ch, b_dis, P, case.exclusivity.balanced_plan, "plan")
        b_soc = B.var((nb, Q + 1), b_lb, b_ub, "b_soc")
        B.add(b_r + b_dis - b_ch - y["da"][rep], "=")
        B.add(b_soc[:, 1:] - b_soc[:, :-1] - DT * etc * b_ch + DT / etd * b_dis, "=")

    # ---- objective: expected profit -------------------------------------------------------------------------
    c, const = np.zeros(B.n), 0.0
    for lst in terms.values():
        for coef, x in lst:
            w = prob.reshape((-1,) + (1,) * (len(x.shape) - 1)) * coef
            x = Lin.of(x)
            const += float(np.broadcast_to(w * x.const, x.shape).sum())
            for k, j in x.terms:
                c += np.bincount(np.broadcast_to(j, x.shape).ravel(), np.broadcast_to(w * k, x.shape).ravel(), B.n)
    B.finish()
    if sos_pairs:
        xs = mdl.getVars()
        for ch, dis in sos_pairs:
            for i, j in zip(ch.terms[0][1].ravel(), dis.terms[0][1].ravel(), strict=False):
                mdl.addSOS(gp.GRB.SOS_TYPE1, [xs[i], xs[j]], [1.0, 2.0])
    for k, v in {**(_mip_params(case) if integer else DEFAULT_PARAMS), **(params or {})}.items():
        mdl.setParam(k, v)
    mdl.setMObjective(None, c, const, sense=gp.GRB.MAXIMIZE)
    build_time = time.perf_counter() - t_build

    runtime = 0.0
    dev_con, dev_dual = None, float("nan")
    if lex and deviation:  # lexicographic step 1: minimise deviations from commitments (MWh), then profit
        cb = np.zeros(B.n)
        for wgt, v in deviation:
            for k, j in v.terms:
                cb += np.bincount(np.broadcast_to(j, v.shape).ravel(), np.broadcast_to(wgt * k, v.shape).ravel(), B.n)
        mdl.setMObjective(None, cb, 0.0, sense=gp.GRB.MINIMIZE)
        runtime += _optimize(mdl)
        if mdl.SolCount:
            xs, nz = mdl.getVars(), np.flatnonzero(cb)
            # no deviation needed (every slack ~0, unweighted: a probability-weighted test passes real slacks in
            # unlikely leaves): fix the slacks at zero (a tolerance would let step 2 buy small slacks for profit)
            if max((xs[i].X for i in nz), default=0.0) <= 1e-7:
                for i in nz:
                    xs[i].UB = 0.0
                dev_dual = 0.0
            else:
                dev_con = mdl.addConstr(gp.quicksum(cb[i] * xs[i] for i in nz) <= mdl.ObjVal * (1 + 1e-6) + 1e-6)
        mdl.setMObjective(None, c, const, sense=gp.GRB.MAXIMIZE)
    runtime += _optimize(mdl)
    relaxed = False
    if integer and mdl.SolCount:
        _log.debug("MILP (%s, %s): %.1f s, status %d, gap %.4f", mode, "+".join(integer), mdl.Runtime, mdl.Status,
                   mdl.MIPGap)
    elif integer and mdl.Status == gp.GRB.TIME_LIMIT:  # no MILP solution in time: fall back to the LP relaxation
        _log.warning("MILP (%s, gate %d) found no solution in %.0f s: solved as LP", mode, tree.gate, mdl.Runtime)
        mdl, integer, relaxed = mdl.relax(), [], True
        for k, v in DEFAULT_PARAMS.items():
            mdl.setParam(k, v)
        mdl.Params.TimeLimit = gp.GRB.INFINITY
        runtime += _optimize(mdl)
    # barrier without crossover may stall just short of its tolerances (SUBOPTIMAL); the point is then used
    # (MILP: a time-limited solve uses its incumbent)
    if mdl.Status not in (gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL, gp.GRB.TIME_LIMIT) or mdl.SolCount == 0:
        msg = f"planning model ({mode}, gate {tree.gate}): Gurobi status {mdl.Status}"
        if mdl.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
            CACHE.mkdir(exist_ok=True)
            try:  # INF_OR_UNBD may be unbounded or (numerically) feasible: computeIIS then raises
                mdl.computeIIS()
                mdl.write(str(CACHE / "model_iis.ilp"))
                msg += f"; IIS written to {CACHE / 'model_iis.ilp'}"
            except gp.GurobiError as e:
                msg += f"; no IIS ({e})"
        raise RuntimeError(msg)

    # ---- results --------------------------------------------------------------------------------------------
    if dev_con is not None and not integer:  # EUR of profit per MWh of deviation allowed: the exact-penalty threshold
        try:
            dev_dual = float(dev_con.Pi)
        except (gp.GurobiError, AttributeError):
            pass
    xv = np.asarray(mdl.getAttr("X", mdl.getVars()))
    val = lambda e: Lin.of(e).value(xv)  # noqa: E731
    comps = {}
    for name, lst in terms.items():
        tot = np.zeros(S)
        for coef, x in lst:
            v = val(x)
            tot += np.broadcast_to(coef * v, v.shape).reshape(S, -1).sum(1)
        comps[name] = tot
    comps["total"] = sum(comps[c] for c in COMPONENTS)  # cash profit; the artificial deviation cost is excluded
    netv = val(net)
    ops = {"p_R": val(p_r), "p_ch": val(p_ch), "p_dis": val(p_dis), "soc": val(soc), "z_plus": val(z_p),
           "z_minus": val(z_m), "p_imp": np.maximum(-netv, 0) if p_imp is None else val(p_imp),
           "p_exp": np.maximum(netv, 0) if p_exp is None else val(p_exp)}
    # signed imbalance per quarter (MWh, + = long/surplus): within the PV band, beyond it (undelivered), total
    beyond = val(slack_vars["band_up"]) - val(slack_vars["band_dn"]) if "band_up" in slack_vars else np.zeros((S, Q))
    ops["imb_beyond_band"] = beyond
    ops["imbalance"] = ops["z_plus"] - ops["z_minus"] + beyond
    return Result(
        status=mdl.Status, objective=mdl.ObjVal, solve_time=runtime, build_time=build_time, prob=prob,
        mip_gap=mdl.MIPGap if integer else 0.0, relaxed=relaxed,
        components=comps,
        # rounded, and reserves clipped at 0 (barrier noise like -2e-6 MW would make a fixed award infeasible)
        bids={m: {"prices": np.array(g),
                  "volumes": np.round(val(x), 6) if m == "da" else np.maximum(np.round(val(x), 6), 0)}
              for m, (g, x) in curves.items()},
        y={m: val(v) for m, v in y.items()},
        offered={m: val(v) for m, v in offered.items()},
        ops=ops,
        slacks={k: val(v).reshape(S, -1).sum(1) for k, v in slack_vars.items()},
        slacks_q={k: val(v).reshape(S, -1) for k, v in slack_vars.items()},
        deviation={k: (np.broadcast_to(w, v.shape) * val(v)).reshape(S, -1).sum(1) for k, (w, v) in dev_vars.items()},
        dev_dual=dev_dual,
        status_by_market=status,
    )
