"""Scenario generator against the tree.py contract (real data, small branching)."""
from datetime import date, timedelta

import numpy as np
import pytest

from mmbid.case import Case
from mmbid.market import MarketData
from mmbid.scenarios import ScenarioBuilder, reduce_tree, revealed_from_day
from mmbid.tree import DAY_KEYS, STAGE_KEYS, STAGES, Tree

D = date(2026, 3, 3)
BRANCHING = [2, 2, 2, 2, 3]


@pytest.fixture(scope="module")
def setup():
    md = MarketData()
    case = Case(planning={"branching": BRANCHING})
    sb = ScenarioBuilder(md, case)
    return md, case, sb, sb.prepare(D)


def check_shapes(t: Tree, case: Case):
    S, Q, H = t.n, t.n_q, t.n_h
    m = case.market
    shapes = {"fcr1": (S, len(m.fcr_d2_products), H), "cm": (S, 2, H), "da": (S, Q),
              "fcr2": (S, len(m.fcr_d1_products), H), **{k: (S, Q) for k in DAY_KEYS}}
    assert set(shapes) <= set(t.data)
    for k, sh in shapes.items():
        assert t.data[k].shape == sh, k
        assert np.isfinite(t.data[k]).all(), k
    assert t.pv_fc.shape == (Q,)
    for k in ("up", "dn"):
        o = t.eam_offsets[k]
        assert (o > 0).all() and (np.diff(o) > 0).all()
    assert np.isclose(t.prob.sum(), 1) and (t.prob > 0).all()


def check_nonanticipativity(t: Tree):
    for k in t.node:
        for nid in np.unique(t.node[k]):
            sel = t.node[k] == nid
            for j in [j for j in STAGES if j < k]:
                for key in STAGE_KEYS[j]:
                    assert np.ptp(t.data[key][sel], axis=0).max() == 0, (k, key)


def test_prepare_past_only(setup):
    md, case, sb, prep = setup
    assert all(j <= D - timedelta(days=3) for j in prep["hist_days"])
    assert all(j <= D - timedelta(days=2) for j in prep["days"])
    n = len(prep["hist_days"])
    assert n > 30
    assert prep["candidates"]["da"].shape == (n, md.day(D).n_q)
    assert prep["sigma_pv"].shape == prep["pv_fc"].shape and (prep["sigma_pv"] >= 0).all()


@pytest.mark.parametrize("gate", [1, 2, 3, 4, 5])
def test_tree_contract(setup, gate):
    md, case, sb, prep = setup
    day = md.day(D)
    rev = revealed_from_day(day, gate - 1, case.market)
    t = sb.tree(prep, gate, rev)
    check_shapes(t, case)
    assert t.gate == gate and set(t.node) == {k for k in STAGES if k >= gate}
    # k-medoids may leave small clusters (singleton outliers) with fewer members than the branching factor
    full = gate >= 4  # few enough levels that every node has enough members
    for k in t.node:
        target = int(np.prod(BRANCHING[gate - 1:k - 1]))
        assert t.n_nodes(k) == target if full else t.n_nodes(k) <= target
        assert set(np.unique(t.node[k])) == set(range(t.n_nodes(k)))
    assert t.n == int(np.prod(BRANCHING[gate - 1:])) if full else t.n <= int(np.prod(BRANCHING[gate - 1:]))
    check_nonanticipativity(t)
    for key, v in rev.items():
        assert np.allclose(t.data[key], v[None]), key
    # mFRR / imbalance prices consistent with the scenario's DA
    d = t.data
    assert np.allclose(d["imb"], np.where(d["u_up"] > 0, d["p_up"], np.where(d["u_dn"] > 0, d["p_dn"], d["da"])))
    assert (d["p_up"] >= d["da"] - 1e-9).all() and (d["p_dn"] <= d["da"] + 1e-9).all()


def test_tail_option(setup):
    md, case, sb, prep = setup
    case2 = case.model_copy(deep=True)
    case2.planning.tail_share = 0.1
    t = ScenarioBuilder(md, case2).tree(prep, 5, revealed_from_day(md.day(D), 4, case.market))
    n = len(prep["hist_days"])
    n_tail = max(1, round(0.1 * n))
    assert t.n == BRANCHING[-1] + n_tail
    assert np.isclose(t.prob.sum(), 1)
    assert np.isclose(np.sort(t.prob)[:n_tail], 1 / n).all()
    check_nonanticipativity(t)


def test_ev_tree(setup):
    md, case, sb, prep = setup
    rev = revealed_from_day(md.day(D), 2, case.market)
    t0, t1 = sb.ev_tree(prep, 3, rev), sb.ev_tree(prep, 3, rev, k_sigma=1.0)
    check_shapes(t0, case)
    assert t0.n == 1 and set(t0.node) == {3, 4, 5}
    assert np.allclose(t0.data["cm"][0], rev["cm"])
    assert np.allclose(t0.data["pv"][0], prep["candidates"]["pv"].mean(0))  # Planning.d_pv = "scenario_mean"
    assert (t1.data["pv"] <= t0.data["pv"] + 1e-9).all()
    assert ((t0.data["u_up"] >= 0) & (t0.data["u_up"] <= 1)).all()


def test_realised(setup):
    md, case, sb, prep = setup
    day = md.day(D)
    t = sb.realised(D, prep["eam_offsets"])
    check_shapes(t, case)
    assert t.node == {} and t.gate == 6
    assert np.allclose(t.data["da"][0], day.da) and np.allclose(t.data["imb"][0], day.imb)
    assert np.allclose(t.data["pv"][0], case.asset.pv_mw * day.pv)
    assert np.allclose(t.data["fcr2"][0, 1], day.fcr[("DU", 2)])
    assert np.allclose(t.data["cm"][0, 1], day.cm["down"])


def test_dst_day(setup):
    md, case, sb, _ = setup
    d = date(2026, 3, 29)  # spring DST: 92 quarters, 23 hours
    day = md.day(d)
    assert day.n_q == 92 and day.n_h == 23
    prep = sb.prepare(d)
    t = sb.tree(prep, 4, revealed_from_day(day, 3, case.market))
    check_shapes(t, case)
    check_nonanticipativity(t)
    assert t.n_q == 92 and t.n_h == 23


# ---------------------------------------------------------------------------------------------- bootstrap expansion
BOOT = [5, 5, 4, 5, 2]  # nominal 1000 leaves from ~88 candidate days


def _synthetic(n: int, q: int = 8, h: int = 4, seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    c = {"fcr1": rng.normal(size=(n, 1, h)), "cm": rng.normal(size=(n, 2, h)), "da": rng.normal(50, 10, (n, q)),
         "fcr2": rng.normal(size=(n, 2, h)), "s_up": rng.exponential(5, (n, q)), "s_dn": rng.exponential(5, (n, q)),
         "pv": rng.uniform(0, 1, (n, q))}
    up = (rng.uniform(size=(n, q)) < 0.4).astype(float)
    c["u_up"], c["u_dn"] = up, (1 - up) * (rng.uniform(size=(n, q)) < 0.5)
    for k in ("e_n_up", "e_n_down", "e_d_up"):
        c[k] = rng.uniform(0, 1, (n, q))
    return c


@pytest.mark.parametrize("gate", [1, 2, 3, 4, 5])
def test_bootstrap_exact_leaves_real(setup, gate):
    """Bootstrap expansion: exactly prod(branching[gate-1:]) leaves and nodes at every gate, valid tree."""
    md, case, _, prep = setup
    cb = case.model_copy(deep=True)
    cb.planning.branching, cb.planning.bootstrap_expand = BOOT, True
    rev = revealed_from_day(md.day(D), gate - 1, cb.market)
    t = ScenarioBuilder(md, cb).tree(prep, gate, rev)
    nominal = int(np.prod(BOOT[gate - 1:]))
    assert t.n == nominal and t.meta["leaves"] == nominal and t.meta["nominal_leaves"] == nominal
    for k in t.node:
        assert t.n_nodes(k) == int(np.prod(BOOT[gate - 1:k - 1]))
        assert set(np.unique(t.node[k])) == set(range(t.n_nodes(k)))
    check_shapes(t, cb)
    check_nonanticipativity(t)
    for key, v in rev.items():
        assert np.allclose(t.data[key], v[None]), key
    # leaves are drawn from the ~88 candidate days: repeated / recombined paths, reported as such
    assert t.meta["bootstrap_expand"] and t.meta["unique_leaf_days"] <= len(prep["hist_days"])
    assert t.meta["unique_paths"] <= t.n and np.isclose(t.meta["duplication"], t.n / t.meta["unique_paths"])
    if gate == 1:
        assert t.meta["bootstrap_draws"] > 0 and t.meta["unique_paths"] < t.n


def test_bootstrap_default_off(setup):
    """Default (no bootstrap): the tree is capped by the candidate pool, as before; no draws, no duplicates."""
    md, case, _, prep = setup
    assert case.planning.bootstrap_expand is False
    c2 = case.model_copy(deep=True)
    c2.planning.branching = BOOT
    t = ScenarioBuilder(md, c2).tree(prep, 1, {})
    assert t.n < int(np.prod(BOOT)) and t.meta["bootstrap_draws"] == 0 and t.meta["unique_paths"] == t.n
    c = {k: v.copy() for k, v in prep["candidates"].items()}
    a, b = reduce_tree(c, BOOT, 1, 0), reduce_tree(c, BOOT, 1, 0, 0.0, False)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2])


def test_bootstrap_reproducible_and_probabilities():
    c = _synthetic(12)
    runs = [reduce_tree(c, BOOT, 1, s, bootstrap=True) for s in (0, 0, 1)]
    (p0, n0, r0), (p1, n1, r1), (p2, _, r2) = runs
    assert np.array_equal(p0, p1) and np.array_equal(r0, r1) and all(np.array_equal(n0[k], n1[k]) for k in n0)
    assert not (np.array_equal(r0, r2) and np.array_equal(p0, p2))  # another seed, another bootstrap
    for p, _, r in runs:
        assert len(p) == 1000 and np.isclose(p.sum(), 1) and (p > 0).all()
        assert set(np.unique(r[:, 0])) <= set(range(12))
    # probabilities = bootstrap/cluster counts: one parent of 3 members split into 6 leaves -> multiples of 1/6
    p, _, r = reduce_tree(_synthetic(3), [1, 1, 1, 1, 6], 5, 0, bootstrap=True)
    assert len(p) == 6 and np.allclose(p * 6, np.round(p * 6)) and set(r[:, 4]) == {0, 1, 2}
    # each stage-k node's probability is the sum of its leaves, and its children add up to it
    p, node, _ = runs[0]
    for k in (2, 3, 4, 5):
        for pid in np.unique(node[k - 1]):
            kids = np.unique(node[k][node[k - 1] == pid])
            assert np.isclose(sum(p[node[k] == nid].sum() for nid in kids), p[node[k - 1] == pid].sum())
            assert all(len(np.unique(node[k - 1][node[k] == nid])) == 1 for nid in kids)  # one parent per node


def test_bootstrap_rejects_tail_share():
    with pytest.raises(ValueError):
        reduce_tree(_synthetic(10), BOOT, 1, 0, tail_share=0.1, bootstrap=True)


def test_mfrr_activation_against_dominating_direction(setup):
    """mFRR can be activated against the dominating direction (eSett handbook §7.1): the down price is kept in
    up-dominated quarters, while the imbalance price still follows the dominating direction."""
    md, case, sb, prep = setup
    days = [D - timedelta(days=k) for k in range(3, 33)]
    against = 0
    for j in days:
        day = md.day(j)
        up_dom = day.u_up > 0
        against += int(((day.p_dn < day.da - 0.01) & up_dom).sum())
        assert np.allclose(day.imb[up_dom], day.p_up[up_dom])
    assert against > 0
    c = prep["candidates"]
    assert ((c["s_dn"] > 0.01) & (c["u_up"] > 0)).any()


@pytest.mark.parametrize("mode", ["levels", "paths"])
def test_ev_curves(setup, mode):
    """EV's curves: legal (prices strictly increasing, volumes non-decreasing), within S's bounds, and they react."""
    pytest.importorskip("gurobipy")
    from mmbid.backtest import plan_day, setup_day

    md, case, _, _ = setup
    case = case.model_copy(update={"planning": case.planning.model_copy(update={"ev_curves": mode})})
    sb = ScenarioBuilder(md, case)
    prep, real = setup_day(sb, case, D)
    if mode == "paths":  # a few candidate paths are enough for the test
        prep = {**prep, "candidates": {k: v[:6] for k, v in prep["candidates"].items()}}
    bids, _ = plan_day(sb, case, prep, real, "D")
    reacts = False
    for m, b in bids.items():
        if m.startswith("eam"):
            continue
        assert (np.diff(b.prices, axis=1) > 0).all() and (np.diff(b.volumes, axis=1) >= -1e-9).all(), m
        assert b.volumes.max() <= 30 + 1e-6 and b.volumes.min() >= (-10 - 1e-6 if m == "da" else 0), m
        reacts |= np.ptp(b.volumes, axis=1).max() > 0.1
    assert reacts


def test_root_branching(setup):
    """The closing auction gets root_branching outcomes at every gate; later stages keep `branching`."""
    _, case, sb, prep = setup
    wide = ScenarioBuilder(sb.md, case.model_copy(update={"planning": case.planning.model_copy(
        update={"branching": [2, 2, 2, 2, 2], "root_branching": 6})}))
    day = sb.md.day(D)
    for gate in STAGES:
        t = wide.tree(prep, gate, revealed_from_day(day, gate - 1))
        check_nonanticipativity(t)
        assert t.meta["branching"][gate - 1] == 6 and t.meta["branching"][gate:] == [2] * (5 - gate)
        assert t.n_nodes(gate) == 1 and (t.n_nodes(gate + 1) if gate < 5 else t.n) == 6


def test_fan_from(setup):
    """From the fan gate on: one root, one scenario per candidate day with its own data; before it, the normal tree."""
    _, case, sb, prep = setup
    fan = ScenarioBuilder(sb.md, case.model_copy(
        update={"planning": case.planning.model_copy(update={"fan_from": 3})}))
    day, n = sb.md.day(D), len(prep["hist_days"])
    for gate in STAGES:
        t, base = (b.tree(prep, gate, revealed_from_day(day, gate - 1)) for b in (fan, sb))
        check_nonanticipativity(t)
        if gate < 3:
            assert t.n == base.n and np.array_equal(t.data["da"], base.data["da"])
            continue
        assert t.n == n and t.n_nodes(gate) == 1 and np.allclose(t.prob, 1 / n)
        assert all(t.n_nodes(k) == n for k in STAGES if k > gate)
        assert sorted(t.meta["leaf_days"]) == sorted(prep["hist_days"])
