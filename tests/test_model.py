"""Planning LP (mmbid.model) on small synthetic trees."""
import numpy as np
import pytest

pytest.importorskip("gurobipy")

from mmbid import model  # noqa: E402
from mmbid.bids import Bid  # noqa: E402
from mmbid.case import Case, Costs  # noqa: E402
from mmbid.model import MARKETS, solve  # noqa: E402
from mmbid.schemas import Asset  # noqa: E402
from mmbid.tree import STAGE_KEYS, STAGE_MARKETS, Tree  # noqa: E402

OFFSETS = {"up": np.array([5.0, 20.0, 60.0, 150.0]), "dn": np.array([5.0, 20.0, 60.0, 150.0])}
ALL_BUT = lambda *keep: set(MARKETS) - set(keep)  # noqa: E731


def day(Q=96, S=1, rng=None, da=None):
    """Data arrays (S, ...) of a calm day: no activation, no PV, mFRR prices = DA."""
    rng = rng or np.random.default_rng(0)
    H = Q // 4
    da = np.full((S, Q), 50.0) if da is None else np.broadcast_to(da, (S, Q)).astype(float)
    z = np.zeros((S, Q))
    return {"fcr1": np.full((S, 1, H), 5.0), "cm": np.full((S, 2, H), 1.0), "da": da,
            "fcr2": np.full((S, 2, H), 5.0), "p_up": da.copy(), "p_dn": da.copy(), "imb": da.copy(),
            "u_up": z.copy(), "u_dn": z.copy(), "e_n_up": z.copy(), "e_n_down": z.copy(), "e_d_up": z.copy(),
            "pv": z.copy()}


def single(data, Q, gate=1):
    return Tree.single({k: v[0] for k, v in data.items()}, np.arange(Q) // 4, np.zeros(Q), OFFSETS, gate=gate)


def random_tree(branching, Q=96, seed=0):
    """Tree with the given children per node after stages 1..5; data revealed after stage k varies by stage-k+1
    node (by leaf for day-D keys)."""
    rng = np.random.default_rng(seed)
    S, H = int(np.prod(branching)), Q // 4
    node = {k: np.arange(S) // int(np.prod(branching[k - 1:])) for k in range(1, 6)}
    owner = {k: node[k + 1] if k < 5 else np.arange(S) for k in range(1, 6)}
    t = np.arange(Q)
    base_da = 60 + 40 * np.sin(2 * np.pi * (t - 30) / Q)
    pv_fc = np.clip(15 * np.sin(np.pi * (t - 28) / 48), 0, None)
    gen = {
        "fcr1": lambda n: 8 + 4 * rng.random((n, 1, H)),
        "cm": lambda n: 3 + 6 * rng.random((n, 2, H)),
        "da": lambda n: base_da + 25 * rng.standard_normal((n, 1)) + 10 * rng.standard_normal((n, Q)),
        "fcr2": lambda n: 6 + 6 * rng.random((n, 2, H)),
    }
    data = {}
    for k, keys in STAGE_KEYS.items():
        n = owner[k].max() + 1
        for key in keys:
            if key in gen:
                data[key] = gen[key](n)[owner[k]]
    u_up = (rng.random((S, Q)) < 0.25).astype(float)
    u_dn = (1 - u_up) * (rng.random((S, Q)) < 0.3)
    da = data["da"]
    data["p_up"] = da + u_up * rng.exponential(40, (S, Q))
    data["p_dn"] = da - u_dn * rng.exponential(30, (S, Q))
    data["imb"] = np.where(u_up > 0, data["p_up"], np.where(u_dn > 0, data["p_dn"], da))
    data["u_up"], data["u_dn"] = u_up, u_dn
    data["e_n_up"] = 0.03 * rng.random((S, Q))
    data["e_n_down"] = 0.03 * rng.random((S, Q))
    data["e_d_up"] = 0.005 * rng.random((S, Q))
    data["pv"] = np.clip(pv_fc * (1 + 0.3 * rng.standard_normal((S, 1))) + rng.standard_normal((S, Q)), 0, 20)
    data["pv"][:, pv_fc == 0] = 0.0
    return Tree(np.full(S, 1 / S), node, data, t // 4, pv_fc, OFFSETS)


def check_total(res):
    # objective = cash profit + the artificial deviation cost (penalty rule; zero under the lexicographic rule)
    dev = res.expected(model.DEV_COMPONENT) if model.DEV_COMPONENT in res.components else 0.0
    # rel 1e-5: barrier without crossover leaves ~1e-6 slack values, priced at C_dev = 10 000 in the objective
    assert res.objective == pytest.approx(res.expected("total") + dev, rel=1e-5, abs=1e-4)


def test_da_arbitrage_hand_checked():
    Q = 8
    d = day(Q, da=np.r_[np.full(4, 10.0), np.full(4, 100.0)])
    # pinned to the values this hand check was written for (defaults changed 3 Dec 2026)
    case = Case(asset=Asset(eta_charge=0.95, eta_discharge=0.95), costs=Costs(c_deg=10.0, c_tar_imp=0.0))
    res = solve(single(d, Q), case, off=ALL_BUT("da"))
    # charge 10 MW for 1 h (10 MWh bought), SoC +9.5; discharge it: 9.5 * 0.95 = 9.025 MWh sold
    expected = 9.025 * 100 - 10 * 10 - 10.0 * (10 + 9.025)
    assert res.objective == pytest.approx(expected, abs=1e-4)
    assert res.expected("da") == pytest.approx(9.025 * 100 - 100, abs=1e-4)
    check_total(res)


def test_fixed_bid_clearing():
    Q = 8
    rng = np.random.default_rng(1)
    d = day(Q, S=3, da=rng.uniform(20, 80, (3, Q)))
    tree = Tree(np.full(3, 1 / 3), {k: (np.arange(3) if k >= 3 else np.zeros(3, int)) for k in range(1, 6)},
                d, np.arange(Q) // 4, np.zeros(Q), OFFSETS)
    prices = np.tile(np.array([-500.0, 30.0, 60.0, 4000.0]), (Q, 1))
    bid = Bid("da", prices, np.tile(np.array([-2.0, -1.0, 1.0, 2.0]), (Q, 1)))
    res = solve(tree, Case(), fixed={"da": bid}, off=ALL_BUT("da"))
    for s in range(3):
        np.testing.assert_allclose(res.y["da"][s], bid.clear(d["da"][s]), atol=1e-9)
    assert "da" not in res.bids


def test_non_anticipativity_by_construction():
    tree = random_tree([1, 1, 1, 1, 2], Q=16, seed=2)
    res = solve(tree, Case())
    assert res.bids["da"]["volumes"].shape[0] == 1
    assert res.bids["eam_up"]["volumes"].shape[0] == 1
    np.testing.assert_allclose(res.y["da"][0], res.y["da"][1])
    check_total(res)


def test_volume_bids_are_price_independent():
    tree = random_tree([2, 2, 2, 2, 2])
    case = Case()
    curves = solve(tree, case)
    flat = solve(tree, case.model_copy(update={"planning": case.planning.model_copy(update={"volume_bids": True})}))
    for m, b in flat.bids.items():
        if not m.startswith("eam"):
            assert np.ptp(b["volumes"], axis=-1).max() < 1e-4, m
            node = tree.node[model.MARKET_STAGE[m]]
            assert np.allclose(flat.y[m], b["volumes"][node, :, 0], atol=1e-4), m  # accepted in every scenario
    assert flat.objective < curves.objective - 1.0  # a restriction, and it binds here
    check_total(flat)


def test_cm_obligation():
    tree = random_tree([1, 2, 2, 1, 3], Q=24, seed=3)
    tree.data["cm"] = tree.data["cm"] * 0 + 40.0  # attractive CM
    res = solve(tree, Case())
    hq = tree.hq
    assert res.y["cm_up"].max() > 0.5
    for m, eam in (("cm_up", "eam_up"), ("cm_dn", "eam_dn")):
        assert np.all(res.offered[eam] >= res.y[m][:, hq] - 1e-6)
    assert sum(v.sum() for v in res.slacks.values()) < 1e-6


def test_score_mode_settles_infeasible_commitments():
    Q = 16
    d = day(Q)
    tree = single(d, Q, gate=6)
    fixed = {"da": Bid.price_taking("da", np.full(Q, 20.0), -500, 4000),  # 20 MW sold, no PV, 10 MW battery
             "fcrn2": Bid.price_taking("fcrn2", np.full(Q // 4, 8.0), 0, 1000),
             "cm_up": Bid.price_taking("cm_up", np.full(Q // 4, 5.0), 0, 1000)}  # no EAM offered
    res = solve(tree, Case(), fixed=fixed, off={"cm_dn", "fcrn1", "fcrd1", "eam_up", "eam_dn"}, mode="score")
    assert res.expected("penalty") < 0  # CM and FCR shortfalls only; undelivered energy is imbalance
    # SoC_T = SoC_0 and no PV: none of the 20 MW can be delivered net, so at least all of it is undelivered. Step 1
    # minimises the sum of all deviations (MWh), so it may trade a little more undelivered energy for headroom.
    assert res.slacks["band_dn"].sum() >= 20.0 * Q * 0.25 * (1 - 1e-4)
    assert res.slacks["cm_cm_up_not_offered"].sum() == pytest.approx(5.0 * Q)  # fixed bids, no EAM offered
    assert res.slacks["fcr_fcrn2"].sum() > 0
    check_total(res)


def test_score_reserves_unactivated_eam():
    """Scoring reserves the full offered EAM volume, also when it is not activated (decisions.md R, 2 Dec 2026)."""
    Q = 8
    tree = single(day(Q), Q, gate=6)  # calm day: mFRR price = DA, so the EAM bid (priced far above) is not activated
    fixed = {"eam_up": Bid.price_taking("eam_up", np.full(Q, 15.0), 3000, 4000)}  # 15 MW offered, 10 MW battery
    res = solve(tree, Case(), fixed=fixed, off={"fcrn2", "cm_up", "cm_dn", "da", "fcrn1", "fcrd1", "eam_dn"},
                mode="score")
    assert res.y["eam_up"].sum() == pytest.approx(0.0)
    assert res.slacks["mfrr_eam_up"].sum() == pytest.approx(5.0 * Q, rel=1e-4)  # 15 - 10 MW not held each quarter
    assert res.expected("penalty") == pytest.approx(0.0, abs=1e-6)  # a deviation, not a cost


def test_soc_boundaries():
    tree = random_tree([1, 2, 2, 1, 2], Q=16, seed=4)
    case = Case()
    res = solve(tree, case)
    np.testing.assert_allclose(res.ops["soc"][:, 0], case.soc0)
    np.testing.assert_allclose(res.ops["soc"][:, -1], case.socT, atol=1e-6)


def test_eev_price_taking_clears_to_volume():
    Q = 8
    d = day(Q, da=np.full(Q, 50.0))
    d["p_up"][:] = 120.0  # regulated both ways in the data, so EAM bids at the extreme points are activated
    d["p_dn"][:] = 0.0
    vols = {"da": np.full(Q, 1.0), "fcrn2": np.full(2, 1.0), "cm_up": np.full(2, 1.0),
            "eam_up": np.full(Q, 1.5), "eam_dn": np.full(Q, 1.5)}
    lims = {"da": (-500, 4000), "eam_up": (50.01, 100), "eam_dn": (0, 49.99)}
    fixed = {m: Bid.price_taking(m, v, *lims.get(m, (0, 1))) for m, v in vols.items()}
    res = solve(single(d, Q, gate=6), Case(), fixed=fixed, off={"cm_dn", "fcrn1", "fcrd1"}, mode="score")
    for m, v in vols.items():
        np.testing.assert_allclose(res.y[m][0], v)


def test_large_tree_timing():
    tree = random_tree([2, 2, 4, 2, 5], Q=96, seed=5)
    res = solve(tree, Case())
    print(f"\n160 leaves x 96 q: build {res.build_time:.2f} s, solve {res.solve_time:.2f} s, "
          f"E[profit] {res.objective:.0f}, " + ", ".join(f"{c} {res.expected(c):.0f}" for c in res.components))
    assert tree.n == 160
    assert res.bids["da"]["volumes"].shape == (4, 96, 14)
    # deviations exist in every problem (plan_soft); a free problem needs none, up to barrier tolerance (no crossover)
    assert sum(res.prob @ v for v in res.slacks.values()) < 1e-3
    assert res.build_time + res.solve_time < 60
    check_total(res)
    b = res.bid("fcrn2")
    assert b.prices.shape == (24, 9) and np.all(np.diff(b.volumes, axis=-1) >= -1e-6)  # 8 quantiles + floor
    assert np.all(b.prices[:, 0] <= 0.0) and np.allclose(b.volumes[:, 0], b.volumes[:, 1])  # flat below scenarios


def subtree(tree, real, gate):
    """Gate-`gate` tree: the scenarios that share the realised leaf's path up to stage gate - 1."""
    keep = np.ones(tree.n, bool)
    for k in range(2, gate + 1):
        keep &= tree.node[k] == tree.node[k][real]
    idx = np.where(keep)[0]
    node = {k: np.unique(tree.node[k][idx], return_inverse=True)[1] for k in range(gate, 6)}
    return Tree(tree.prob[idx] / tree.prob[idx].sum(), node, {k: v[idx] for k, v in tree.data.items()},
                tree.hq, tree.pv_fc, tree.eam_offsets, gate=gate)


@pytest.mark.parametrize("Q", [92, 100])
def test_roll_through_gates_and_score(Q):
    """Backtest pattern on a DST day: submit the root curve at each gate, then score on the realised leaf."""
    tree, real, fixed = random_tree([2, 1, 2, 2, 2], Q=Q, seed=8), 5, {}
    for g in range(1, 6):
        res = solve(subtree(tree, real, g), Case(), fixed=fixed)
        assert all(v.max() < 1e-4 for v in res.slacks.values())  # earlier commitments stay feasible
        fixed.update({m: res.bid(m) for m in STAGE_MARKETS[g] if m in res.bids})
    assert set(fixed) == set(MARKETS)
    one = Tree.single({k: v[real] for k, v in tree.data.items()}, tree.hq, tree.pv_fc, OFFSETS, gate=6)
    res = solve(one, Case(), fixed=fixed, mode="score")
    assert res.expected("penalty") > -1.0
    check_total(res)


def test_da_floor_by_delivery_day():
    from datetime import date
    case = Case()
    assert case.for_day(date(2026, 5, 28)).market.da_price_min == -500.0
    assert case.for_day(date(2026, 5, 29)).market.da_price_min == -600.0
