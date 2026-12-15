"""Scenario tree of the planning model (contract shared by scenarios.py, model.py and backtest.py).

Stages (decisions.md R). Stage k submits the bids of STAGE_MARKETS[k]; the data in STAGE_KEYS[k] is revealed
after stage k (it is identical across scenarios sharing the stage-k node). Stage 6 = day D, operation only,
one leaf per scenario.

    k  gate            bids                     revealed after the stage
    1  D-2 17:30       fcrn2                    fcr1
    2  D-1 07:30       cm_up, cm_dn             cm
    3  D-1 12:00       da                       da
    4  D-1 18:00       fcrn1, fcrd1             fcr2
    5  D-1 23:15       eam_up, eam_dn (96 q)    day D: p_up, p_dn, imb, u_up, u_dn, e_*, pv

Node form: a stage-k decision exists once per stage-k node. `node[k][s]` is the stage-k node of scenario s,
`prob[s]` the scenario (= leaf) probability. A tree built at gate g has stages < g already revealed: their data
is the realised data in every scenario and `node[k]` exists only for k >= g.

Data arrays (S = scenarios, Q = quarters of the day (92/96/100), H = hours, P = products):
    fcr1  (S, P2, H)  FCR D-2 prices, products case.market.fcr_d2_products       EUR/MW/h
    cm    (S, 2, H)   mFRR CM prices, [up, down]                                EUR/MW/h
    da    (S, Q)      DA prices                                                 EUR/MWh
    fcr2  (S, P1, H)  FCR D-1 prices, products case.market.fcr_d1_products      EUR/MW/h
    p_up, p_dn (S, Q) marginal mFRR activation prices (= DA without activation)  EUR/MWh
    imb   (S, Q)      single imbalance price                                    EUR/MWh
    u_up, u_dn (S, Q) 1 if the dominating direction is up / down (imbalance price only)
    e_n_up, e_n_down, e_d_up (S, Q)  FCR activation energy per MW committed     MWh/MW per quarter
    pv    (S, Q)      available PV                                              MW
`hq` (Q,) maps each quarter to its hour; `pv_fc` (Q,) is the PV point forecast in MW (G^F of the
imbalance bound); `eam_offsets` {"up": (I,), "dn": (I,)} the EAM price offsets R_i from DA.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STAGES = (1, 2, 3, 4, 5)
STAGE_MARKETS = {1: ("fcrn2",), 2: ("cm_up", "cm_dn"), 3: ("da",), 4: ("fcrn1", "fcrd1"), 5: ("eam_up", "eam_dn")}
MARKET_STAGE = {m: k for k, ms in STAGE_MARKETS.items() for m in ms}
DAY_KEYS = ("p_up", "p_dn", "imb", "u_up", "u_dn", "e_n_up", "e_n_down", "e_d_up", "pv")
STAGE_KEYS = {1: ("fcr1",), 2: ("cm",), 3: ("da",), 4: ("fcr2",), 5: DAY_KEYS}
HOURLY_MARKETS = ("fcrn2", "cm_up", "cm_dn", "fcrn1", "fcrd1")


@dataclass
class Tree:
    prob: np.ndarray  # (S,) leaf probabilities, sum 1
    node: dict[int, np.ndarray]  # stage k (>= gate) -> (S,) node id 0..n_k-1
    data: dict[str, np.ndarray]  # see module docstring
    hq: np.ndarray  # (Q,) hour of each quarter
    pv_fc: np.ndarray  # (Q,) MW, G^F
    eam_offsets: dict[str, np.ndarray]  # "up"/"dn" -> (I,) EUR/MWh, increasing distance from DA
    gate: int = 1
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.prob)

    @property
    def n_q(self) -> int:
        return len(self.hq)

    @property
    def n_h(self) -> int:
        return int(self.hq.max()) + 1

    def n_nodes(self, k: int) -> int:
        return int(self.node[k].max()) + 1

    def node_prob(self, k: int) -> np.ndarray:
        """(n_k,) probability of each stage-k node."""
        return np.bincount(self.node[k], weights=self.prob, minlength=self.n_nodes(k))

    def node_value(self, k: int, key: str) -> np.ndarray:
        """(n_k, ...) data of `key` at each stage-k node; `key` must be revealed at a stage < k."""
        first = np.unique(self.node[k], return_index=True)[1]
        return self.data[key][first]

    @classmethod
    def single(cls, data: dict[str, np.ndarray], hq: np.ndarray, pv_fc: np.ndarray,
               eam_offsets: dict[str, np.ndarray], gate: int = 1, meta: dict | None = None) -> Tree:
        """One-scenario tree (EV problem, or the realised day for scoring). `data` arrays without the S axis."""
        return cls(np.ones(1), {k: np.zeros(1, int) for k in STAGES if k >= gate},
                   {k: np.asarray(v)[None] for k, v in data.items()}, hq, pv_fc, eam_offsets, gate, meta or {})
