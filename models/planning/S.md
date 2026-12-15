## Purpose

S places all bids for delivery day $D$ in the order the markets close: FCR-N D-2 → mFRR CM → DA → FCR-N and FCR-D up D-1 → mFRR EAM curves for all 96 quarters. It is a multistage stochastic LP on a scenario tree. Day $D$ is one stage with perfect foresight over operation. All bids are price–quantity curves (Boomsma, Juul & Fleten 2014), so each order is legal and non-anticipative, and the model stays linear.

Design: `grillme-prosjektoppgave/decisions.md`, section R. This page states the model in scenario form, following `proposed_formulation/mathematical_model.tex`. The code (`src/mmbid/model.py`) uses the equivalent node form, with one variable per tree node. Equation numbers here are shared by [D.md](D.md) and [SEQ.md](SEQ.md), which list only their differences from S.

## Stages and information

| Stage $k$ | Clock time | Newly known | Decisions |
|---|---|---|---|
| 1 | D-2 17:30 | forecasts | $x^{\mathrm{FCRN2}}$ |
| 2 | D-1 07:30 | $\rho^{\mathrm{FCRN2}}$ | $x^{\mathrm{CM}\uparrow}, x^{\mathrm{CM}\downarrow}$ |
| 3 | D-1 12:00 | $\rho^{\mathrm{CM}\uparrow}, \rho^{\mathrm{CM}\downarrow}$ | $x^{\mathrm{DA}}$ |
| 4 | D-1 18:00 | $\rho^{\mathrm{DA}}$ | $x^{\mathrm{FCRN1}}, x^{\mathrm{FCRD1}}$ |
| 5 | D-1 23:15 | $\rho^{\mathrm{FCRN1}}, \rho^{\mathrm{FCRD1}}$ | $x^{\mathrm{EAM}\uparrow}, x^{\mathrm{EAM}\downarrow}$ for all $t \in \mathcal T$ |
| 6 (day $D$) | all of day $D$ | $\rho^{\mathrm{EAM}\uparrow}_t, \rho^{\mathrm{EAM}\downarrow}_t, \rho^{\mathrm{IMB}}_t, A_t, G_t$ | operation of every quarter |

Stage 5 is timed at 23:15 D-1, the T-45 gate closure of the first quarter (method art. 61(3)), the latest time at which all 96 curves can be fixed at once. Statnett's 21:30 deadline for CM-backed EAM bids (art. 42(2)) needs no stage of its own: the CM-to-EAM link is a hard constraint, and no data in the tree is revealed between 18:00 and 23:15, so bids fixed at 23:15 equal those the operator could send at 21:30. Fixing all 96 curves at D-1 is a simplification of the planning model (re-bidding up to each quarter's gate closure belongs to the operational model).

$g(m)$ is the stage at which market $m$ closes. The tree branches after each of stages 1–5 (`branching`, default $[2, 2, 4, 2, 5]$, at most 160 scenarios; k-medoids may merge identical candidates, so trees are often smaller).

## Sets, data and parameters

| Symbol | Meaning |
|---|---|
| $t \in \mathcal T$, $\Delta = 0.25$ h | quarters of day $D$ (96; 92/100 on DST days) |
| $h \in \mathcal H$, $\mathcal T_h$, $h(t)$ | hours of day $D$, their quarters, and the hour of quarter $t$ |
| $Q_t$ | quarters left in the hour of $t$, including $t$ ($Q_t = 4, 3, 2, 1$) |
| $s \in \mathcal S$, $\pi_s$ | scenarios (root-to-leaf paths) and probabilities |
| $\mathcal S_k(s)$ | scenarios that share the history of $s$ up to stage $k$ |
| $m \in \mathcal M$ | markets: FCRN2, CM↑, CM↓, DA, FCRN1, FCRD1, EAM↑, EAM↓ |
| $\mathcal M^{\mathrm{FCR}}$, $\mathcal M^{\mathrm{FCRN}}$ | {FCRN2, FCRN1, FCRD1} and {FCRN2, FCRN1} |
| $i = 1, \dots, I^m$ | price points $\hat\rho^m_{tis}$ of the bid curve of market $m$ |
| $\rho^m_{ts}$ | clearing price (capacity: €/MW/h, constant within the hour; energy: €/MWh) |
| $\rho^{\mathrm{IMB}}_{ts}$ | imbalance price (= mFRR price in the dominating direction, otherwise the DA price). The mFRR EAM prices $\rho^{\mathrm{EAM}\uparrow}_{ts}, \rho^{\mathrm{EAM}\downarrow}_{ts}$ are the activation prices of each direction (= DA without activation), also against the dominating direction (since 3 Dec 2026; design_rationale entry 22) |
| $A^{m\uparrow}_{ts}, A^{m\downarrow}_{ts}$ | FCR activation energy per MW committed (MWh/MW) |
| $G_{ts}$, $G^{\mathrm F}_t$ | available PV power and its point forecast (MW) |
| $\overline P$; $\underline E, \overline E$ | battery power limit (10 MW, both ways); energy limits (0–20 MWh) |
| $\eta^{\mathrm{ch}}, \eta^{\mathrm{dis}}$ | efficiencies (0.95) |
| $\overline L^{\mathrm{exp}}, \overline L^{\mathrm{imp}}$ | grid connection limits (20 MW, 10 MW) |
| $E_0 = E_T$ | start and end SoC, 50 % of $\overline E$, hard |
| $F^{m\uparrow}, F^{m\downarrow}$ | FCR power factors: FCR-N 1.34/1.34, FCR-D up 1.0/0.2 |
| $D^{m\uparrow}, D^{m\downarrow}$ | FCR endurance (h): FCR-N 1/1, FCR-D up 1/3 / 0 |
| $\overline X^m$ | volume cap: $\min(\text{prequalified volume}, \overline L^{\mathrm{exp}} + \overline L^{\mathrm{imp}})$ (FCR-N 10, FCR-D up 1, CM 10, EAM 30 MW) |
| $C^{\mathrm{deg}}$ | degradation cost, 4 €/MWh throughput (10 in runs before 3 Dec 2026) |
| $C^{\mathrm{fee}}$ | eSett imbalance fee + volume fee, 1.15 + 0.34 €/MWh |
| $C^{\mathrm{imp}}, C^{\mathrm{exp}}$ | grid energy tariff on import and export (€/MWh; import 2.7 (Elvia energy charge), export 0) |

## Decision variables

| Symbol | Meaning |
|---|---|
| $x^m_{tis}$ | bid volume at price point $i$ (cumulative curve); free in sign for DA, $\ge 0$ otherwise |
| $y^m_{ts}$ | commitment (accepted volume), a linear function of $x$ |
| $p^{\mathrm R}_{ts}, p^{\mathrm{ch}}_{ts}, p^{\mathrm{dis}}_{ts}$ | PV output used, battery charge and discharge (MW) |
| $E_{ts}$ | stored energy at the end of quarter $t$ (MWh) |
| $p^{\mathrm{imp}}_{ts}, p^{\mathrm{exp}}_{ts}$ | grid withdrawal and injection, for the tariff (MW) |
| $z^+_{ts}, z^-_{ts}$ | energy surplus and shortfall (imbalance, MWh) |
| $b^{\mathrm R}_{tn}, b^{\mathrm{ch}}_{tn}, b^{\mathrm{dis}}_{tn}, B_{tn}$ | base schedule of stage-4 node $n$, used by the balanced plan (19) |

All constraints hold for every $s \in \mathcal S$ and $t \in \mathcal T$ unless stated otherwise.

## Objective and profit

$$
\max \; \sum_{s \in \mathcal S} \pi_s Z_s, \qquad Z_s = \sum_{m \in \mathcal M} Z^m_s + Z^{\mathrm{IMB}}_s - Z^{\mathrm A}_s \tag{1}
$$

There is no terminal value, because $E_T$ is fixed (15). In the market payments, $\sigma^{\mathrm{EAM}\downarrow} = -1$ and $\sigma^m = +1$ otherwise. Activated EAM bids are paid the mFRR price, and FCR-N activation energy is settled at the directional mFRR price:

$$
Z^m_s = \sum_{t} \sigma^m \Delta \rho^m_{ts} y^m_{ts}, \quad m \notin \mathcal M^{\mathrm{FCRN}}; \qquad
Z^m_s = \sum_t \bigl(\Delta \rho^m_{ts} + \rho^{\mathrm{EAM}\uparrow}_{ts} A^{m\uparrow}_{ts} - \rho^{\mathrm{EAM}\downarrow}_{ts} A^{m\downarrow}_{ts}\bigr) y^m_{ts}, \quad m \in \mathcal M^{\mathrm{FCRN}} \tag{2}
$$

$$
Z^{\mathrm{IMB}}_s = \sum_t \Bigl(\rho^{\mathrm{IMB}}_{ts}(z^+_{ts} - z^-_{ts}) - C^{\mathrm{fee}}(z^+_{ts} + z^-_{ts})\Bigr), \qquad
Z^{\mathrm A}_s = \sum_t \Delta\Bigl(C^{\mathrm{deg}}(p^{\mathrm{ch}}_{ts} + p^{\mathrm{dis}}_{ts}) + C^{\mathrm{imp}} p^{\mathrm{imp}}_{ts} + C^{\mathrm{exp}} p^{\mathrm{exp}}_{ts}\Bigr) \tag{3}
$$

FCR-D up activation is delivered, but it is not paid.

## Bid curves

The commitment follows from the curve. The weights $W^m_{tis}$ are computed from the scenario price, so they are data, not decisions:

$$
y^m_{ts} = \sum_{i} W^m_{tis} x^m_{tis} \tag{4}
$$

- **Step weights** (capacity markets, EAM↑): $W = 1$ at the highest price point $\le \rho^m_{ts}$.
- **EAM↓:** $W = 1$ at the lowest price point $\ge \rho^m_{ts}$.
- **DA:** tent-shaped interpolation weights between the two neighbouring points (Nord Pool's linear curves).
- In all cases $W = 0$ if no point qualifies.

The curves are monotone (EAM↓ falls with the price), and hourly products bid the same curve in all four quarters of the hour:

$$
x^m_{t,i-1,s} \le x^m_{tis} \;\; (m \ne \mathrm{EAM}\downarrow), \qquad x^{\mathrm{EAM}\downarrow}_{t,i-1,s} \ge x^{\mathrm{EAM}\downarrow}_{tis}, \qquad
x^m_{tis} = x^m_{t'is}, \;\; t, t' \in \mathcal T_h, \; m \in \mathcal M^{\mathrm{FCR}} \cup \{\mathrm{CM}\uparrow, \mathrm{CM}\downarrow\} \tag{5a}
$$

Volumes are limited by prequalification and the grid range, and the DA position by the connection:

$$
0 \le x^m_{tis} \le \overline X^m \;\; (m \ne \mathrm{DA}), \qquad
-\overline L^{\mathrm{imp}} \le x^{\mathrm{DA}}_{tis} \le \overline L^{\mathrm{exp}} \tag{5b}
$$

Price points that no child scenario reaches are not free. Let $\underline\imath$ and $\bar\imath$ be the lowest and highest point reached by some child scenario, $W^m_{tis'} > 0$ for $s' \in \mathcal S_{g(m)}(s)$:

$$
x^m_{tis} = \begin{cases}
x^m_{t,\bar\imath,s}, & i > \bar\imath \quad (\text{expensive side: EAM}\uparrow\text{, DA, FCR, CM}) \\
x^m_{t,\underline\imath,s}, & i < \underline\imath \quad (\text{expensive side: EAM}\downarrow\text{; also DA, FCR, CM}) \\
0, & i < \underline\imath \;\text{(EAM}\uparrow\text{)}, \;\; i > \bar\imath \;\text{(EAM}\downarrow\text{)} \quad (\text{cheap side})
\end{cases} \tag{5c}
$$

- **Expensive side.** Volume at an untested expensive price equals the volume at the nearest tested point, so the curve is flat there.
- **EAM cheap side.** The model offers no activation at prices it never tested, e.g. an up-activation just above DA.
- **Capacity markets (FCR, CM).** Their grids get one extra point at $\underline\rho^{\mathrm{cap}} = 0$ €/MW/h below all scenario prices, and it copies the lowest tested point. Without it, the lowest step is the lowest scenario price. With only two children at stage 1, the real price often falls just below that price, and the whole bid is rejected. In June 2026 this alone cost S about 1 600 €/day.
- **A curve no scenario reaches** is flat at one volume.

Accepted mFRR capacity must be offered as activation energy in every quarter of the hour. The total offered EAM volume is the top of the up curve and the bottom of the down curve:

$$
x^{\mathrm{EAM}\uparrow}_{t,I,s} \ge y^{\mathrm{CM}\uparrow}_{h(t),s}, \qquad x^{\mathrm{EAM}\downarrow}_{t,1,s} \ge y^{\mathrm{CM}\downarrow}_{h(t),s} \tag{6}
$$

## Shared-resource terms

**Activated power.** FCR activation plus activated mFRR energy:

$$
p^{\mathrm{act}}_{ts} = \sum_{m \in \mathcal M^{\mathrm{FCR}}} \frac{A^{m\uparrow}_{ts} - A^{m\downarrow}_{ts}}{\Delta} y^m_{ts} + y^{\mathrm{EAM}\uparrow}_{ts} - y^{\mathrm{EAM}\downarrow}_{ts} \tag{7}
$$

**Reserved power.** The full offered EAM volume is reserved:

$$
p^{\mathrm{res}\uparrow}_{ts} = \sum_{m \in \mathcal M^{\mathrm{FCR}}} F^{m\uparrow} y^m_{ts} + x^{\mathrm{EAM}\uparrow}_{t,I,s}, \qquad
p^{\mathrm{res}\downarrow}_{ts} = \sum_{m \in \mathcal M^{\mathrm{FCR}}} F^{m\downarrow} y^m_{ts} + x^{\mathrm{EAM}\downarrow}_{t,1,s} \tag{8}
$$

**Reserved energy.** FCR endurance, the rest of the hour of accepted mFRR capacity, and the offered EAM volume:

$$
e^{\uparrow}_{ts} = \underbrace{\sum_{m \in \mathcal M^{\mathrm{FCR}}} D^{m\uparrow} y^m_{ts}}_{e^{\mathrm{FCR}\uparrow}_{ts}} + \Delta(Q_t - 1) y^{\mathrm{CM}\uparrow}_{h(t),s} + \Delta x^{\mathrm{EAM}\uparrow}_{t,I,s}, \qquad
e^{\downarrow}_{ts} = \underbrace{\sum_{m \in \mathcal M^{\mathrm{FCR}}} D^{m\downarrow} y^m_{ts}}_{e^{\mathrm{FCR}\downarrow}_{ts}} + \Delta(Q_t - 1) y^{\mathrm{CM}\downarrow}_{h(t),s} + \Delta x^{\mathrm{EAM}\downarrow}_{t,1,s} \tag{9}
$$

## Operation (day $D$, stage 6)

**Energy balance.** Delivery = DA position + activated reserves + imbalance:

$$
\Delta(p^{\mathrm R}_{ts} + p^{\mathrm{dis}}_{ts} - p^{\mathrm{ch}}_{ts}) = \Delta(y^{\mathrm{DA}}_{ts} + p^{\mathrm{act}}_{ts}) + z^+_{ts} - z^-_{ts} \tag{10}
$$

**Battery and grid headroom.** Measured around the reference schedule, i.e. the net discharge without activation:

$$
p^{\mathrm{dis}}_{ts} - p^{\mathrm{ch}}_{ts} - p^{\mathrm{act}}_{ts} + p^{\mathrm{res}\uparrow}_{ts} \le \overline P, \qquad
p^{\mathrm{dis}}_{ts} - p^{\mathrm{ch}}_{ts} - p^{\mathrm{act}}_{ts} - p^{\mathrm{res}\downarrow}_{ts} \ge -\overline P \tag{11}
$$

$$
p^{\mathrm R}_{ts} + p^{\mathrm{dis}}_{ts} - p^{\mathrm{ch}}_{ts} - p^{\mathrm{act}}_{ts} + p^{\mathrm{res}\uparrow}_{ts} \le \overline L^{\mathrm{exp}}, \qquad
p^{\mathrm R}_{ts} + p^{\mathrm{dis}}_{ts} - p^{\mathrm{ch}}_{ts} - p^{\mathrm{act}}_{ts} - p^{\mathrm{res}\downarrow}_{ts} \ge -\overline L^{\mathrm{imp}} \tag{12}
$$

**Energy headroom.** At the start of each quarter for all reservations, and at the end for FCR only:

$$
\eta^{\mathrm{dis}}(E_{t-1,s} - \underline E) \ge e^{\uparrow}_{ts}, \quad \overline E - E_{t-1,s} \ge \eta^{\mathrm{ch}} e^{\downarrow}_{ts}, \quad
\eta^{\mathrm{dis}}(E_{ts} - \underline E) \ge e^{\mathrm{FCR}\uparrow}_{ts}, \quad \overline E - E_{ts} \ge \eta^{\mathrm{ch}} e^{\mathrm{FCR}\downarrow}_{ts} \tag{13}
$$

**Plant and battery power.**

$$
0 \le p^{\mathrm R}_{ts} \le G_{ts}, \qquad 0 \le p^{\mathrm{ch}}_{ts} \le \overline P, \qquad 0 \le p^{\mathrm{dis}}_{ts} \le \overline P \tag{14}
$$

**State of charge.**

$$
E_{ts} = E_{t-1,s} + \Delta\Bigl(\eta^{\mathrm{ch}} p^{\mathrm{ch}}_{ts} - \frac{p^{\mathrm{dis}}_{ts}}{\eta^{\mathrm{dis}}}\Bigr), \qquad \underline E \le E_{ts} \le \overline E, \qquad E_{0s} = E_0, \quad E_{|\mathcal T|,s} = E_T \tag{15}
$$

**Grid connection and tariff variables.**

$$
-\overline L^{\mathrm{imp}} \le p^{\mathrm R}_{ts} + p^{\mathrm{dis}}_{ts} - p^{\mathrm{ch}}_{ts} \le \overline L^{\mathrm{exp}}, \qquad
p^{\mathrm{imp}}_{ts} \ge p^{\mathrm{ch}}_{ts} - p^{\mathrm R}_{ts} - p^{\mathrm{dis}}_{ts}, \quad p^{\mathrm{exp}}_{ts} \ge p^{\mathrm R}_{ts} + p^{\mathrm{dis}}_{ts} - p^{\mathrm{ch}}_{ts}, \quad p^{\mathrm{imp}}_{ts}, p^{\mathrm{exp}}_{ts} \ge 0 \tag{16}
$$

**Balance responsibility.** Imbalance may only come from the PV forecast error, so there is no deliberate imbalance:

$$
0 \le z^+_{ts} \le \Delta(G_{ts} - G^{\mathrm F}_t)^+, \qquad 0 \le z^-_{ts} \le \Delta(G^{\mathrm F}_t - G_{ts})^+ \tag{17}
$$

## Non-anticipativity

Bids are equal in all scenarios that are indistinguishable at their gate. In node form this holds by construction. Operation (stage 6) is per scenario, with perfect foresight over day $D$.

$$
x^m_{tis} = x^m_{tis'}, \qquad s' \in \mathcal S_{g(m)}(s) \tag{18}
$$

## Balanced plan

With perfect foresight in the leaves, the model would sell DA and buy it back through down-activations. To prevent this, the DA position must be deliverable without any reserve activation. For each stage-4 node $n$ (DA price known), there must be a base schedule with the PV point forecast $G^F$ that delivers the node's DA position exactly, within the battery and SoC limits, including $E_T$. This lesson is kept from the archived S + A2 model; it is not in the .tex. It can be switched off for experiments (`planning.balanced_plan: false`); without it, D oversold DA and doubled its undelivered energy on a 10-day sample (design_rationale entry 17). **Since 11 Dec 2026 (group decision, design_rationale entry 43) the thesis applies the plan to EV (D) only:** S and SEQ runs pass `planning.balanced_plan: false` (slugs `*_noplan`), since their trees hold many activation paths. The code default is still `true`.

$$
b^{\mathrm R}_{tn} + b^{\mathrm{dis}}_{tn} - b^{\mathrm{ch}}_{tn} = y^{\mathrm{DA}}_{tn}, \quad
B_{tn} = B_{t-1,n} + \Delta\Bigl(\eta^{\mathrm{ch}} b^{\mathrm{ch}}_{tn} - \frac{b^{\mathrm{dis}}_{tn}}{\eta^{\mathrm{dis}}}\Bigr), \quad
0 \le b^{\mathrm R}_{tn} \le G^{\mathrm F}_t, \;\; 0 \le b^{\mathrm{ch}}_{tn}, b^{\mathrm{dis}}_{tn} \le \overline P, \;\; \underline E \le B_{tn} \le \overline E, \;\; B_{0n} = E_0, \; B_{|\mathcal T|,n} = E_T \tag{19}
$$

## Price grids

- **DA:** node-specific grid from quantiles (including min and max) of the child scenarios' prices $\{\rho^m_{ts'} : s' \in \mathcal S_{g(m)}(s)\}$, with the technical limits −500 and 4 000 €/MWh as end points. `da_grid_points` = 12, plus the two limits.
- **FCR, mFRR CM:** node-specific quantiles (including the minimum) of the child scenarios' prices, `cap_grid_points` = 8, plus the floor point `cap_price_floor` = 0 €/MW/h (5c). Its volume equals the lowest tested step, so a price below every scenario still clears the bid.
- **mFRR EAM:** offsets from the DA price of the node: $\hat\rho^{\mathrm{EAM}\uparrow}_{ti} = \rho^{\mathrm{DA}}_t + R^{\uparrow}_i$ and $\hat\rho^{\mathrm{EAM}\downarrow}_{ti} = \rho^{\mathrm{DA}}_t - R^{\downarrow}_i$. The offsets $R_i > 0$ are the 5–95 % quantiles of positive historical mFRR − DA spreads in the training window, with `eam_grid_points` = 8. The DA price is known at stage 5.

Every grid is built from the scenarios under the node, so it is non-anticipative too. Coinciding points are separated by 0.01 €/MWh.

## Rolling use in the backtest

S is re-solved at each gate $g = 1, \dots, 5$:
1. The tree is rebuilt with the realised prices of stages $< g$ revealed.
2. The curves submitted at earlier gates are fixed. They are cleared against every scenario's price, so their awards are data.
3. Only the root node's curves for the markets closing at $g$ are submitted.

**Deviations (revised 4 Dec 2026, decisions.md R, "Held capacity").** Once bids are fixed, new information can make the hard constraints infeasible: the fixed bids lack relatively complete recourse. The model therefore lets the operator deviate in two ways, in every problem (planning at every gate, gate 1 included, and scoring; `costs.plan_soft: true`): energy beyond the imbalance band (17), and reserve capacity not held, $u$ (table under *Out-of-sample scoring*). Only (17) is relaxed. Every other constraint stays hard; the reserve terms (7)–(9) use the held capacity instead of the committed one. Withholding every reserve leaves the battery idle at $E_0$ and the band slack takes the rest of the balance, so every problem is feasible for any fixed bids. Selling capacity in order to withhold it never pays, since the cash cut removes at least the payment. Every MWh (or MW·h) of expected deviation costs $C^{\mathrm{dev}} = 10\,000$ € (`costs.c_plan_slack`, weights `costs.dev_weight`) on top of its real cash cut (`costs.plan_rule: penalty`, decided 3 Dec 2026, design_rationale entry 23). $C^{\mathrm{dev}}$ is a stated modelling price, above the highest imbalance price in the data (9 098.5 €/MWh); its artificial cost is the component `deviation`, kept out of profit. `plan_rule: lexicographic` (sensitivity) minimises the expected deviation first; it gives unlikely leaves absolute priority and cost S 185 €/day with no reliability gain. $E_T$ (15) stays hard. The expected deviation is reported as `plan_slack`. History: from 3 Dec 2026 slacks on the rows (6), (11)–(13) plus $\varphi$ for FCR, only once a market was fixed; before 3 Dec, $E_T$ had a slack, $\varphi$ existed only in scoring, and each slack cost $C^{\mathrm{plan}}$ per unit.

## Out-of-sample scoring

All submitted curves are fixed and cleared at the realised prices. The day-$D$ LP (stage 6) is then solved once on the realised day, with perfect foresight over the operation. **Revised 2 Dec 2026:** scoring uses the same reservation rules as planning, (8)–(13) with the full offered EAM volume and the CM term in (9). Knowing on the realised day which bids are not activated would otherwise free headroom that a real operator cannot use, since a submitted bid must be deliverable whether or not it is activated (Statnett mFRR terms, art. 62(3)).

Deviations from commitments are non-negative variables, each converted to MWh, the same as in planning (revised 4 Dec 2026, decisions.md R, "Held capacity"):

| Category | Deviation | Variable | MWh per unit | Real cash cut in $Z$ |
|---|---|---|---|---|
| energy | Energy beyond the band (17), either direction | $s^{\pm}_t$ in (10) | 1 | settled at $\rho^{\mathrm{IMB}}_t$ plus $C^{\mathrm{fee}}$ |
| fcr | FCR capacity not held | $u^m_h \le y^m_h$ (MW) | 1 h | payment lost, FCR-N at the dearer of the D-2/D-1 prices of the hour (FCR terms art. 21) |
| cm | mFRR CM-backed capacity not held | $u^{\mathrm{CM}\pm}_t \le y^{\mathrm{CM}\pm}_{h(t)}$ (MW) | $\Delta$ | $2 \times$ the CM price (method art. 44(1)) |
| mfrr | Other offered EAM not held | $u^{\mathrm{EAM}\pm}_t \le x^{\mathrm{EAM}\pm}_{\text{offered}} - y^{\mathrm{CM}\pm}_{h(t)}$ (MW) | $\Delta$ | none |

Only the held capacity enters (7)–(9): $y^m - u^m$ for FCR (also in its activation), $x^{\mathrm{EAM}}_{\text{offered}} - u^{\mathrm{CM}}_t - u^{\mathrm{EAM}}_t$ for the offered EAM volume, and $y^{\mathrm{CM}} - u^{\mathrm{CM}}_t$ in the rest-of-hour term of (9). (6) and (11)–(13) are hard. mFRR activation $y^{\mathrm{EAM}}$ stays in (10): it is the TSO's decision, so an activation the battery does not deliver is energy beyond the band, and counts as capacity not held as well. Fixed bids that do not offer the CM award at all (only possible by hand; the gates enforce (6)) give a constant deviation `cm_*_not_offered` with the same cut.

The objective is $Z - C^{\mathrm{dev}} \Delta^{\mathrm{dev}}$, one solve, the same rule as planning (`costs.score_rule: penalty`, decided 3 Dec 2026, design_rationale entry 23). $\Delta^{\mathrm{dev}}$ is the weighted sum of all deviation variables in MWh (weights `costs.dev_weight`, equal by default). Equal weights although the cash cuts differ (FCR ×1, CM ×2): the cuts are already in $Z$, and the deviation term stands for the same unpriced consequences (exclusion and clawback, FCR art. 22 and mFRR art. 45; the BRP duty, EBGL art. 17) in every category. When $C^{\mathrm{dev}}$ dominates, the weights only decide which deviation is chosen when several cannot all be avoided; a 1/2/25 sensitivity checks the ranking. Reported profit is $Z$ (real cash flows only).

`costs.score_rule: lexicographic` (sensitivity) minimises $\Delta^{\mathrm{dev}}$ first and then maximises $Z$ with $\Delta^{\mathrm{dev}}$ at its minimum (slacks fixed at zero when no slack is needed, else relative tolerance $10^{-6}$); the dual of that bound, `dev_dual`, is the profit one more MWh of deviation would buy. On the full backtest it changes deviation on at most 3 of 243 days (design_rationale entry 23).

$E_T$ (15) and the physical limits are hard. KPIs: `undelivered_mwh` ($\sum_t s^{\pm}_t$), `fcr_shortfall_mwh` (FCR not held), `cm_not_offered_mwh` (CM-backed mFRR not held), `reservation_shortfall_mwh` (other offered EAM not held) and their sum `deviation_mwh`. Simultaneous charging and discharging (LP scoring, no SOS1 since 3 Dec 2026) is recorded as `simultaneous_mwh` and `simultaneous_quarters`.

- **Undelivered share.** `undelivered_mwh` divided by the committed energy $\Delta\sum_t |y^{\mathrm{DA}}_t| + \Delta\sum_t (y^{\mathrm{EAM}\uparrow}_t + y^{\mathrm{EAM}\downarrow}_t) + \sum_{t,m} (A^{m\uparrow}_t + A^{m\downarrow}_t)\, y^m_t$.
- **Perfect foresight.** The realised day as a one-scenario tree with all markets free, solved in planning mode. Planning and scoring now reserve the same headroom, but perfect foresight follows the run's `balanced_plan` setting (in the `_noplan` S runs it has no plan) and shares the imbalance band, so it is still a reference rather than a strict upper bound.

The same scoring is used for S, D and SEQ. Runs before 2 Dec 2026 used the earlier rule: no headroom for unactivated EAM, FCR checked around the actual dispatch, and an extra $1 \times$ FCR price as penalty.

## In-sample evaluation

Next to the out-of-sample score, every run (S, D and SEQ) evaluates its bids in-sample, per gate $g$: the bids of stages $1..g$ are fixed and the stochastic tree S plans on at gate $g$ is solved (same revealed information and seed for every policy; later markets and operation optimised per leaf, planning constraints). Gate 1 (`insample_profit`) is the textbook EEV for D, with RP = S's gate-1 objective; for S it reproduces its own planning value (a check). Gates 2–5 (`insample_profit_gate{g}`) show how the in-sample gap develops as more bids are fixed. Fixing all bids on the gate-1 tree instead was rejected: bids from later gates use prices revealed after gate 1, so the gate-1 leaves contradict them (e.g. CM-backed EAM curves sized to the realised CM award) and even S then shows large deviations. At gate 1 the run also solves the wait-and-see problem on the same tree (every leaf its own node at every stage, no bids fixed): `insample_ws_obj`, so EVPI = WS − RP. On 2026-06-02: WS 15 323 ≥ RP 13 194 ≥ EEV 10 776 €. Comparisons: `studies/main.yaml`. Switch off with `planning.insample_eval: false`.

Each run also stores the perfect-foresight revenue per market (`pf_profit_<market>`, `pf_cost_<cost>`), and the main runs store their submitted bid curves (`bids.parquet`, `storage.bids`).

## Simplifications to remember

- **LP relaxation.** No FCR 0.1 MW minimum bid ($u^m$ dropped), continuous mFRR volumes. Simultaneous charge/discharge is controlled per place by `case.exclusivity` = {leaves, balanced_plan, scoring}, each `none` (LP, the default), `cap` ($p^{\mathrm{ch}} + p^{\mathrm{dis}} \le \overline P$), `sos1` (SOS1 on each $(p^{\mathrm{ch}}_{ts}, p^{\mathrm{dis}}_{ts})$ pair, equivalent to the binary $b^{\mathrm{ch}}$) or `binary`. The same setting for `balanced_plan` applies to $(b^{\mathrm{ch}}_{tn}, b^{\mathrm{dis}}_{tn})$ in (19); the perfect-foresight benchmark uses the `scoring` setting. With the LP, burning energy through the round-trip losses is the cheapest outlet for surplus energy once the band (17) and $E_T$ bind (design_rationale entries 10 and 12). SOS1 in scoring costs nothing; in the full tree the MILP does not close its gap within minutes, so leaves stay LP. A MILP that hits `mip_time_limit` without a solution falls back to its LP relaxation (`Result.relaxed`).
- **Imbalance band.** `costs.imbalance_mode`: `band` (base) tolerates imbalance up to the PV error $G_t - G^F_t$ (17); `none` sets the band to zero, so every deviation from the plan, PV forecast errors included, is a slack at $C^{\mathrm{plan}}$ in planning leaves (at every gate) and is minimised first in scoring; `free` settles any imbalance at the imbalance price + fees only (design_rationale entries 11 and 14).
- **Realised PV $G_t$.** `data.pv_actual` picks the column of `pv.parquet` used as the truth, in scoring and in the past PV errors $G - G^F$ that build the PV scenarios: `actual` (ECMWF short-range proxy, runs before Dec 2026), `actual_station` (default: measured GHI at Oslo-Blindern, gaps up to 3 h interpolated) or `actual_sat`. `data.pv_forecast` picks $G^F$: `forecast_d2_06z` (default since 3 Dec 2026: ECMWF IFS HRES run of D-2 06 UTC, disseminated by 12:12 UTC on D-2, so issued before every gate; same PV model as the station), `forecast_00z` (the D-1 00 UTC run, before the DA gate only) or `forecast` (legacy, partly from runs published after the gate). The proxy understates the forecast error about threefold (design_rationale entry 16).
- **PV scenarios.** Candidate $j$ adds past day $j$'s error $G - G^F$ to day D's $G^F$, clipped to $[0, \bar G]$. `planning.pv_error_map` lays the error onto day D by position between sunrise and sunset (`daylight`, default since 3 Dec 2026) or by local clock quarter (`clock`, zero error where day $j$ was dark), which keeps the spread in spring when the training window has shorter days (5–95 % coverage 76 % → 87 % offline, design_rationale entry 16).
- **Price forecasts and scenarios.** `forecast.method`: `lear` (default since 3 Dec 2026) forecasts every price series at gate 1 with LEAR as in Lago et al. (2021): recalibrated daily, all slots of four lag days + weekday (reserves add the DA forecast as exogenous input), median/MAD + asinh scaling, AIC penalty, average over `forecast.lear_windows` = [56, 84] days. Scenario paths are the point forecast plus one past day's **out-of-sample** errors (Klæboe et al. 2022), kept jointly across series. Departures from Lago et al.: no exogenous load/wind forecasts and no 3–4-year windows. `legacy` (runs before) = reduced LEAR + ridge ARX with in-sample residuals, whose scenarios covered only 81–85 % of outcomes in their 90 % band (design_rationale entry 20). Forecasts are stored in `.cache/forecasts/` and computed once before a run.
- **Day $D$ merged into one perfect-foresight stage.** Operation is an upper bound. EAM curves are fixed at D-1, so the EAM value is a lower bound: a real operator re-bids up to T-45.
- **mFRR energy rule.** (9) reserves only the rest of the hour of accepted capacity, Δ(Q_t − 1). The one-hour delivery rule in the .tex is not modelled yet (open item, decisions.md R.1).
- **IDA1–IDA3 dropped.** The DA position is final except for imbalance.
- **$E_0 = E_T = 50\,\%$, hard.** Days are independent.
- **Grid tariff.** The energy charge is applied to import only (2.7 €/MWh); the export term exists but is 0. Runs before 3 Dec 2026 used 0 for both. The eSett volume fee is charged on imbalance volume.
- **FCR-D up** is only bid in the D-1 auction, with a volume cap. FCR-D down is out of scope.
- **k-medoids** may absorb rare price spikes, so the EAM curves get no incentive for high-priced steps. `tail_share` > 0 keeps the extremes as their own leaves.

## For later

- IDA1/IDA2, if historical prices can be found.
- Imbalance sensitivities:
  - zero expected imbalance per quarter;
  - a chance constraint;
  - free imbalance with a penalty per MWh;
  - a soft 10–90 % SoC band, penalised hard.
- Terminal value instead of a fixed $E_T$:
  - $\lambda E_T$ from the D+1 price forecast;
  - λ from the SoC-balance dual, averaged over past days;
  - λ from the day's peak/off-peak spread × η;

## Simulated-day test (option, 7 Dec 2026)

With `planning.sim_round` $= r \ge 1$ the realised day $D$ is replaced by one candidate path $j$ drawn from $D$'s candidates (the point forecasts of $D$ plus the errors and day-$D$ quantities of past day $j$). Day $j$ is removed from the candidates before the trees, EAM price offsets and EV inputs are built; all gates and the scoring use $j$. Default 0 = normal backtest. Tables: `analysis/simulated_days/report.py`.
