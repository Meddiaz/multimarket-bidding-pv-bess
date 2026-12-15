## Purpose

SEQ is the stochastic sequential (myopic) benchmark. It uses the same scenario tree, gates and scoring as [S](S.md). The difference is that at each gate it optimises only the markets that close then: markets that close later are switched off. Earlier awards are fixed, and day-$D$ operation must stay feasible. $\text{S} - \text{SEQ}$ isolates the value of coordinating the markets. Both models see the same uncertainty, so the difference is not due to stochasticity.

Equation numbers refer to [S.md](S.md). Everything not listed below is identical to S.

## Gate problem

At gate $g$, let $\mathcal M_{<g}$ be the markets closed before $g$ (fixed curves), $\mathcal M_g$ those closing at $g$ (free) and $\mathcal M_{>g}$ those closing after $g$ (off). SEQ solves S's LP (1)–(19) on the gate-$g$ tree with the curves of $\mathcal M_{<g}$ fixed and

$$
x^m_{tis} = 0, \qquad y^m_{ts} = 0, \qquad m \in \mathcal M_{>g} \tag{SEQ1}
$$

The terms of $\mathcal M_{>g}$ thus disappear from the profit (1)–(2) and from the shared-resource terms (7)–(9). Day-$D$ operation, PV sales through the DA position and the imbalance (17) remain in the leaves. Each gate therefore values its own market against the physical asset, but ignores the option value of the markets that follow.

| Gate $g$ | Free markets | Off |
|---|---|---|
| 1 | FCRN2 | CM, DA, FCRN1, FCRD1, EAM |
| 2 | CM↑, CM↓ | DA, FCRN1, FCRD1, EAM |
| 3 | DA | FCRN1, FCRD1, EAM |
| 4 | FCRN1, FCRD1 | EAM |
| 5 | EAM↑, EAM↓ | – |

At gates 1–2, DA is off: the PV is unsold in those solves, and the balanced plan (19) is not imposed (it applies only when DA is free).

**mFRR CM obligation.** While EAM is off (gates 2–4), (SEQ1) would set the offered EAM volume in (6) to zero, so (6), which is hard, would forbid any CM award. A myopic bidder still knows that awarded capacity must be offered as activation energy. SEQ therefore treats the CM award as the offered EAM volume, with no EAM revenue and no activation:

$$
x^{\mathrm{EAM}\uparrow}_{t,I,s} := y^{\mathrm{CM}\uparrow}_{h(t),s}, \qquad x^{\mathrm{EAM}\downarrow}_{t,1,s} := y^{\mathrm{CM}\downarrow}_{h(t),s} \qquad (g \le 4) \tag{SEQ2}
$$

The obligation enters the power and energy headroom (8)–(9), so (6) holds with equality. At gate 5 the EAM curves are free again and (6) applies as in S. Without SEQ2, the first baseline runs (4 Nov 2026) never bid CM.

## Notes

- At gate 5, SEQ solves exactly the same problem as S, because no later markets remain. The differences come from the bids placed at gates 1–4.
- SEQ needs five solves per day, as S and D do (rolling use).
