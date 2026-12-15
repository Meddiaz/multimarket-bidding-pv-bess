## Purpose

D is the deterministic benchmark. It solves the same LP as [S](S.md), at the same gates, but on a one-scenario tree: point forecasts for the auction prices, and one representative historical day for day $D$. Its capacity and DA volumes are submitted as price-taking bids, the classic expected-value solution (EEV). The headline result is $\mathrm{VSS} = \text{S} - \text{D}$, scored out of sample with the same scoring as S.

Equation numbers refer to [S.md](S.md). Everything not listed below is identical to S, including the balanced plan (19), the rolling use at each gate and the scoring.

## Scenario: one path

At gate $g$, $|\mathcal S| = 1$ and $\pi_1 = 1$. Non-anticipativity (18) is trivial.

| Data | Value in D |
|---|---|
| $\rho^{\mathrm{FCRN2}}, \rho^{\mathrm{CM}}, \rho^{\mathrm{DA}}, \rho^{\mathrm{FCRN1}}, \rho^{\mathrm{FCRD1}}$ | realised if the market closed before $g$, otherwise the point forecast (LEAR, see S.md) |
| $\rho^{\mathrm{EAM}}, \rho^{\mathrm{IMB}}, A, $ regulation direction | the medoid candidate day $d^\star$, placed on the DA path |
| $G_t$ | $\max(G^{\mathrm F}_t - k\,\sigma^{\mathrm{PV}}_t,\ 0)$ |

The candidate days $d \in \mathcal D$ are the historical days of the training window. Each is described by the same standardised day-$D$ features $\tilde\xi_d$ that the stage-5 clustering of S uses. The medoid is the candidate closest to all others:

$$
d^\star = \arg\min_{d \in \mathcal D} \sum_{d' \in \mathcal D} \bigl\lVert \tilde\xi_d - \tilde\xi_{d'} \bigr\rVert_2 \tag{D1}
$$

Day $D$ is one real day, not the average of the candidates. Averaging would regulate every quarter both up and down at once, and the model would earn both mFRR spreads with zero net energy. This was the root cause of D's large undelivered energy on 3 March 2026; see decisions.md R.1.

The PV margin $k\,\sigma^{\mathrm{PV}}_t$ keeps headroom for forecast errors. $\sigma^{\mathrm{PV}}_t$ is the standard deviation of past PV errors per quarter. The base case uses $k = 0$; tuning $k \in \{0, 0.5, 1, 1.5, 2\}$ on past days only is an open item.

## Submitted bids

The LP still has bid-curve variables, but with one scenario only one point of each curve is tested. D therefore submits its planned commitment $\bar y^m_t = y^m_{t1}$ as a volume that is accepted at any price:

$$
x^m_{ti} = \bar y^m_t \quad \forall i, \qquad \hat\rho^{m}_{ti} \in [\underline\rho^m, \overline\rho^m], \qquad m \in \{\mathrm{FCRN2}, \mathrm{CM}\uparrow, \mathrm{CM}\downarrow, \mathrm{DA}, \mathrm{FCRN1}, \mathrm{FCRD1}\} \tag{D2}
$$

The price range is $[-500, 4\,000]$ €/MWh for DA ($-600$ as floor for delivery from 29 May 2026) and $[0, 10^6]$ €/MW/h for capacity.

The mFRR EAM curves are submitted as planned at gate 5, on the same DA ± offset grid as in S. One scenario tests at most one price per quarter. By (5c) the curve is therefore flat above that point and zero below it (EAM↑; mirrored for EAM↓): D offers activation only at prices at least as good as its medoid day.

## Why it is a fair benchmark

- D uses the same forecasts, gates, constraints and scoring as S. S − D therefore measures the value of modelling uncertainty, not of better data.
- D still re-plans at every gate with the prices revealed so far, as an operator with a deterministic tool would.
- The medoid day keeps realistic regulation patterns (one direction per quarter).
- PV: `planning.d_pv` = `scenario_mean` (default since 3 Dec 2026: mean of S's PV candidates, forecast + past errors, so the same bias correction S sees) or `forecast` (raw point forecast $G^F$, runs before Dec 2026). The band (17) and the balanced plan (19) use $G^F$ in both. With measured (station) PV, `scenario_mean` adds +71 €/day to D and is the fairer EV benchmark (design_rationale entry 16).

## Simulated-day test (option, 7 Dec 2026)

With `planning.sim_round` $= r \ge 1$ the realised day $D$ is replaced by one candidate path $j$ drawn from $D$'s candidates (the point forecasts of $D$ plus the errors and day-$D$ quantities of past day $j$). Day $j$ is removed from the candidates before the trees, EAM price offsets and EV inputs are built; all gates and the scoring use $j$. Default 0 = normal backtest. Tables: `analysis/simulated_days/report.py`.

`planning.d_prices: scenario_mean` makes EV plan on the candidate mean of the auction prices instead of the LEAR point forecast (default `forecast`); the simulated-day test uses it.
