"""Case configuration: asset, market rules, costs and method settings.

Defaults are the base case of decisions.md (section R). A run overrides them through run.yaml: `asset:`
(mmbid.schemas.Asset) and `params:` with the nested sections below, e.g.
params: {planning: {branching: [2, 2, 4, 2, 5]}, costs: {c_deg: 5}}.
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel

from mmbid.schemas import Asset, RunConfig


class FcrProduct(BaseModel):
    f_up: float  # power reservation per MW committed (F^up)
    f_dn: float
    d_up: float  # h, energy reservation per MW committed (D^up)
    d_dn: float
    paid_activation: bool  # activated energy settled at the mFRR price (FCR-N) or not (FCR-D)


class Market(BaseModel):
    fcr_d2_products: list[str] = ["N"]  # FCR products in the D-2 auction (stage 1)
    fcr_d1_products: list[str] = ["N", "DU"]  # FCR products in the D-1 auction (stage 4)
    fcr: dict[str, FcrProduct] = {
        "N": FcrProduct(f_up=1.34, f_dn=1.34, d_up=1.0, d_dn=1.0, paid_activation=True),
        "DU": FcrProduct(f_up=1.0, f_dn=0.2, d_up=1 / 3, d_dn=0.0, paid_activation=False),
    }
    prequalified_mw: dict[str, float] = {"N": 10.0, "DU": 1.0, "cm_up": 10.0, "cm_dn": 10.0,
                                         "eam_up": 30.0, "eam_dn": 30.0}  # X̄^m; DU capped (≈2 MW market)
    # SDAC harmonised min/max clearing price (ACER Decision 02/2026: reference -500 / +4000). The floor moved to -600
    # for delivery from 29 May 2026 (automatic HMMCP adjustment, NEMO Committee notice of 11 May 2026).
    # da_price_min is the floor before the first change; Case.for_day applies da_price_min_changes.
    da_price_min: float = -500.0
    da_price_min_changes: dict[date, float] = {date(2026, 5, 29): -600.0}  # first delivery day -> new floor
    da_price_max: float = 4000.0
    da_grid_points: int = 12  # interior quantile points; the technical limits are added as end points
    cap_grid_points: int = 8  # FCR and mFRR CM step curves
    cap_price_floor: float | None = 0.0  # extra capacity price point below all scenarios, volume = lowest tested
    # (without it a bid is rejected whenever the price falls just below the lowest scenario price); None = off
    eam_offsets_up: list[float] | None = None  # R_i (EUR/MWh above DA); None = quantiles of past spreads
    eam_offsets_dn: list[float] | None = None  # R_i (EUR/MWh below DA)
    eam_grid_points: int = 8


class Costs(BaseModel):
    # EUR per MWh charged + discharged (throughput). 4 = report section 7.1, derived from NVE Fakta 02/2026 (~70 USD/kWh
    # stationary battery, ~7 500 cycles of the 2 000-12 000 range); sensitivity 2-8. 10 in runs before 3 Dec 2026
    c_deg: float = 4.0
    fee_imb: float = 1.15  # eSett imbalance fee, EUR/MWh imbalance
    fee_vol: float = 0.34  # eSett volume fee, applied to imbalance volume (decisions.md R)
    # grid energy charge on import, EUR/MWh: Elvia tariff 4.0 (high voltage, from 1 Jul 2026) 3 ore/kWh = 30 NOK/MWh at
    # ~11.1 NOK/EUR. Export (feed-in) energy charge not modelled. Both 0 in runs before 3 Dec 2026. The peak (capacity)
    # charge is computed ex post, not here.
    c_tar_imp: float = 2.7
    c_tar_exp: float = 0.0
    # C_dev: EUR per (weighted) MWh of deviation from a commitment in planning (decisions.md R, "Deviation
    # penalties"). A stated modelling price, not claimed exact (design_rationale entry 23)
    c_plan_slack: float = 10_000.0
    # relative weight per deviation category (MWh): energy = imbalance beyond the band, fcr = FCR capacity not held,
    # mfrr = offered EAM (not CM-backed) not held, cm = mFRR CM capacity not held. Equal by default (decisions.md R)
    dev_weight: dict[str, float] = {"energy": 1.0, "fcr": 1.0, "mfrr": 1.0, "cm": 1.0}
    # "band": imbalance only within the PV-error band; beyond it costs c_plan_slack in planning, and scoring first
    # minimises it (lexicographic). "free": any imbalance, settled at the imbalance price + fees only, everywhere.
    # "none": no band; every deviation from the plan (incl. PV forecast errors) is imbalance beyond the band, i.e.
    # c_plan_slack in planning leaves (at every gate) and minimised first in scoring.
    imbalance_mode: Literal["band", "free", "none"] = "band"
    # deviations (band slack, capacity not held) in every problem, also before any market is fixed (default since
    # 4 Dec 2026, decisions.md R "Held capacity"); False = only once some market is fixed (the rule before)
    plan_soft: bool = True
    cm_penalty_factor: float = 2.0  # mFRR CM not offered as EAM: payment cut at factor x CM price (art. 44(1))
    # scoring: FCR shortfall, lost payment + factor x FCR price. 0 since 2 Dec 2026: only the real cost (lost payment)
    # is in the objective; the shortfall is minimised as a deviation first (model.py, scoring step 1)
    fcr_penalty_factor: float = 0.0
    # one rule everywhere (decided 3 Dec 2026, design_rationale entry 23): "penalty" = one solve, each MWh of deviation
    # costs c_plan_slack on top of its real cash flows; the artificial cost is kept out of profit
    # (model.DEV_COMPONENT). "lexicographic" = minimise deviation (MWh; expected in planning) first, then profit
    # (sensitivity; too strict in planning: unlikely leaves get absolute priority)
    score_rule: Literal["lexicographic", "penalty"] = "penalty"
    plan_rule: Literal["lexicographic", "penalty"] = "penalty"

    @property
    def fee_imbalance(self) -> float:
        return self.fee_imb + self.fee_vol


class Planning(BaseModel):
    branching: list[int] = [2, 2, 4, 2, 5]  # children per node after stage 1..5 (FCRN2, CM, DA, FCR D-1, EAM)
    # experiment: from this gate on, the tree is a two-stage fan: every candidate day is its own child of the root (no
    # k-medoids) and has one child per later stage, so later bids foresee the day. None = `branching` at every gate
    fan_from: int | None = None
    # experiment: children of the root at every gate (the closing auction's outcomes); later stages keep `branching`.
    # None = branching[gate - 1]. fan_from overrides it from its gate on
    root_branching: int | None = None
    tail_share: float = 0.0  # tail-preserving reduction: share of extreme candidates kept as own leaves
    # empirical bootstrap expansion (opt-in): a node whose candidate pool is smaller than the number of leaves
    # requested below it is topped up by resampling its own members with replacement, so the tree has exactly
    # prod(branching) leaves. Leaves then repeat/recombine the ~90 historical paths (scenarios.reduce_tree).
    bootstrap_expand: bool = False
    soc0_frac: float = 0.5  # SoC_0 at the start of D (hard)
    socT_frac: float = 0.5  # SoC_T at the end of D (hard; a shortfall shows up as imbalance beyond the band)
    k_sigma: float = 0.0  # deterministic benchmark: PV headroom margin k * sigma_PV
    # deterministic benchmark: auction prices it plans with. "forecast" = LEAR point forecast; "scenario_mean" = mean
    # of the candidate paths (the mean of the simulated-day test's distribution)
    d_prices: Literal["forecast", "scenario_mean"] = "forecast"
    # 0 = the realised day D happens (normal backtest). r >= 1 = simulated-day test, round r: a candidate path drawn
    # from D's candidates happens instead and is removed from what the policies plan on (scenarios.draw_day)
    sim_round: int = 0
    # deterministic benchmark: PV it plans with. "forecast" = raw point forecast G^F; "scenario_mean" = mean of the
    # PV candidates S samples from (forecast + past errors, clipped), i.e. the EV input incl. bias correction.
    # The imbalance band and the balanced plan always use G^F (design_rationale entry 16).
    d_pv: Literal["forecast", "scenario_mean"] = "scenario_mean"  # default since 3 Dec 2026
    # how a past day's PV error path is laid onto day D: "clock" = same local quarter (zero error where the past day
    # was dark); "daylight" = same position between sunrise and sunset (design_rationale entry 16)
    pv_error_map: Literal["clock", "daylight"] = "daylight"  # default since 3 Dec 2026 (runs before: "clock")
    insample_eval: bool = True  # also evaluate the submitted bids on the common gate-1 tree (backtest.insample_day)
    balanced_plan: bool = True  # eq. (19): DA position deliverable without activation (False = experiment)
    # experiment: capacity and DA bids are one volume per period, accepted at any price (what D submits), at every
    # node of the tree; mFRR EAM keeps its curves, as in D. False = price-quantity curves
    volume_bids: bool = False
    # experiment: how the deterministic benchmark bids in the capacity markets and DA. "none" = its planned volume at
    # any price. Else the EV problem is re-solved over price profiles of the closing auction (all else at the point
    # forecast) and each period's (price, volume) pairs give a monotone curve: "levels" = the candidates' quantiles
    # per period (a pure level sweep), "paths" = every candidate price path (backtest.ev_curves)
    ev_curves: Literal["none", "levels", "paths"] = "none"
    seed: int = 0


ExclMode = Literal["none", "cap", "sos1", "binary"]


class Exclusivity(BaseModel):
    """No simultaneous charge and discharge, per place in the model. "none" = LP relaxation; "cap" = p_ch + p_dis
    <= P (time sharing within a quarter, still LP, burning still possible); "sos1" = SOS1 per (p_ch, p_dis) pair;
    "binary" = charge/discharge binary (sos1/binary make the model a MILP). The full planning tree as a MILP takes
    minutes per gate without closing the gap (docs/design_rationale.md, entry 12), so leaves default to the LP."""
    leaves: ExclMode = "none"  # operation in the planning tree (every leaf, every gate)
    balanced_plan: ExclMode = "none"  # base schedule of eq. (19), per stage-4 node
    scoring: ExclMode = "none"  # realised day (one scenario) and the perfect-foresight benchmark


class Window(BaseModel):
    days: int = 90
    data_start: date = date(2025, 10, 1)


class Forecast(BaseModel):
    """Price forecasts at gate 1 (mmbid.forecast). "lear" (default since 3 Dec 2026): LEAR of Lago et al. (2021) for
    every price series, recalibrated daily, average over `lear_windows` calibration windows (days), scenarios from
    its out-of-sample errors. "legacy" (runs before): reduced LEAR for DA + ridge ARX for reserves, in-sample
    residuals. The LEAR models train on price history before window.data_start too (DA hourly before Oct 2025)."""
    method: Literal["lear", "legacy"] = "lear"
    lear_windows: list[int] = [56, 84]


PvActual = Literal["actual", "actual_station", "actual_sat"]
PvForecast = Literal["forecast_00z", "forecast_d2_06z", "forecast"]


class Data(BaseModel):
    """Which realised-PV column of data/market/pv.parquet is 'the truth': scoring and the past PV forecast errors in
    scenario generation both use it (design_rationale entry 16). "actual" = ECMWF short-range proxy (runs before
    Dec 2026); "actual_station" = measured GHI at Oslo-Blindern; "actual_sat" = satellite."""
    pv_actual: PvActual = "actual_station"  # default since 3 Dec 2026 (runs before: "actual")
    # PV point forecast G^F. "forecast_00z" = ECMWF IFS HRES D-1 00 UTC run (issued before the DA gate), same pvlib
    # chain as the station; "forecast_d2_06z" = the D-2 06 UTC run, out by 12:12 UTC D-2, before every gate;
    # "forecast" = legacy Previous Runs value (post-gate runs in daylight, runs before Dec 2026)
    pv_forecast: PvForecast = "forecast_d2_06z"  # default since 3 Dec 2026 (pv00z runs that day: "forecast_00z")


class Case(BaseModel):
    asset: Asset = Asset()
    soc_min_frac: float = 0.0  # E̲ (hard)
    soc_max_frac: float = 1.0  # Ē (hard)
    market: Market = Market()
    costs: Costs = Costs()
    planning: Planning = Planning()
    window: Window = Window()
    forecast: Forecast = Forecast()
    data: Data = Data()
    solver_threads: int = 0
    exclusivity: Exclusivity = Exclusivity()
    mip_gap: float = 1e-4  # relative MIP gap (sos1/binary)
    mip_time_limit: float | None = None  # s per MILP solve; the incumbent is used when it is reached

    @property
    def soc_min(self) -> float:
        return self.soc_min_frac * self.asset.bess_mwh

    @property
    def soc_max(self) -> float:
        return self.soc_max_frac * self.asset.bess_mwh

    @property
    def soc0(self) -> float:
        return self.planning.soc0_frac * self.asset.bess_mwh

    @property
    def socT(self) -> float:
        return self.planning.socT_frac * self.asset.bess_mwh

    def for_day(self, d: date) -> Case:
        """The case as it applies on delivery day d (date-dependent market rules: the DA price floor)."""
        floor = self.market.da_price_min
        for since, value in sorted(self.market.da_price_min_changes.items()):
            if d >= since:
                floor = value
        if floor == self.market.da_price_min:
            return self
        return self.model_copy(update={"market": self.market.model_copy(update={"da_price_min": floor})})

    @classmethod
    def from_run(cls, cfg: RunConfig) -> Case:
        params = {k: v for k, v in cfg.params.items() if k in cls.model_fields and k != "asset"}
        params["window"] = {"days": cfg.backtest.training_window_days, "data_start": cfg.backtest.data_start,
                            **params.get("window", {})}
        return cls(asset=cfg.asset, **params)
