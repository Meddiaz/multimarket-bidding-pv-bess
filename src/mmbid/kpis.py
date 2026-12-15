"""Key performance indicators of a backtest beyond profit: energy flows, battery use, imbalance, reserves,
planning quality and solver effort.

day_kpis() computes the per-day columns from the scored realised day (backtest.score_day writes them to
days.parquet). CATALOGUE says how each indicator is labelled, grouped and aggregated over a run; run_kpis() applies
it (store.write_summary puts the result in summary.yaml as `kpis`). Shares are ratios of sums over the run (e.g.
imbalance quarters / all quarters), never means of daily ratios. Runs from before an indicator existed simply lack it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from mmbid.market import DT

TOL = 1e-3  # MWh per quarter (1 kWh): smaller values count as zero
CAPACITY_MARKETS = ("fcrn2", "fcrn1", "fcrd1", "cm_up", "cm_dn")


@dataclass(frozen=True)
class KPI:
    key: str  # column in days.parquet (total / mean) or name of the ratio
    label: str
    unit: str
    group: str
    agg: Literal["total", "mean", "ratio"] = "total"  # over the run: sum, mean per day, or sum(num) / sum(den)
    num: str | None = None  # ratio: numerator column
    den: str | None = None  # ratio: denominator column
    help: str = ""
    fmt: str = "%.1f"


GROUPS = ("Profit", "Energy", "Battery", "Imbalance and delivery", "Reserves", "Planning quality", "Solver")

CATALOGUE: tuple[KPI, ...] = (
    # profit
    KPI("profit_total", "Profit per day (out-of-sample)", "EUR/day", "Profit", "mean", fmt="%.0f"),
    KPI("profit_total_sum", "Total profit", "EUR", "Profit", "ratio", "profit_total", None, fmt="%.0f",
        help="Sum of daily out-of-sample profit."),
    KPI("pf_share", "Share of perfect foresight", "%", "Profit", "ratio", "profit_total", "perfect_foresight",
        "Realised profit / perfect-foresight profit, ratio of sums.", "%.1f"),
    KPI("insample_share", "In-sample objective / realised profit", "%", "Profit", "ratio", "insample_obj",
        "profit_total", "Gate-1 planning objective / realised profit, ratio of sums. Above 100 % = the plan was "
        "optimistic.", "%.1f"),
    KPI("cost_penalty", "Penalties per day", "EUR/day", "Profit", "mean", fmt="%.0f",
        help="FCR shortfall and mFRR CM not offered (scoring)."),
    # energy
    KPI("pv_available_mwh", "PV available", "MWh", "Energy", help="Realised PV potential (pvlib on weather)."),
    KPI("pv_used_mwh", "PV produced (used)", "MWh", "Energy"),
    KPI("pv_curtailed_mwh", "PV curtailed", "MWh", "Energy"),
    KPI("pv_curtailed_share", "PV curtailment share", "%", "Energy", "ratio", "pv_curtailed_mwh", "pv_available_mwh"),
    KPI("export_mwh", "Energy exported (delivered to grid)", "MWh", "Energy"),
    KPI("import_mwh", "Energy imported (from grid)", "MWh", "Energy"),
    KPI("net_export_mwh", "Net energy exported", "MWh", "Energy"),
    KPI("da_sold_mwh", "Day-ahead sold", "MWh", "Energy"),
    KPI("da_bought_mwh", "Day-ahead bought", "MWh", "Energy"),
    # battery
    KPI("bess_charge_mwh", "Battery charged", "MWh", "Battery"),
    KPI("bess_discharge_mwh", "Battery discharged", "MWh", "Battery"),
    KPI("bess_cycles", "Equivalent full cycles per day", "cycles/day", "Battery", "mean", fmt="%.2f",
        help="(charged + discharged) / (2 × capacity)."),
    KPI("bess_losses_mwh", "Battery losses", "MWh", "Battery", help="Charged − discharged − change in SoC."),
    KPI("soc_min", "Lowest SoC (mean of daily minima)", "MWh", "Battery", "mean"),
    KPI("soc_max", "Highest SoC (mean of daily maxima)", "MWh", "Battery", "mean"),
    KPI("simultaneous_mwh", "Simultaneous charge and discharge", "MWh", "Battery",
        help="min(charge, discharge) summed. Should be 0 with exclusivity.scoring = sos1."),
    KPI("simultaneous_quarters", "Quarters with simultaneous charge and discharge", "quarters", "Battery", fmt="%.0f"),
    # imbalance and delivery
    KPI("imb_quarter_share_r", "Quarter-hours in imbalance", "%", "Imbalance and delivery", "ratio",
        "imb_quarters", "n_quarters", "Share of quarters with any imbalance (> 1 kWh)."),
    KPI("imb_band_share_r", "Quarter-hours in imbalance within the PV band", "%", "Imbalance and delivery", "ratio",
        "imb_band_quarters", "n_quarters"),
    KPI("imb_beyond_share_r", "Quarter-hours with undelivered energy", "%", "Imbalance and delivery", "ratio",
        "imb_beyond_quarters", "n_quarters", "Imbalance beyond the PV-error band."),
    KPI("imb_abs_mwh", "Total imbalance (absolute)", "MWh", "Imbalance and delivery"),
    KPI("imb_long_mwh", "Imbalance long (surplus)", "MWh", "Imbalance and delivery"),
    KPI("imb_short_mwh", "Imbalance short (deficit)", "MWh", "Imbalance and delivery"),
    KPI("imbalance_mwh", "Imbalance within the PV band", "MWh", "Imbalance and delivery"),
    KPI("undelivered_mwh", "Undelivered energy (beyond the band)", "MWh", "Imbalance and delivery"),
    KPI("undelivered_share_r", "Undelivered share of committed energy", "%", "Imbalance and delivery", "ratio",
        "undelivered_mwh", "committed_mwh", fmt="%.2f"),
    KPI("days_undelivered_1mwh", "Days with > 1 MWh undelivered", "days", "Imbalance and delivery", fmt="%.0f"),
    KPI("cost_imbalance", "Imbalance cost per day", "EUR/day", "Imbalance and delivery", "mean", fmt="%.0f",
        help="Imbalance settlement; negative = net income (being on the helpful side of the system)."),
    # reserves
    KPI("cap_fcrn2_mwh", "FCR-N D-2 sold", "MW·h", "Reserves"),
    KPI("cap_fcrn1_mwh", "FCR-N D-1 sold", "MW·h", "Reserves"),
    KPI("cap_fcrd1_mwh", "FCR-D up D-1 sold", "MW·h", "Reserves"),
    KPI("cap_cm_up_mwh", "mFRR CM up sold", "MW·h", "Reserves"),
    KPI("cap_cm_dn_mwh", "mFRR CM down sold", "MW·h", "Reserves"),
    KPI("eam_up_offered_mwh", "mFRR EAM up offered", "MW·h", "Reserves"),
    KPI("eam_dn_offered_mwh", "mFRR EAM down offered", "MW·h", "Reserves"),
    KPI("eam_up_act_mwh", "mFRR up activated", "MWh", "Reserves"),
    KPI("eam_dn_act_mwh", "mFRR down activated", "MWh", "Reserves"),
    KPI("fcr_shortfall_mwh", "FCR capacity not available (shortfall)", "MW·h", "Reserves",
        help="Awarded FCR that could not be held around the actual dispatch."),
    KPI("fcr_shortfall_share_r", "FCR shortfall share of FCR sold", "%", "Reserves", "ratio", "fcr_shortfall_mwh",
        "cap_fcr_mwh"),
    KPI("days_fcr_shortfall", "Days with FCR shortfall", "days", "Reserves", fmt="%.0f"),
    KPI("cm_not_offered_mwh", "mFRR CM capacity not held (or not offered as energy)", "MW·h", "Reserves",
        help="Since 4 Dec 2026: CM-backed mFRR capacity withheld (u_cm x 0.25 h); before: CM not offered as EAM."),
    KPI("reservation_shortfall_mwh", "Other mFRR capacity not held", "MWh", "Reserves",
        help="Since 4 Dec 2026: offered EAM volume beyond the CM award that the realised day did not hold (MW x "
             "0.25 h). Before: power or energy headroom shortfall for the offered mFRR volume and the CM energy "
             "(x 0.25 h; FCR headroom counted here and energy headroom in full every quarter before 3 Dec 2026)."),
    KPI("deviation_mwh", "Deviation from commitments (scoring step 1)", "MWh", "Imbalance and delivery",
        help="Undelivered energy (beyond the PV band) + reserve capacity not held (FCR, mFRR CM, other mFRR), "
             "in MWh or MW·h."),
    # planning quality
    KPI("plan_slack", "Planning slack (expected)", "units", "Planning quality", "mean", fmt="%.2f",
        help="Penalised feasibility slack in the planning models; > 0 means a gate inherited infeasible bids."),
    KPI("days_plan_slack", "Days with planning slack > 1", "days", "Planning quality", fmt="%.0f"),
    KPI("plan_mip_gap_max", "Largest MIP gap in planning", "%", "Planning quality", "mean", fmt="%.3f",
        help="Mean over days of the largest relative gap of the day (MILP settings only)."),
    KPI("plan_relaxed_solves", "Planning MILPs solved as LP (no solution in time)", "solves", "Planning quality",
        fmt="%.0f"),
    # solver
    KPI("solve_time_s", "Solve time per day", "s/day", "Solver", "mean"),
    KPI("wall_time_s", "Wall time per day", "s/day", "Solver", "mean"),
    KPI("n_solves", "Solves per day", "count", "Solver", "mean", fmt="%.0f"),
)
BY_KEY = {k.key: k for k in CATALOGUE}

# per-day columns written by day_kpis (descriptions for the day table)
DAY_COLUMNS = {
    "n_quarters": "count of quarters in the day",
    "imb_quarters": "quarters with any imbalance (> 1 kWh)",
    "imb_band_quarters": "quarters with imbalance within the PV band",
    "imb_beyond_quarters": "quarters with imbalance beyond the PV band (undelivered)",
    "imb_abs_mwh": "MWh, absolute imbalance (within + beyond the band)",
    "imb_long_mwh": "MWh, imbalance long (surplus)", "imb_short_mwh": "MWh, imbalance short (deficit)",
    "pv_available_mwh": "MWh, realised PV potential", "pv_used_mwh": "MWh, PV produced",
    "pv_curtailed_mwh": "MWh, PV curtailed", "export_mwh": "MWh to grid", "import_mwh": "MWh from grid",
    "net_export_mwh": "MWh, export − import", "da_sold_mwh": "MWh, day-ahead sold", "da_bought_mwh": "MWh, bought",
    "bess_charge_mwh": "MWh charged", "bess_discharge_mwh": "MWh discharged",
    "bess_cycles": "equivalent full cycles", "bess_losses_mwh": "MWh battery losses",
    "soc_min": "MWh, lowest SoC", "soc_max": "MWh, highest SoC",
    "cap_fcr_mwh": "MW·h FCR sold (all products)", "fcr_shortfall_mwh": "MW·h FCR not available",
    "cm_not_offered_mwh": "MW·h mFRR CM capacity not held (before 4 Dec 2026: not offered as energy)",
    "eam_up_act_mwh": "MWh mFRR up activated", "eam_dn_act_mwh": "MWh mFRR down activated",
    "eam_up_offered_mwh": "MW·h EAM up offered", "eam_dn_offered_mwh": "MW·h EAM down offered",
} | {f"cap_{m}_mwh": f"MW·h {m} capacity sold" for m in CAPACITY_MARKETS}


def day_kpis(real, res, bess_mwh: float) -> dict[str, float]:
    """Per-day indicators of the scored realised day (real: one-scenario Tree, res: model.Result)."""
    o, y = {k: np.asarray(v[0], float) for k, v in res.ops.items()}, res.y
    hq = np.asarray(real.hq)
    hlen = np.bincount(hq) * DT
    imb, beyond = o["imbalance"], o["imb_beyond_band"]
    band = o["z_plus"] + o["z_minus"]
    pv = np.asarray(real.data["pv"][0], float)
    soc = o["soc"]
    ch, dis = DT * o["p_ch"].sum(), DT * o["p_dis"].sum()
    out = {
        "n_quarters": len(imb), "imb_quarters": int((np.abs(imb) > TOL).sum()),
        "imb_band_quarters": int((band > TOL).sum()), "imb_beyond_quarters": int((np.abs(beyond) > TOL).sum()),
        "imb_abs_mwh": float(np.abs(imb).sum()), "imb_long_mwh": float(np.maximum(imb, 0).sum()),
        "imb_short_mwh": float(np.maximum(-imb, 0).sum()),
        "pv_available_mwh": float(DT * pv.sum()), "pv_used_mwh": float(DT * o["p_R"].sum()),
        "export_mwh": float(DT * o["p_exp"].sum()), "import_mwh": float(DT * o["p_imp"].sum()),
        "bess_charge_mwh": float(ch), "bess_discharge_mwh": float(dis),
        "bess_cycles": float((ch + dis) / (2 * bess_mwh)) if bess_mwh else 0.0,
        "bess_losses_mwh": float(ch - dis - (soc[-1] - soc[0])),
        "soc_min": float(soc.min()), "soc_max": float(soc.max()),
    }
    out["pv_curtailed_mwh"] = out["pv_available_mwh"] - out["pv_used_mwh"]
    out["net_export_mwh"] = out["export_mwh"] - out["import_mwh"]
    if "da" in y:
        da = np.asarray(y["da"][0], float)
        out["da_sold_mwh"] = float(DT * np.maximum(da, 0).sum())
        out["da_bought_mwh"] = float(DT * np.maximum(-da, 0).sum())
    for m in CAPACITY_MARKETS:
        if m in y:
            out[f"cap_{m}_mwh"] = float((np.asarray(y[m][0], float) * hlen).sum())
    out["cap_fcr_mwh"] = sum(out.get(f"cap_{m}_mwh", 0.0) for m in ("fcrn2", "fcrn1", "fcrd1"))
    for m in ("eam_up", "eam_dn"):
        if m in y:
            out[f"{m}_act_mwh"] = float(DT * np.asarray(y[m][0], float).sum())
        if m in res.offered:
            out[f"{m}_offered_mwh"] = float(DT * np.asarray(res.offered[m][0], float).sum())
    out["fcr_shortfall_mwh"] = float(sum(v[0] for k, v in res.slacks.items() if k.startswith("fcr_")))
    out["cm_not_offered_mwh"] = float(DT * sum(v[0] for k, v in res.slacks.items() if k.startswith("cm_")))
    sl = res.slacks
    dv = getattr(res, "deviation", {}) or {}
    if dv:  # since 3 Dec 2026: deviation in MWh per slack from the model (energy headroom x 0.25 h)
        # held-capacity structure (4 Dec 2026): mfrr_* = offered EAM not held; before: power_* and energy_* slacks
        out["reservation_shortfall_mwh"] = float(sum(v[0] for k, v in dv.items()
                                                     if k.startswith(("mfrr_", "power_", "energy_"))))
    else:  # earlier runs: energy headroom counted in full every quarter
        out["reservation_shortfall_mwh"] = float(DT * sum(sl[k][0] for k in ("power_up", "power_dn") if k in sl)
                                                 + sum(sl[k][0] for k in ("energy_up", "energy_dn") if k in sl))
    out["deviation_mwh"] = float(sum(sl[k][0] for k in ("band_up", "band_dn") if k in sl)
                                 + out["reservation_shortfall_mwh"] + out["fcr_shortfall_mwh"]
                                 + out["cm_not_offered_mwh"])
    return out


def run_kpis(days: pd.DataFrame) -> dict[str, float]:
    """Aggregate days.parquet into the catalogue's indicators (missing columns are skipped)."""
    d = days[days["profit_total"].notna()] if "profit_total" in days else days
    d = d.copy()
    if "undelivered_mwh" in d:
        d["days_undelivered_1mwh"] = (d["undelivered_mwh"] > 1).astype(int)
    if "fcr_shortfall_mwh" in d:
        d["days_fcr_shortfall"] = (d["fcr_shortfall_mwh"] > TOL).astype(int)
    if "plan_slack" in d:
        d["days_plan_slack"] = (d["plan_slack"] > 1).astype(int)
    out: dict[str, float] = {"n_days": float(len(d))}
    for k in CATALOGUE:
        if k.agg == "ratio":
            if k.num not in d or (k.den is not None and k.den not in d):
                continue
            num = d[k.num].sum()
            if k.den is None:
                out[k.key] = float(num)
                continue
            den = d[k.den].sum()
            out[k.key] = float(num / den * (100 if k.unit == "%" else 1)) if den else float("nan")
        elif k.key in d:
            v = d[k.key].astype(float)
            out[k.key] = float(v.mean() if k.agg == "mean" else v.sum())
            if k.unit == "%" and k.agg == "mean":
                out[k.key] *= 100
    return out


def table(kpis: dict[str, float], groups=GROUPS) -> pd.DataFrame:
    """Long table (group, indicator, value, unit, help) of the indicators present in `kpis`."""
    rows = [{"group": k.group, "indicator": k.label, "value": kpis[k.key], "unit": k.unit, "help": k.help,
             "key": k.key} for k in CATALOGUE if k.key in kpis and k.group in groups]
    return pd.DataFrame(rows)


# ---- key settings of a run (compact view of RunConfig.setup) ---------------------------------------------------
def key_settings(setup: dict | None, params: dict | None = None) -> dict[str, str]:
    """The settings that distinguish our runs, as label -> text (from run.yaml's resolved `setup`)."""
    if not setup:
        return {}
    g = lambda *ks, default=None: _get(setup, ks, default)  # noqa: E731
    ex = g("battery", "exclusivity") or {}
    out = {
        "Policy": f"{g('policy', 'id')}",
        "Scenario tree": f"branching {g('scenarios', 'branching')}, nominal leaves {g('scenarios', 'nominal_leaves')}",
        "Charge/discharge exclusivity": ", ".join(f"{k} {v}" for k, v in ex.items()) if ex else "LP everywhere",
        "Imbalance": f"{g('imbalance', 'mode', default='band')} "
                     f"(planning slack {g('penalties', 'c_plan_slack')} €/MWh)",
        "SoC start / end": f"{g('battery', 'soc0_frac')} / {g('battery', 'socT_frac')} (fixed)",
        "Battery": f"{g('battery', 'mw')} MW / {g('battery', 'mwh')} MWh, η {g('battery', 'eta_charge')}",
        "Degradation": f"{g('costs', 'c_deg')} €/MWh",
        "Training window": f"{g('forecasting', 'training_window_days')} days from {g('forecasting', 'data_start')}",
        "D: PV margin k·σ": str(g("deterministic", "k_sigma", default="–")),
        "Solver": f"{g('solver', 'name')}, threads {g('solver', 'threads')}",
    }
    case = setup.get("case", {})
    if case.get("mip_time_limit"):
        out["MIP limit / gap"] = f"{case['mip_time_limit']} s / {case.get('mip_gap')}"
    if params and params.get("workers"):
        out["Workers"] = str(params["workers"])
    return out


def _get(d: dict, keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d
