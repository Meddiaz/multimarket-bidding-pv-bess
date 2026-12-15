"""Candidate figures and tables for chapter 7 (Computational Study).

Reads the cs_base runs (S, D = EV in the report, SEQ) and the sensitivity runs; writes PDF (for the report) and
PNG (for the gallery) to analysis/cs_figures/out/. Run: uv run --no-sync python analysis/cs_figures/make_figures.py
"""
from __future__ import annotations

import glob
import os
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mmbid.metrics import paired, paired_stats

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
TZ = "Europe/Oslo"

# NTNU graphic profile (i.ntnu.no "Farger i grafisk profil"); fixed colour per policy and market, never per rank.
# Checked with the dataviz validator: policies pass CVD; PF is a neutral reference and always dashed.
COL = {"PF": "#8c8c8c", "EV": "#ef8114", "SEQ": "#3cbfbe", "S": "#00509e"}
MKT_COL = {"FCR-N D-2": "#00509e", "FCR-N D-1": "#6096d0", "FCR-D up": "#482776", "mFRR up capacity": "#3cbfbe",
           "mFRR down capacity": "#7c8934", "DA": "#ef8114", "mFRR up energy": "#b01b81", "mFRR down energy": "#c871ac",
           "FCR activation": "#90552a", "Imbalance cost": "#555555", "Other costs": "#aaaaaa"}
PV_FILL, PV_LINE = "#f7d019", "#8d7835"  # NTNU yellow and its dark tint (the light one is too faint as a line)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "font.family": "serif", "mathtext.fontset": "cm", "savefig.bbox": "tight", "lines.linewidth": 1.4})
W = 6.3  # text width (in) of the report


# EV-only balanced plan (group decision 11 Dec 2026): S and SEQ come from the *_noplan reruns, EV keeps its runs.
# NOPLAN=0 reproduces the earlier all-policies-planned results.
NOPLAN = os.environ.get("NOPLAN", "1") == "1"


def noplan(tag: str, pol: str) -> str:
    if not NOPLAN or pol not in ("S", "SEQ") or tag.startswith("timing_"):
        return tag
    return tag.replace("_step", "_noplan_step") if "_step" in tag else tag + "_noplan"


def run(tag: str, pol: str) -> str:
    tag = noplan(tag, pol)
    hits = sorted(glob.glob(f"runs/*_{pol}_{tag}"))
    assert hits, f"no run {pol}_{tag}"
    return hits[-1]


def days(tag: str, pol: str) -> pd.DataFrame:
    d = pd.read_parquet(run(tag, pol) + "/days.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


def traj(tag: str, pol: str) -> pd.DataFrame:
    t = pd.read_parquet(run(tag, pol) + "/trajectories.parquet")
    t = t.pivot_table(index="ts", columns="variable", values="value", observed=True)
    t.index = t.index.tz_convert(TZ)
    return t


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)
    print("wrote", name)


BASE = {"EV": days("cs_base", "D"), "SEQ": days("cs_base", "SEQ"), "S": days("cs_base", "S")}
# simulated-day test (analysis/simulated_days): five rounds, averaged per date; EV plans on candidate-mean prices
SIM = {k: pd.concat([days(f"simtest_r{r}_step1", p) for r in range(1, 6)]).groupby("date", as_index=False)
       .mean(numeric_only=True) for k, p in (("EV", "D"), ("SEQ", "SEQ"), ("S", "S"))}
PF = BASE["S"][["date", "perfect_foresight"]].rename(columns={"perfect_foresight": "profit_total"})
MONTHS = BASE["S"].date.dt.to_period("M").unique()


def ci(diff: pd.Series) -> tuple[float, float]:
    s = paired_stats(diff)
    return s["mean"], s["mean"] - s["ci_low"]


# ------------------------------------------------------------------------------------------------- case / data
def fig_inputs_monthly():
    """Monthly overview of the inputs: DA price level and intraday spread, PV energy and error, reserve prices."""
    from mmbid.market import MarketData
    md = MarketData("NO1")
    lo, hi = pd.Timestamp("2026-01-01", tz=TZ), pd.Timestamp("2026-09-30", tz=TZ)
    da = md.da.tz_convert(TZ)[lo:hi]
    day = da.groupby(da.index.date)
    dd = pd.DataFrame({"mean": day.mean(), "max": day.max(), "min": day.min()})
    dd.index = pd.to_datetime(dd.index)
    pv = (md.pv.tz_convert(TZ)[lo:hi] * 20 * 0.25)
    pvf = (md.pv_fc.tz_convert(TZ)[lo:hi] * 20 * 0.25)
    pvd = pd.DataFrame({"real": pv.groupby(pv.index.date).sum(), "fc": pvf.groupby(pvf.index.date).sum(),
                        "abs": (pv - pvf).abs().groupby(pv.index.date).sum(),
                        "bias": (pv - pvf).groupby(pv.index.date).sum()})
    pvd.index = pd.to_datetime(pvd.index)
    fcr = md.fcr.copy()
    fcr.index = fcr.index.tz_convert(TZ)
    cm = md.cm.copy()
    cm.index = cm.index.tz_convert(TZ)
    res = pd.DataFrame({"FCR-N D-2": fcr[("N", 1)], "FCR-N D-1": fcr[("N", 2)], "FCR-D up": fcr[("DU", 2)],
                        "mFRR up capacity": cm["up"], "mFRR down capacity": cm["down"]})[lo:hi]
    m = lambda s: s.groupby(s.index.to_period("M")).mean()  # noqa: E731
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.3))
    x = np.arange(len(MONTHS))
    lab = [p.strftime("%b") for p in MONTHS]
    ax[0].fill_between(x, m(dd["min"]), m(dd["max"]), color=MKT_COL["DA"], alpha=0.25, lw=0,
                       label="Daily min to max")
    ax[0].plot(x, m(dd["mean"]), "o-", c="#191919", ms=3, label="Daily mean")
    ax[0].set(title="DA price (EUR/MWh)")
    ax[1].bar(x, m(pvd["real"]), color=PV_FILL, width=0.6, label="Realised")
    ax[1].plot(x, m(pvd["abs"]), "o-", c="#191919", ms=3, label="Mean absolute error")
    ax[1].plot(x, m(pvd["bias"]), "s--", c=PV_LINE, ms=3, label="Mean error (realised − forecast)")
    ax[1].axhline(0, c="#191919", lw=0.6)
    ax[1].set(title="PV energy (MWh/day)")
    for c in res:
        ax[2].plot(x, m(res[c]), "o-", ms=3, c=MKT_COL[c], label=c)
    ax[2].set(title="Reserve price (EUR/MW/h)")
    for a in ax:
        a.set_xticks(x, [m[0] for m in lab])
        a.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1 if a is not ax[2] else 2)
        a.title.set_fontsize(8.5)
    fig.tight_layout()
    save(fig, "f02_inputs_monthly")
    return md


def fig_profiles(md):
    """Average daily shape: DA price and PV by hour, winter vs summer months."""
    lo, hi = pd.Timestamp("2026-01-01", tz=TZ), pd.Timestamp("2026-09-30", tz=TZ)
    da = md.da.tz_convert(TZ)[lo:hi]
    pv = md.pv.tz_convert(TZ)[lo:hi] * 20
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.2), sharex=True)
    seasons = (((1, 2, 3), "Jan–Mar", "-", "#00509e"), ((4, 5, 6), "Apr–Jun", "--", "#7c8934"),
               ((7, 8, 9), "Jul–Sep", ":", "#ef8114"))  # NTNU blue, green, orange; line style as second cue
    for months, name, ls, col in seasons:
        for a, s in ((ax[0], da), (ax[1], pv)):
            s = s[s.index.month.isin(months)]
            p = s.groupby(s.index.hour + s.index.minute / 60).mean()
            a.plot(p.index, p.values, ls, c=col, label=name)
    ax[0].set(title="DA price (EUR/MWh)", xlabel="Hour of day")
    ax[1].set(title="PV output, 20 MW plant (MW)", xlabel="Hour of day")
    ax[1].legend(loc="upper right")
    for a in ax:
        a.set_xticks(range(0, 25, 6))
    fig.tight_layout()
    save(fig, "f03_daily_profiles")


# ------------------------------------------------------------------------------------------------- technical
def fig_solve_time():
    # timing batch: 28 days, one node, 12 workers, 1 thread each
    runs = {"EV": days("timing_base", "D"), "SEQ": days("timing_base", "SEQ"),
            "S, 21 leaves": days("timing_tree32", "S"), "S, 53 leaves (base)": days("timing_base", "S"),
            "S, 1000 leaves": days("timing_tree1000bs", "S")}
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.2))
    data = [r.solve_time_s for r in runs.values()]
    b = ax.boxplot(data, vert=False, widths=0.5, showfliers=True, patch_artist=True,
                   flierprops={"markersize": 2, "markeredgecolor": "#8c8c8c"}, medianprops={"color": "#191919"})
    cols = [COL["EV"], COL["SEQ"], COL["S"], COL["S"], COL["S"]]
    for p, c in zip(b["boxes"], cols, strict=True):
        p.set(facecolor=c, alpha=0.35, edgecolor=c)
    ax.set_yticks(range(1, len(runs) + 1), runs.keys())
    ax.set_xscale("log")
    ax.set_xlabel("Planning solve time per day, five gates (s, log scale)")
    for i, d in enumerate(data, 1):
        ax.text(d.max() * 1.15, i, f"median {d.median():.1f} s", va="center", fontsize=7)
    ax.set_xlim(0.08, 800)
    save(fig, "f04_solve_time")


def fig_tree_stability():
    """In-sample estimate grows with the tree; out-of-sample profit does not."""
    variants = [("21 leaves", "cs_tree32"), ("53 leaves, seed 0 (base)", "cs_base"), ("53 leaves, seed 1", "cs_seed1"),
                ("53 leaves, seed 2", "cs_seed2")]
    ev = BASE["EV"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
    for i, (lab, tag) in enumerate(variants):
        s = days(tag, "S")
        for a, col, mk in ((ax[0], "profit_total", "o"), (ax[0], "insample_profit", "s")):
            v = s[col]
            a.errorbar(v.mean(), i, xerr=1.96 * v.std() / np.sqrt(len(v)), fmt=mk, ms=4, capsize=2,
                       c=COL["S"] if col == "profit_total" else "#8c8c8c",
                       label=("Out-of-sample" if col == "profit_total" else "In-sample") if i == 0 else None)
        m, h = ci(paired(s, ev)["diff"])
        ax[1].errorbar(m, i, xerr=h, fmt="o", ms=4, capsize=2, c=COL["S"])
    ax[0].set_yticks(range(len(variants)), [v[0] for v in variants])
    ax[0].invert_yaxis()
    ax[0].set(xlabel="Expected profit of S (EUR/day)")
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax[1].axvline(0, c="#191919", lw=0.8)
    ax[1].set(xlabel="Out-of-sample VSS (EUR/day)")
    fig.tight_layout()
    save(fig, "f05_tree_stability")


def _tree(d: date, gate: int = 1):
    from mmbid.backtest import Case
    from mmbid.scenarios import ScenarioBuilder, revealed_from_day
    from mmbid.store import load_run
    from mmbid.market import MarketData
    cfg = load_run(Path(run("cs_base", "S")).name)
    case = Case.from_run(cfg).for_day(d)
    md = MarketData(case.asset.area, case.data.pv_actual, case.data.pv_forecast)
    sb = ScenarioBuilder(md, case, n_jobs=1)
    prep = sb.prepare(d)
    day = md.day(d)
    tree = sb.tree(prep, gate, revealed_from_day(day, gate - 1, case.market))
    return tree, prep, day


def fig_forecast_day(d: date):
    """Gate-1 (D-2) scenario tree for one day: DA price and PV leaves, point forecast, realised."""
    tree, prep, day = _tree(d)
    t = pd.date_range(pd.Timestamp(d, tz=TZ), periods=tree.n_q, freq="15min")
    h = t.hour + t.minute / 60
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.4), sharex=True)
    for key, a, real, point in (("da", ax[0], day.da, prep["point"]["da"][0] if prep["point"]["da"].ndim > 1
                                 else prep["point"]["da"]), ("pv", ax[1], day.pv * 20, tree.pv_fc)):
        leaves = tree.data[key]
        w = tree.prob / tree.prob.max()
        for s in range(tree.n):
            a.plot(h, leaves[s], c=COL["S"], lw=0.6, alpha=0.15 + 0.5 * w[s])
        a.plot([], [], c=COL["S"], lw=0.8, alpha=0.5, label=f"Scenarios ({tree.n} leaves)")
        a.plot(h, point, c="#555555", lw=1.4, ls="--", label="Point forecast")
        a.plot(h, real, c="#191919", lw=1.6, label="Realised")
    ax[0].set(title="DA price (EUR/MWh)", xlabel="Hour of day")
    ax[1].set(title="Available PV (MW)", xlabel="Hour of day")
    ax[0].legend(fontsize=7)
    for a in ax:
        a.set_xticks(range(0, 25, 6))
    fig.tight_layout()
    save(fig, "f06_forecast_day")


def fig_lear_accuracy():
    """LEAR point forecast error vs naive benchmarks, per series, over the backtest days."""
    from mmbid.forecast import LearForecaster
    from mmbid.market import MarketData
    md = MarketData("NO1")
    lf = LearForecaster(md)
    test = [d.date() for d in BASE["S"].date]
    series = {"DA": "da", "FCR-N D-2": ("fcr", "N", 1), "FCR-N D-1": ("fcr", "N", 2),
              "FCR-D up D-1": ("fcr", "DU", 2), "mFRR up capacity": ("cm", "up"), "mFRR down capacity": ("cm", "down")}
    rows = []
    for name, key in series.items():
        try:
            P = lf.matrix(key)
        except Exception as e:  # key layout differs: report and skip
            print("skip", name, e)
            continue
        lag = lf.lag(key)
        for d in test:
            i = lf.idx[d]
            real = P[i]
            fc = lf._load(key, d)
            if fc is None:
                continue
            from datetime import timedelta
            from mmbid.forecast import train_days
            if key != "da":  # score the forecast the model uses: clamped to [0, max of training days] (series_forecast)
                R = P[[lf.idx[j] for j in train_days(d, 90, date(2025, 10, 1), lag)]]
                fc = np.clip(fc, max(R.min(), 0.0), R.max())
            n1 = P[lf.idx[d - timedelta(days=lag)]]  # last known day
            n7 = P[lf.idx[d - timedelta(days=7)]]
            rows.append({"series": name, "date": d, "LEAR": np.nanmean(np.abs(real - fc)),
                         f"Naive (last known day)": np.nanmean(np.abs(real - n1)),
                         "Naive (same weekday)": np.nanmean(np.abs(real - n7))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "t_lear_accuracy_daily.csv", index=False)
    agg = df.groupby("series", sort=False)[["LEAR", "Naive (last known day)", "Naive (same weekday)"]].mean()
    print(agg.round(2))
    rel = agg.div(agg["Naive (last known day)"], axis=0)
    fig, ax = plt.subplots(figsize=(W * 0.75, 2.4))
    x = np.arange(len(rel))
    for j, (c, colr) in enumerate(zip(rel.columns, [COL["S"], "#8c8c8c", "#cfcfcf"], strict=True)):
        ax.bar(x + (j - 1) * 0.26, rel[c], 0.24, color=colr, label=c)
    for i, v in enumerate(agg["LEAR"]):
        ax.text(i - 0.26, rel["LEAR"].iloc[i] + 0.03, f"{v:.1f}", ha="center", fontsize=6.5)
    ax.axhline(1, c="#191919", lw=0.8)
    ax.set_xticks(x, rel.index, rotation=20)
    ax.set_ylabel("MAE relative to naive (last known day)")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "f07_lear_accuracy")
    agg.round(2).to_latex(OUT / "t_lear_accuracy.tex")


# ------------------------------------------------------------------------------------------------- economic
def _tex(t: pd.DataFrame, name: str, fmt: str = "%.0f") -> None:
    t.to_csv(OUT / f"{name}.csv")
    t.to_latex(OUT / f"{name}.tex", float_format=fmt, na_rep="--")
    print(name)
    print(t.round(1).to_string())


def table_insample():
    """T1a, in-sample (gate-1 tree, objective incl. the planning deviation cost): RP, EEV, WS, VSS, EVPI."""
    s, e = BASE["S"], BASE["EV"]
    obj = {"RP (S)": s.insample_obj.mean(), "EEV (EV on the tree)": e.insample_eval_obj.mean(),
           "WS (wait-and-see)": s.insample_ws_obj.mean()}
    prof = {"RP (S)": s.insample_profit.mean(), "EEV (EV on the tree)": e.insample_profit.mean(),
            "WS (wait-and-see)": s.insample_ws_profit.mean()}
    t = pd.DataFrame({"Objective (EUR/day)": obj, "of which profit (EUR/day)": prof})
    t.loc["VSS = RP − EEV"] = t.loc["RP (S)"] - t.loc["EEV (EV on the tree)"]
    t.loc["EVPI = WS − RP"] = t.loc["WS (wait-and-see)"] - t.loc["RP (S)"]
    _tex(t, "t1a_insample")


def table_outofsample():
    """T1b, out-of-sample realised profit (no deviation cost: scoring is lexicographic, profit is cash)."""
    p = paired(BASE["S"], BASE["EV"])
    st = paired_stats(p["diff"])
    t = pd.DataFrame({"Mean profit (EUR/day)": {"PF (hindsight)": PF.profit_total.mean(),
                                                "EV": BASE["EV"].profit_total.mean(),
                                                "S": BASE["S"].profit_total.mean()}})
    t.loc["Out-of-sample VSS = S − EV"] = st["mean"]
    t["95 % CI"] = ""
    t.loc["Out-of-sample VSS = S − EV", "95 % CI"] = f"[{st['ci_low']:,.0f}, {st['ci_high']:,.0f}]"
    t.loc["Out-of-sample VSS = S − EV", "Days S better"] = f"{st['share_won']:.0%}"
    _tex(t, "t1b_outofsample")


def table_operation():
    """T1c, operational measures, S vs EV (realised days)."""
    m = {"Undelivered energy (MWh/day)": "undelivered_mwh", "Absolute imbalance (MWh/day)": "imb_abs_mwh",
         "Battery cycles (per day)": "bess_cycles", "PV curtailed (MWh/day)": "pv_curtailed_mwh",
         "Simultaneous ch./dis. (MWh/day)": "simultaneous_mwh"}
    t = pd.DataFrame({p: {k: BASE[p][c].mean() for k, c in m.items()} for p in ("EV", "S")})
    _tex(t, "t1c_operation", "%.2f")


def table_coordination():
    """S vs SEQ: totals and the three components that carry the difference (from the S − SEQ breakdown)."""
    b = pd.read_csv(OUT / "t_f18_coordination_breakdown.csv", index_col=0)
    t = pd.DataFrame({"Mean profit (EUR/day)": {"SEQ": BASE["SEQ"].profit_total.mean(),
                                                "S": BASE["S"].profit_total.mean()}})
    for k in ("FCR-N D-2", "DA", "FCR-N D-1", "mFRR down capacity"):
        t.loc[f"S − SEQ: {k}"] = b.loc[k, "mean"]
    t.loc["S − SEQ: total"] = b.iloc[-1]["mean"]
    t["SEQ FCR-N D-2 volume (MW)"] = np.nan
    t.loc["SEQ", "SEQ FCR-N D-2 volume (MW)"] = BASE["SEQ"].avg_fcrn2_mw.mean()
    t.loc["S", "SEQ FCR-N D-2 volume (MW)"] = BASE["S"].avg_fcrn2_mw.mean()
    t = t.rename(columns={"SEQ FCR-N D-2 volume (MW)": "Mean FCR-N D-2 award (MW)"})
    _tex(t, "t_coordination")


def table_solve_time():
    """Planning time per day from the timing batch (one idle node, 12 workers, 1 thread each, 28 days)."""
    runs = {"EV": days("timing_base", "D"), "SEQ": days("timing_base", "SEQ"),
            "S, 21 leaves": days("timing_tree32", "S"), "S, 53 leaves (base)": days("timing_base", "S"),
            "S, 1000 leaves": days("timing_tree1000bs", "S")}
    t = pd.DataFrame({"Median (s/day)": {k: r.solve_time_s.median() for k, r in runs.items()},
                      "Max (s/day)": {k: r.solve_time_s.max() for k, r in runs.items()}})
    _tex(t, "t_solve_time", "%.1f")


def fig_vss_waterfall():
    """From EV's mean realised profit to S's, one step per profit component (paired means, costs signed)."""
    b = pd.read_csv(OUT / "t_f10_vss_breakdown.csv", index_col=0)
    tot = b.iloc[-1]
    comp = b.iloc[:-1]["mean"]
    big = comp[comp.abs() >= 40].sort_values(ascending=False)
    steps = list(big.items()) + ([("Other components", comp.drop(big.index).sum())] if len(big) < len(comp) else [])
    ev = BASE["EV"].profit_total.mean()
    fig, ax = plt.subplots(figsize=(W, 3.0))
    x = 0
    ax.bar(x, ev, 0.6, color=COL["EV"])
    ax.text(x, ev + 60, f"{ev:,.0f}", ha="center", fontsize=7)
    level, top = ev, ev
    for k, v in steps:
        x += 1
        ax.bar(x, v, 0.6, bottom=level, color=MKT_COL.get(k, "#8c8c8c") if v > 0 else "white",
               edgecolor=MKT_COL.get(k, "#8c8c8c"), hatch=None if v > 0 else "////", lw=1)
        ax.plot([x - 1.3, x + 0.3], [level, level], c="#8c8c8c", lw=0.5)
        ax.text(x, max(level, level + v) + 60, f"{v:+,.0f}", ha="center", fontsize=7)
        level += v
        top = max(top, level)
    x += 1
    ax.bar(x, level, 0.6, color=COL["S"])
    ax.text(x, level + 60, f"{level:,.0f}", ha="center", fontsize=7)
    names = ["EV profit"] + [k for k, _ in steps] + ["S profit"]
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=7.5)
    lo = min(ev, level) - 1.6 * max(abs(v) for _, v in steps)
    ax.set_ylim(lo, top + 0.5 * max(abs(v) for _, v in steps))
    ax.set_ylabel("Mean realised profit (EUR/day)")
    save(fig, "f10_vss_waterfall")


def fig_vss_by_pv_forecast():
    """VSS on simulated and realised days by quartile of the day's forecast PV energy (known when bidding; the same
    forecast on both, since a simulated day is the point forecast plus a past error)."""
    t = traj("cs_base", "S")
    fc = t.pv_forecast.groupby(t.index.date).sum() * 0.25
    s, e = BASE["S"].set_index("date"), BASE["EV"].set_index("date")
    ss, se = SIM["S"].set_index("date"), SIM["EV"].set_index("date")
    df = pd.DataFrame({"real": s.profit_total - e.profit_total, "sim": ss.profit_total - se.profit_total}).dropna()
    df["fc"] = [fc.get(d.date(), np.nan) for d in df.index]
    df["q"] = pd.qcut(df.fc, 4, labels=False)
    rows = []
    for i in range(4):
        g = df[df.q == i]
        rows.append({"q": i, "fc_lo": g.fc.min(), "fc_hi": g.fc.max(), "sim": ci(g["sim"]), "real": ci(g["real"])})
    pd.DataFrame([{"quartile": r["q"] + 1, "pv_fc_lo": r["fc_lo"], "pv_fc_hi": r["fc_hi"], "simulated": r["sim"][0],
                   "simulated_ci": r["sim"][1], "realised": r["real"][0], "realised_ci": r["real"][1]}
                  for r in rows]).to_csv(OUT / "t_vss_by_pv_forecast.csv", index=False)
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.4))
    x = np.arange(4)
    for j, (k, lab, c) in enumerate((("sim", "Simulated days", "#8c8c8c"), ("real", "Realised days", COL["S"]))):
        ax.bar(x + (j - 0.5) * 0.38, [r[k][0] for r in rows], 0.36, yerr=[r[k][1] for r in rows], color=c, label=lab,
               error_kw={"lw": 0.8, "capsize": 2, "ecolor": "#555555"})
    ax.set_xticks(x, [f"{r['fc_lo']:.0f}–{r['fc_hi']:.0f}" for r in rows])
    ax.set_xlabel("Forecast PV energy of the day (MWh), quartiles")
    ax.set_ylabel("VSS (EUR/day)")
    ax.axhline(0, c="#191919", lw=0.8)
    ax.legend(fontsize=7)
    save(fig, "f19_vss_by_pv_forecast")
    print(pd.read_csv(OUT / "t_vss_by_pv_forecast.csv").round(0).to_string())


def fig_cumulative():
    fig, ax = plt.subplots(figsize=(W, 2.3))
    for b in ("EV", "SEQ"):
        p = paired(BASE["S"], BASE[b]).sort_values("date")
        ax.plot(p.date, p["diff"].cumsum() / 1000, c=COL[b], label=f"S − {b}")
    p = paired(PF, BASE["S"]).sort_values("date")
    ax.plot(p.date, p["diff"].cumsum() / 1000, c=COL["PF"], ls="--", label="PF − S (hindsight gap)")
    ax.axhline(0, c="#191919", lw=0.8)
    ax.set_ylabel("Cumulative difference (kEUR)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend()
    save(fig, "f08_cumulative_difference")


def fig_monthly_vss():
    """VSS by month on realised and simulated days."""
    fig, ax = plt.subplots(figsize=(W, 2.3))
    x = np.arange(len(MONTHS))
    out = {}
    for j, (lab, res, c) in enumerate((("Simulated days", SIM, "#8c8c8c"), ("Realised days", BASE, COL["S"]))):
        p = paired(res["S"], res["EV"])
        g = p.groupby(p.date.dt.to_period("M"))["diff"]
        m, h = g.mean(), 1.96 * g.std() / np.sqrt(g.count())
        out[lab] = m
        ax.bar(x + (j - 0.5) * 0.38, m, 0.36, yerr=h, color=c, label=lab, capsize=2, error_kw={"lw": 0.8})
    ax.axhline(0, c="#191919", lw=0.8)
    ax.set_xticks(x, [f"{p:%b}\n(n={n})" for p, n in zip(MONTHS, BASE["S"].groupby(BASE["S"].date.dt.to_period("M")).size(), strict=True)])
    ax.set_ylabel("VSS (EUR/day)")
    ax.legend(fontsize=7)
    save(fig, "f09_monthly_difference")
    print(pd.DataFrame(out).round(0).to_string())


COMPONENTS = {"DA": ["profit_da"], "FCR-N D-2": ["profit_fcrn2"], "FCR-N D-1": ["profit_fcrn1"],
              "FCR-D up": ["profit_fcrd1"], "mFRR up capacity": ["profit_cm_up"], "mFRR down capacity": ["profit_cm_dn"],
              "mFRR up energy": ["profit_eam_up"], "mFRR down energy": ["profit_eam_dn"],
              "FCR activation": ["profit_fcr_activation"], "Imbalance cost": ["-cost_imbalance"],
              "Non-delivery cuts": ["-cost_penalty"], "Degradation": ["-cost_degradation"],
              "Fees and grid tariff": ["-cost_fees", "-cost_grid_tariff"]}


def fig_breakdown(b: str, name: str):
    """Paired daily difference S − b by profit component (costs enter with a minus sign), mean with 95 % CI."""
    s, o = BASE["S"].set_index("date"), BASE[b].set_index("date")
    o = o.loc[s.index.intersection(o.index)]
    s = s.loc[o.index]
    rows = {}
    for k, cols in COMPONENTS.items():
        d = sum((-1 if c[0] == "-" else 1) * (s[c.lstrip("-")] - o[c.lstrip("-")]) for c in cols)
        rows[k] = ci(d)
    rows = dict(sorted(rows.items(), key=lambda kv: kv[1][0]))
    rows[f"Total, S − {b}"] = ci(s.profit_total - o.profit_total)
    pd.DataFrame(rows, index=["mean", "ci95"]).T.to_csv(OUT / f"t_{name}.csv")
    fig, ax = plt.subplots(figsize=(W * 0.75, 3.0))
    y = np.arange(len(rows))
    m = np.array([v[0] for v in rows.values()])
    h = np.array([v[1] for v in rows.values()])
    cols = [MKT_COL.get(k, "#8c8c8c") for k in rows]
    cols[-1] = "#191919"
    ax.barh(y, m, xerr=h, color=cols, height=0.6, error_kw={"lw": 0.8, "capsize": 2, "ecolor": "#555555"})
    lim = max(abs(m - h).max(), abs(m + h).max()) * 1.3
    for i, (v, e) in enumerate(zip(m, h, strict=True)):
        ax.text(v + (1 if v >= 0 else -1) * (e + 0.02 * lim), i, f"{v:+,.0f}", va="center", fontsize=7,
                ha="left" if v >= 0 else "right")
    ax.set_yticks(y, list(rows))
    ax.axvline(0, c="#191919", lw=0.8)
    ax.axhline(len(rows) - 1.5, c="#8c8c8c", lw=0.6, ls=":")
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"S − {b} per day, mean with 95 % CI (EUR/day)")
    save(fig, name)


def table_robustness():
    """S − EV under the variants that test a choice the VSS could depend on."""
    variants = [("Base case", "cs_base"), (r"$C^{\mathrm{dev}} = 300$", "cs_cdev300"),
                (r"$C^{\mathrm{dev}} = 1\,000$", "cs_cdev1000"), (r"Lexicographic ($C^{\mathrm{dev}} \to \infty$)", "cs_lex"),
                (r"$C^{\mathrm{deg}} = 2$", "cs_deg2"), (r"$C^{\mathrm{deg}} = 8$", "cs_deg8")]
    rows = []
    for lab, tag in variants:
        p = paired(days(tag, "S"), days(tag, "D"))
        mm, h = ci(p["diff"])
        rows.append({"Variant": lab, "S − EV (EUR/day)": f"{mm:+,.0f}", "95 % CI": f"[{mm - h:,.0f}, {mm + h:,.0f}]",
                     "Days won": f"{(p['diff'] > 0).mean():.0%}", "Days": len(p)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "t_robustness.csv", index=False)
    t.to_latex(OUT / "t_robustness.tex", index=False, escape=False)
    print(t.to_string(index=False))


def fig_cdev():
    variants = [("300", "cs_cdev300"), ("1 000", "cs_cdev1000"), ("10 000 (base)", "cs_base"), ("Lexicographic (∞)", "cs_lex")]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    x = np.arange(len(variants))
    ms, hs = zip(*(ci(paired(days(tag, "S"), days(tag, "D"))["diff"]) for _, tag in variants), strict=True)
    ax[0].errorbar(x, ms, yerr=hs, fmt="o-", ms=4, capsize=2, c=COL["S"], label="S − EV")
    for p, code in (("EV", "D"), ("S", "S")):
        ax[1].plot(x, [days(tag, code).undelivered_mwh.mean() for _, tag in variants], "o-", ms=4, c=COL[p], label=p)
    for a in ax:
        a.set_xticks(x, [v[0] for v in variants], rotation=15)
        a.set_xlabel(r"Deviation penalty $C^{\mathrm{dev}}$ (EUR/MWh)")
        a.legend(fontsize=7)
    ax[0].axhline(0, c="#191919", lw=0.8)
    ax[0].set_ylabel("Out-of-sample difference (EUR/day)")
    ax[1].set_ylabel("Undelivered energy (MWh/day)")
    fig.tight_layout()
    save(fig, "f11_cdev_sensitivity")


def pick_day() -> date:
    """Representative day: S − EV closest to its median over days where neither policy operates simultaneously."""
    p = paired(BASE["S"], BASE["EV"])
    sim = BASE["S"].set_index("date").simultaneous_mwh + BASE["EV"].set_index("date").simultaneous_mwh
    p = p[p.date.map(sim) < 0.1]
    med = paired(BASE["S"], BASE["EV"])["diff"].median()
    d = p.iloc[(p["diff"] - med).abs().argsort().iloc[0]]
    print(f"representative day {d.date:%Y-%m-%d}: S-EV {d['diff']:.0f} (median all days {med:.0f}), {len(p)} clean days")
    return d.date.date()


E_MWH, ETA = 20.0, 0.922  # cs_base asset (run.yaml)
RES = {"FCR-N D-2": "fcrn2", "FCR-N D-1": "fcrn1", "FCR-D up": "fcrd1", "mFRR up capacity": "cm_up", "mFRR down capacity": "cm_dn"}


def soc_band(t: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """SoC limits at the start of each quarter implied by the held reserves (eq:ex-energy-start, model.py):
    FCR-N 1 h each way, FCR-D up 1/3 h, mFRR the offered EAM volume for this quarter plus the CM award for the
    rest of the hour. Ignores capacity not held (u), so it is the band of the full award."""
    q_left = 4 - t.index.minute // 15
    e_up = t.fcrn2 + t.fcrn1 + t.fcrd1 / 3 + 0.25 * t.eam_up_offer + 0.25 * (q_left - 1) * t.cm_up
    e_dn = t.fcrn2 + t.fcrn1 + 0.25 * t.eam_dn_offer + 0.25 * (q_left - 1) * t.cm_dn
    return e_up / ETA, E_MWH - ETA * e_dn


def _day_column(ax, t: pd.DataFrame, legend: bool):
    """Rows: accepted bid volumes + DA position, SoC with the reserve band, PV and imbalance."""
    h = t.index.hour + t.index.minute / 60
    a = ax[0]
    a.stackplot(h, *[t[c] for c in RES.values()], colors=[MKT_COL[k] for k in RES], labels=RES.keys(), step="post",
                alpha=0.85)
    a.step(h, t.da, where="post", c=MKT_COL["DA"], lw=1.4, label="DA position (+ sell)")
    lo, hi = soc_band(t)
    a = ax[1]
    a.fill_between(h, 0, lo, step="post", color="#8c8c8c", alpha=0.25, lw=0, label="Not allowed (reserves)")
    a.fill_between(h, hi, E_MWH, step="post", color="#8c8c8c", alpha=0.25, lw=0)
    a.plot(h, t.soc, c="#191919", label="SoC")
    a.set_ylim(0, E_MWH)
    a = ax[2]
    a.plot(h, t.pv_forecast, c="#191919", ls="--", lw=1, label="PV forecast")
    a.fill_between(h, t.pv_avail, color=PV_FILL, alpha=0.7, lw=0, label="PV realised")
    a.step(h, t.imbalance / 0.25, where="post", c=MKT_COL["mFRR up energy"], lw=0.9, label="Imbalance (MW)")
    for a in ax:
        a.set_xticks(range(0, 25, 6))
    if legend:
        for a in ax:
            a.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1))


def fig_day(d: date, ts: dict):
    """Representative day, EV vs S (VSS section). Prices are shared, so one top panel spans both columns."""
    lo = pd.Timestamp(d, tz=TZ)
    sl = {p: t[lo:lo + pd.Timedelta(hours=23, minutes=45)] for p, t in ts.items()}
    s = sl["S"]
    h = s.index.hour + s.index.minute / 60
    fig, ax = plt.subplots(4, 2, figsize=(W, 6.6), sharex=True, sharey="row",
                           gridspec_kw={"height_ratios": [1, 1.4, 1, 1]})
    gs = ax[0, 0].get_gridspec()
    ax[0, 0].remove()
    ax[0, 1].remove()
    top = fig.add_subplot(gs[0, :])
    top.step(h, s.price_da, where="post", c="#191919", label="DA")
    top.step(h, s.price_imb, where="post", c=MKT_COL["mFRR up energy"], lw=0.9, label="Imbalance")
    top.set_ylabel("Price\n(EUR/MWh)")
    top.set_xticks(range(0, 25, 6))
    top.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    for j, p in enumerate(("EV", "S")):
        ax[1, j].set_title(f"{p}: profit {BASE[p].set_index('date').profit_total[pd.Timestamp(d)]:,.0f} EUR",
                           fontsize=9)
        _day_column(ax[1:, j], sl[p], legend=j == 1)
        ax[3, j].set_xlabel("Hour of day")
    ax[1, 0].set_ylabel("Awarded\nvolume (MW)")
    ax[2, 0].set_ylabel("State of\ncharge (MWh)")
    ax[3, 0].set_ylabel("PV, imbalance\n(MW)")
    fig.tight_layout()
    save(fig, "f12_representative_day")


SEASON_DAYS = [date(2026, 1, 15), date(2026, 4, 15), date(2026, 7, 15), date(2026, 9, 15)]


def fig_seasonal_days(ts: dict):
    """S alone on the 15th of four months: how the operation changes with the season (first results section)."""
    fig, ax = plt.subplots(4, 4, figsize=(W, 6.4), sharex=True, sharey="row",
                           gridspec_kw={"height_ratios": [1, 1.3, 1, 1]})
    for j, d in enumerate(SEASON_DAYS):
        lo = pd.Timestamp(d, tz=TZ)
        t = ts["S"][lo:lo + pd.Timedelta(hours=23, minutes=45)]
        h = t.index.hour + t.index.minute / 60
        ax[0, j].step(h, t.price_da, where="post", c="#191919", label="DA price")
        ax[0, j].step(h, t.price_imb, where="post", c=MKT_COL["mFRR up energy"], lw=0.8, label="Imbalance price")
        ax[0, j].set_title(f"{d:%d %b}: {BASE['S'].set_index('date').profit_total[pd.Timestamp(d)]:,.0f} EUR",
                           fontsize=8.5)
        _day_column(ax[1:, j], t, legend=False)
        ax[3, j].set_xlabel("Hour")
    for r, lab in enumerate(["Price\n(EUR/MWh)", "Awarded\nvolume (MW)", "State of\ncharge (MWh)",
                             "PV, imbalance\n(MW)"]):
        ax[r, 0].set_ylabel(lab, fontsize=8)
    hs, ls = [], []
    for r in range(4):
        h_, l_ = ax[r, 0].get_legend_handles_labels()
        hs += h_
        ls += l_
    fig.legend(hs, ls, fontsize=6.5, ncol=4, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "f20_seasonal_days")


PERIODS = {1: "Jan–Mar", 2: "Apr–Jun", 3: "Jul–Sep"}


def table_accounting():
    """Mean realised daily profit of S by revenue and cost, per three-month period and in total."""
    s = BASE["S"]
    rows = {"DA": ["profit_da"], "FCR-N D-2": ["profit_fcrn2"], "FCR-N D-1": ["profit_fcrn1"],
            "FCR-D up": ["profit_fcrd1"], "FCR activation": ["profit_fcr_activation"],
            "mFRR capacity": ["profit_cm_up", "profit_cm_dn"], "mFRR up energy": ["profit_eam_up"],
            "mFRR down energy": ["profit_eam_dn"], "Imbalance": ["-cost_imbalance"],
            "Degradation": ["-cost_degradation"],
            "Fees, grid tariff, non-delivery": ["-cost_fees", "-cost_grid_tariff", "-cost_penalty"]}
    df = pd.DataFrame({k: sum((-1 if c[0] == "-" else 1) * s[c.lstrip("-")] for c in cols) for k, cols in rows.items()})
    assert np.allclose(df.sum(axis=1), s.profit_total, atol=0.01)
    df["Profit"] = s.profit_total
    t = df.groupby(s.date.dt.quarter).mean().rename(index=PERIODS).T
    t["All"] = df.mean()
    t.round(0).to_csv(OUT / "t_accounting.csv")
    print(t.round(0).to_string())


def period_days(ts: pd.DataFrame) -> list[date]:
    """One day per period: forecast PV energy closest to the median of the period."""
    e = ts.pv_forecast.groupby(ts.index.date).sum()
    q = pd.to_datetime(e.index).quarter
    return [(e[q == k] - e[q == k].median()).abs().idxmin() for k in PERIODS]


def fig_da_imbalance(ts: pd.DataFrame, ds: list[date]):
    """S on one day per period: DA position vs PV forecast and scenarios (DA gate), PV error and imbalance."""
    fig, ax = plt.subplots(2, 3, figsize=(W, 3.3), sharex=True, sharey="row")
    for j, d in enumerate(ds):
        t = ts.loc[str(d)]
        h = t.index.hour + t.index.minute / 60
        pv = _tree(d, 3)[0].data["pv"]
        a = ax[0, j]
        a.fill_between(h, pv.min(0), pv.max(0), color=PV_FILL, alpha=0.4, lw=0, label="PV scenarios, min to max")
        a.plot(h, t.pv_forecast, c="#191919", ls="--", lw=1, label="PV forecast")
        a.plot(h, t.pv_avail, c=PV_LINE, lw=1, label="PV realised")
        a.step(h, t.da, where="post", c=MKT_COL["DA"], label="DA position (+ sell)")
        a.set_title(f"{d.day} {d:%B}", fontsize=9)
        a = ax[1, j]
        a.fill_between(h, t.pv_avail - t.pv_forecast, step="post", color="#8c8c8c", alpha=0.4, lw=0,
                       label="PV forecast error")
        a.step(h, t.imbalance / 0.25, where="post", c=MKT_COL["mFRR up energy"], lw=1, label="Imbalance")
        a.step(h, -t.eam_dn, where="post", c=MKT_COL["mFRR down capacity"], lw=1, label="mFRR down activation")
        a.set(xlabel="Hour of day", xticks=range(0, 25, 6))
    ax[0, 0].set_ylabel("DA and PV (MW)")
    ax[1, 0].set_ylabel("Error, imbalance,\nactivation (MW)")
    hs, ls = (sum(x, []) for x in zip(*(ax[r, 0].get_legend_handles_labels() for r in (0, 1)), strict=True))
    fig.legend(hs, ls, fontsize=7, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, "f21_da_imbalance")


def fig_soc_reserves(ts: pd.DataFrame, ds: list[date]):
    """S on the same days: SoC and the storage each held reserve takes (per-market split of soc_band)."""
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.3), sharey=True)
    for a, d in zip(ax, ds, strict=True):
        t = ts.loc[str(d)]
        h = np.r_[t.index.hour + t.index.minute / 60, 24]
        rest = 0.25 * (3 - t.index.minute // 15)
        up = {"FCR-N D-2": t.fcrn2, "FCR-N D-1": t.fcrn1, "FCR-D up": t.fcrd1 / 3,
              "mFRR up capacity": 0.25 * t.eam_up_offer + rest * t.cm_up}
        dn = {"FCR-N D-2": t.fcrn2, "FCR-N D-1": t.fcrn1, "mFRR down capacity": 0.25 * t.eam_dn_offer + rest * t.cm_dn}
        lo, hi = np.zeros(len(t)), np.full(len(t), E_MWH)
        area = dict(step="post", alpha=0.75, lw=0)
        for k, v in up.items():
            new = lo + v.to_numpy() / ETA
            a.fill_between(h, np.r_[lo, lo[-1]], np.r_[new, new[-1]], color=MKT_COL[k], label=k.replace(" capacity", ""), **area)
            lo = new
        for k, v in dn.items():
            new = hi - v.to_numpy() * ETA
            a.fill_between(h, np.r_[new, new[-1]], np.r_[hi, hi[-1]], color=MKT_COL[k],
                           label="mFRR down" if k.startswith("mFRR") else None, **area)
            hi = new
        b_lo, b_hi = soc_band(t)
        assert np.allclose(lo, b_lo) and np.allclose(hi, b_hi)
        a.plot(h, np.r_[E_MWH / 2, t.soc], c="#191919", label="SoC")  # stored SoC is end of quarter
        a.set_title(f"{d.day} {d:%B}", fontsize=9)
        a.set(xlabel="Hour of day", xticks=range(0, 25, 6), ylim=(0, E_MWH))
    ax[0].set_ylabel("State of charge (MWh)")
    hs, ls = ax[0].get_legend_handles_labels()
    fig.legend(hs, ls, fontsize=7, ncol=6, loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "f22_soc_reserves")


def fig_soc_15th(ts: dict):
    """SoC of S on the 15th of each month on one axis, month as a light-to-dark ramp (ordinal, not identity)."""
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.3))
    cmap = plt.get_cmap("Blues")
    for i, m in enumerate(MONTHS):
        lo = pd.Timestamp(date(m.year, m.month, 15), tz=TZ)
        t = ts["S"][lo:lo + pd.Timedelta(hours=23, minutes=45)]
        ax.plot(t.index.hour + t.index.minute / 60, t.soc, c=cmap(0.3 + 0.7 * i / (len(MONTHS) - 1)), lw=1.1,
                label=f"15 {m:%b}")
    ax.set(xlabel="Hour of day", ylabel="SoC of S (MWh)", ylim=(0, E_MWH), xticks=range(0, 25, 6))
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "f13_soc_15th_each_month")


def fig_allocation(ts: dict):
    """Average accepted volume by hour of day and month group for S: where the battery's capacity goes."""
    t = ts["S"]
    cols = {"FCR-N D-2": "fcrn2", "FCR-N D-1": "fcrn1", "FCR-D up": "fcrd1", "mFRR up capacity": "cm_up",
            "mFRR down capacity": "cm_dn"}
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.3), sharey=True)
    for a, (months, name) in zip(axs, (((1, 2, 3), "Jan–Mar"), ((4, 5, 6), "Apr–Jun"), ((7, 8, 9), "Jul–Sep")),
                                 strict=True):
        x = t[t.index.month.isin(months)]
        g = x.groupby(x.index.hour)
        a.stackplot(range(24), *[g[c].mean() for c in cols.values()], colors=[MKT_COL[k] for k in cols],
                    labels=cols.keys(), alpha=0.85)
        a.plot(range(24), g["da"].mean(), c=MKT_COL["DA"], lw=1.4, label="DA position (+ sell)")
        a.set(title=name, xlabel="Hour of day", xticks=range(0, 24, 6))
    axs[0].set_ylabel("Mean awarded volume of S (MW)")
    axs[-1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    save(fig, "f14_allocation_by_hour")


def fig_simultaneous(ts: dict):
    """How much simultaneous charging/discharging, in which policy, and what it looks like on one day."""
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1, 1.3]})
    for p in ("EV", "S"):
        v = np.sort(BASE[p].simultaneous_mwh.to_numpy())
        ax[0].plot(v, 1 - np.arange(len(v)) / len(v), c=COL[p], drawstyle="steps-post",
                   label=f"{p}: {np.mean(v > 0.1):.0%} of days, mean {v.mean():.1f} MWh/day")
    ax[0].set_xscale("symlog", linthresh=1)
    ax[0].set(xlabel="Charged and discharged in the same\nquarter-hour (MWh/day)", ylabel="Share of days ≥ x")
    ax[0].legend(fontsize=6.5, loc="upper right")
    s = BASE["S"].set_index("date").simultaneous_mwh
    d = s.idxmax()
    t = ts["S"][pd.Timestamp(d.date(), tz=TZ):pd.Timestamp(d.date(), tz=TZ) + pd.Timedelta(hours=23, minutes=45)]
    h = t.index.hour + t.index.minute / 60
    ax[1].fill_between(h, t.p_ch, step="post", color="#555555", alpha=0.7, label="Charge")
    ax[1].fill_between(h, -t.p_dis, step="post", color="#aaaaaa", alpha=0.7, label="Discharge")
    ax[1].set(title=f"S on {d:%d %b} (largest day, {s.max():.0f} MWh)", xlabel="Hour of day", ylabel="MW",
              xticks=range(0, 25, 6))
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "f15_simultaneous")


def fig_offers(d: date):
    """Bid curve vs accepted volume: S submits price-dependent curves, EV price-taking volumes (bids.py)."""
    from mmbid.bids import Bid
    from mmbid.market import MarketData
    day = MarketData().day(d)
    # (market, period, title, realised price, unit); periods are local hours (quarters for DA) of day D
    panels = [("fcrn2", 12, "FCR-N D-2, 12–13", day.fcr[("N", 1)], "EUR/MW/h"),
              ("fcrn1", 11, "FCR-N D-1, 11–12", day.fcr[("N", 2)], "EUR/MW/h"),
              ("da", 36, "Day-ahead, 09:00–09:15", day.da, "EUR/MWh")]
    bids = {p: (lambda b: b[b.date.astype(str) == str(d)])(pd.read_parquet(f"{run('cs_base', code)}/bids.parquet"))
            for p, code in (("EV", "D"), ("S", "S"))}
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.9))
    for a, (m, t, title, price, unit) in zip(axs, panels, strict=True):
        pr = price[t]
        c = bids["S"][(bids["S"].market == m) & (bids["S"].period == t)].sort_values("point")
        x, v = c.price.to_numpy(), c.volume.to_numpy()
        lo, hi = (-20, 120) if m == "da" else (0, max(x.max(), pr) * 1.25)
        xs = np.r_[np.clip(x, lo, hi), hi]
        if m == "da":  # Nord Pool interpolates between points
            a.plot(xs, np.r_[v, v[-1]], c=COL["S"], lw=1.6, label="S bid curve")
        else:  # accepted = volume at the highest price point <= clearing price
            a.step(xs, np.r_[v, v[-1]], where="post", c=COL["S"], lw=1.6, label="S bid curve")
        e = bids["EV"][(bids["EV"].market == m) & (bids["EV"].period == t)].volume.iloc[0]
        a.axhline(e, c=COL["EV"], lw=1.4, label="EV price-taking bid")
        a.axvline(pr, c="#191919", ls="--", lw=0.9, label="Realised price")
        acc = float(Bid(m, x[None], v[None]).clear(np.array([pr]))[0])
        a.plot([pr, pr], [acc, e], "o", ms=5, mfc="white", mec="#191919", zorder=5, label="Awarded volume")
        lab = (("S", acc), ("EV", e)) if acc <= e else (("EV", e), ("S", acc))
        for (who, y), va in zip(lab, ("top", "bottom"), strict=True):  # lower label below, upper above
            a.annotate(f"{who} {y:.1f}", (pr, y), xytext=(4, -3 if va == "top" else 3), textcoords="offset points",
                       fontsize=7, va=va)
        a.set(title=title, xlim=(lo, hi), xlabel=f"Price ({unit})")
        a.set_ylim(0, max(v.max(), e) * 1.15)
    axs[0].set_ylabel("Volume (MW)")
    h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, fontsize=7, ncol=4, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "f17_bids_vs_accepted")


if __name__ == "__main__":
    md = fig_inputs_monthly()
    fig_profiles(md)
    fig_solve_time()  # appendix candidate; the chapter uses t_solve_time
    table_solve_time()
    fig_tree_stability()
    table_insample()
    table_outofsample()
    table_operation()
    fig_cumulative()  # appendix candidate
    fig_monthly_vss()
    fig_breakdown("EV", "f10_vss_breakdown")  # appendix candidate; writes the CSV the waterfall reads
    fig_vss_waterfall()
    fig_breakdown("SEQ", "f18_coordination_breakdown")  # appendix candidate
    table_coordination()
    fig_vss_by_pv_forecast()
    table_robustness()  # appendix
    fig_cdev()
    ts = {"EV": traj("cs_base", "D"), "S": traj("cs_base", "S")}
    d = pick_day()
    fig_day(d, ts)
    fig_seasonal_days(ts)
    table_accounting()
    ds = period_days(ts["S"])
    fig_da_imbalance(ts["S"], ds)
    fig_soc_reserves(ts["S"], ds)
    fig_soc_15th(ts)
    fig_allocation(ts)
    fig_simultaneous(ts)
    fig_lear_accuracy()
    # the tree and bid-curve figures illustrate one fixed day; their panels (hours, markets) were chosen for it
    fig_forecast_day(date(2026, 7, 4))
    fig_offers(date(2026, 7, 4))
