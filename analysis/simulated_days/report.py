"""Tables of the simulated-day test: main table, paired differences, effect of imperfect scenarios, split by market
and expected against achieved. Reads the runs tagged simtest (batch 2026-12-07_simdays.sh) and writes CSVs to
analysis/simulated_days/results/. Run from the repo root: uv run python analysis/simulated_days/report.py 1 1 2 3 4 5
(arguments: step, then rounds)"""
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from mmbid.metrics import paired_stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent / "results"
NAMES = {"D": "EV", "S": "S", "SEQ": "SEQ"}
MARKETS = {"FCR-N D-2": ["profit_fcrn2"], "mFRR capacity": ["profit_cm_up", "profit_cm_dn"],
           "day-ahead": ["profit_da"], "FCR-N D-1": ["profit_fcrn1"], "FCR-D up": ["profit_fcrd1"],
           "FCR-N activation": ["profit_fcr_activation"], "mFRR energy": ["profit_eam_up", "profit_eam_dn"],
           "imbalance + fees": ["cost_imbalance", "cost_fees"], "degradation": ["cost_degradation"],
           "tariff": ["cost_grid_tariff"], "withheld capacity charges": ["cost_penalty"]}


# EV-only balanced plan (group decision 11 Dec 2026): S and SEQ come from the *_noplan reruns, EV keeps its runs.
# NOPLAN=0 reproduces the earlier all-policies-planned results.
NOPLAN = os.environ.get("NOPLAN", "1") == "1"


def noplan(tag: str, pol: str) -> str:
    if not NOPLAN or pol not in ("S", "SEQ") or tag.startswith("timing_"):
        return tag
    return tag.replace("_step", "_noplan_step") if "_step" in tag else tag + "_noplan"


def load(slug: str, policy: str) -> pd.DataFrame:
    slug = noplan(slug, policy)
    path = sorted(Path("runs").glob(f"*_{policy}_{slug}"))[-1]
    d = pd.read_parquet(path / "days.parquet")
    assert "error" not in d or d.error.isna().all(), f"failed days in {path}"
    d = d.set_index(pd.to_datetime(d.date))
    for m, cols in MARKETS.items():
        d[m] = sum((-1 if c.startswith("cost") else 1) * d.get(c, 0.0) for c in cols)
    assert np.allclose(d[list(MARKETS)].sum(axis=1), d.profit_total, atol=0.01), "market split does not add up"
    d["cash"], d["objective"] = d.profit_total, d.score_objective
    d["dev_energy"], d["dev_capacity"] = d.undelivered_mwh, d.deviation_mwh - d.undelivered_mwh
    return d


def interval(x: pd.Series) -> dict:
    """The study's paired statistics (mmbid.metrics) plus the median and the share of ties."""
    return {**paired_stats(x.dropna()), "median": x.median(), "share_tied": (x.abs() <= 0.5).mean()}


def chart(split: pd.DataFrame, step: int) -> None:
    """S - EV and S - SEQ by market, simulated against realised (house style of analysis/cs_figures)."""
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight"})
    names, y = list(MARKETS), np.arange(len(MARKETS))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.8), sharey=True, sharex=True)
    for ax, other in zip(axes, ("EV", "SEQ"), strict=True):
        for test, off, colour in (("simulated", -0.2, "#6a4ce2"), ("realised", 0.2, "#b0b0b0")):
            row = split[(split.test == test) & (split.difference == f"S - {other}")].iloc[0]
            ax.barh(y + off, row[names].to_numpy(float), 0.4, color=colour, label=test)
        ax.axvline(0, color="black", lw=0.6)
        ax.set(title=f"S $-$ {other}", xlabel="EUR per day", yticks=y, yticklabels=names)
    axes[0].invert_yaxis()
    axes[1].legend()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"split_by_market_step{step}.{ext}", dpi=170)
    plt.close(fig)


def main(step: int, rounds: list[int]) -> None:
    OUT.mkdir(exist_ok=True)
    real = {p: load(f"simtest_real_step{step}", p) for p in NAMES}
    sim_rounds = {p: [load(f"simtest_r{r}_step{step}", p) for r in rounds] for p in NAMES}
    for i, r in enumerate(rounds):  # paired: the same drawn day for every policy
        assert all((sim_rounds[p][i].sim_day == sim_rounds["S"][i].sim_day).all() for p in NAMES), f"round {r}"
    num = lambda d: d.select_dtypes("number")  # noqa: E731
    sim = {p: num(pd.concat(v)).groupby(level=0).mean() for p, v in sim_rounds.items()}  # rounds averaged per day
    tests = {"simulated": sim, "realised": real}

    rows = []
    for test, res in tests.items():
        s = res["S"]
        pf = {c: s[[f"pf_{k}" for k in cols if f"pf_{k}" in s]] for c, cols in MARKETS.items()}
        pf_cash = sum((-1 if v.columns[0].startswith("pf_cost") else 1) * v.sum(axis=1) for v in pf.values()
                      if len(v.columns))
        assert np.allclose(pf_cash, s.perfect_foresight, atol=1.0), "PF deviates from its commitments"
        rows.append({"test": test, "policy": "PF", "cash": pf_cash.mean(), "dev_energy": 0.0,
                     "dev_capacity": 0.0, "objective": s.perfect_foresight.mean()})
        rows += [{"test": test, "policy": NAMES[p],
                  **res[p][["cash", "dev_energy", "dev_capacity", "objective"]].mean()} for p in ("D", "SEQ", "S")]
    main_table = pd.DataFrame(rows)

    diffs, split, effect = [], [], []
    for other in ("D", "SEQ"):
        name = f"S - {NAMES[other]}"
        per_test = {}
        for test, res in tests.items():
            per_test[test] = res["S"][["cash", "objective"]] - res[other][["cash", "objective"]]
            diffs += [{"test": test, "difference": name, "measure": m, **interval(per_test[test][m])}
                      for m in ("cash", "objective")]
            split.append({"test": test, "difference": name,
                          **(res["S"][list(MARKETS)] - res[other][list(MARKETS)]).mean()})
        gap = per_test["simulated"] - per_test["realised"]
        effect += [{"difference": name, "measure": m, **interval(gap[m])} for m in ("cash", "objective")]

    expected = pd.DataFrame([{"test": t, "policy": NAMES[p], "expected": res[p].insample_obj.mean(),
                              "achieved": res[p].objective.mean()} for t, res in tests.items() for p in ("S", "D")])
    old = load(f"simtest_oldev_step{step}", "D")[["cash", "dev_energy", "dev_capacity", "objective"]].mean()
    mw = pd.DataFrame([{"test": t, "policy": NAMES[p], **res[p].filter(like="avg_").filter(like="_mw").mean()}
                       for t, res in tests.items() for p in NAMES])

    per_run = []  # before averaging over rounds: mean of each round and the share of single runs S wins
    for other in ("D", "SEQ"):
        for m in ("cash", "objective"):
            d = [sim_rounds["S"][i][m] - sim_rounds[other][i][m] for i in range(len(rounds))]
            every = pd.concat(d)
            per_run.append({"difference": f"S - {NAMES[other]}", "measure": m, "runs_won": (every > 0).mean(),
                            "median_run": every.median(), **{f"round_{r}": x.mean() for r, x in zip(rounds, d,
                                                                                                    strict=True)}})

    for name, t in {"per_run": pd.DataFrame(per_run), "main_table": main_table, "differences": pd.DataFrame(diffs),
                    "simulated_minus_realised": pd.DataFrame(effect), "split_by_market": pd.DataFrame(split),
                    "expected_vs_achieved": expected, "committed_mw": mw}.items():
        t.to_csv(OUT / f"{name}_step{step}.csv", index=False)
        print(f"\n== {name}\n{t.round(2).to_string(index=False)}")
    print(f"\n== old EV (point forecast), realised\n{old.round(2).to_string()}")
    chart(pd.DataFrame(split), step)
    s_cash = sim["S"].cash.mean()
    ci = interval(sim["S"].cash - sim["D"].cash)
    print(f"\nstop rule: CI half-width of simulated S - EV cash {(ci['ci_high'] - ci['ci_low']) / 2:.0f} EUR/day, "
          f"1 % of S cash = {0.01 * s_cash:.0f}")

    # reproduction: the new code on realised days against the stored base runs (all 272 days, same platform)
    for p, slug, cur in (("S", "S", real["S"]), ("SEQ", "SEQ", real["SEQ"]),
                         ("D", "D", load(f"simtest_oldev_step{step}", "D"))):
        base = pd.read_parquet(sorted(Path("runs").glob(f"*_{slug}_{noplan('cs_base', slug)}"))[-1] / "days.parquet")
        base = base.set_index(pd.to_datetime(base.date)).loc[cur.index]
        cols = ["profit_total", "deviation_mwh", "perfect_foresight", "insample_obj"]
        print(f"reproduction {p}: largest |new - cs_base| over {len(cur)} days:",
              (cur[cols] - base[cols]).abs().max().round(4).to_dict())


if __name__ == "__main__":
    main(int(sys.argv[1]), [int(r) for r in sys.argv[2:]] or [1])
