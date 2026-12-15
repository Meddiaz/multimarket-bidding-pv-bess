"""S with vs without the balanced plan (batch 2026-12-10_noplan.sh), on realised and simulated days.
Per test: means of both runs and the paired daily difference (plan on - plan off) with a 95 % CI.
Run from the repo root: uv run python analysis/simulated_days/noplan.py"""
from pathlib import Path

import pandas as pd

from mmbid.metrics import paired_stats

COLS = {"profit_total": "profit (EUR)", "insample_obj": "in-sample objective (EUR)", "da_sold_mwh": "DA sold (MWh)",
        "da_bought_mwh": "DA bought (MWh)", "undelivered_mwh": "undelivered (MWh)",
        "imbalance_mwh": "imbalance (MWh)", "profit_eam_dn": "mFRR down energy (EUR)"}


def load(slug: str) -> pd.DataFrame:
    d = pd.read_parquet(sorted(Path("runs").glob(f"*_S_{slug}_step1"))[-1] / "days.parquet")
    assert "error" not in d or d.error.isna().all(), slug
    return d.set_index("date")


rows = []
for test in [t for t in ["real", "r1", "r2", "r3", "r4", "r5"] if list(Path("runs").glob(f"*_S_simtest_{t}_noplan_step1"))]:
    on, off = load(f"simtest_{test}"), load(f"simtest_{test}_noplan")
    assert on.index.equals(off.index), test
    for c, name in COLS.items():
        st = paired_stats(on[c] - off[c])
        rows.append({"test": test, "metric": name, "plan on": on[c].mean(), "plan off": off[c].mean(),
                     "on - off": st["mean"], "ci_low": st["ci_low"], "ci_high": st["ci_high"],
                     "share on > off": st["share_won"]})
t = pd.DataFrame(rows)
sim = t[t.test != "real"].groupby("metric", sort=False)[["plan on", "plan off", "on - off"]].mean()
print(t.round(2).to_string(index=False), "\n\nsimulated rounds 1-5, mean:\n", sim.round(2).to_string(), sep="")
t.to_csv(Path(__file__).parent / "results" / "noplan_step1.csv", index=False)
