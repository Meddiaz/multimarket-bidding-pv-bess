"""Comparisons between runs: paired per-day differences (VSS and friends)."""
from __future__ import annotations

import math

import pandas as pd

from mmbid import store
from mmbid.schemas import Comparison, Policy, RunConfig, Study


def find_run(policy: Policy, tag: str | None = None) -> RunConfig | None:
    """Newest finished run with this policy (and tag, if given)."""
    for r in store.list_runs():  # newest first
        if r.status == "done" and r.policy == policy and (tag is None or tag in r.tags):
            return r
    return None


def paired(days_a: pd.DataFrame, days_b: pd.DataFrame, metric: str = "profit_total") -> pd.DataFrame:
    """Per-day a, b and diff = a - b on the days both runs cover."""
    a = days_a.set_index("date")[metric].rename("a")
    b = days_b.set_index("date")[metric].rename("b")
    df = pd.concat([a, b], axis=1, join="inner").reset_index()
    df["diff"] = df.a - df.b
    return df


def paired_stats(diff: pd.Series, z: float = 1.96) -> dict[str, float]:
    n = int(diff.count())
    mean = float(diff.mean()) if n else math.nan
    se = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
    return {"n_days": n, "mean": mean, "ci_low": mean - z * se, "ci_high": mean + z * se,
            "share_won": float((diff > 0).sum() / n) if n else math.nan, "total": float(diff.sum())}


def evaluate(study: Study) -> list[dict]:
    rows = []
    for c in study.comparisons:
        ra, rb = find_run(c.a, study.run_tag), find_run(c.b, study.run_tag)
        row = {"label": c.label, "a": c.a.label, "b": c.b.label, "metric": c.metric,
               "run_a": ra.id if ra else None, "run_b": rb.id if rb else None}
        if ra and rb:
            row.update(paired_stats(paired(store.read_days(ra.id), store.read_days(rb.id), c.metric)["diff"]))
        rows.append(row)
    return rows


def compare_runs(run_a: str, run_b: str, metric: str = "profit_total") -> tuple[pd.DataFrame, dict]:
    df = paired(store.read_days(run_a), store.read_days(run_b), metric)
    return df, paired_stats(df["diff"])


__all__ = ["Comparison", "compare_runs", "evaluate", "find_run", "paired", "paired_stats"]
