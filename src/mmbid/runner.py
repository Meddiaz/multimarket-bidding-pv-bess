"""Execute a staged run: runs/<id>/run.yaml (status staged) -> days.parquet, trajectories.parquet, summary.yaml.

The backtest itself is a function `fn(cfg: RunConfig) -> (days, trajectories | None)` found via
cfg.params["runner"] (default DEFAULT_RUNNER). The runner here only handles bookkeeping: status,
provenance, timing, writing and summarising.
"""
from __future__ import annotations

import importlib
import platform
import socket
import subprocess
import traceback
from datetime import UTC, datetime

from mmbid import paths, store
from mmbid.schemas import RunConfig

DEFAULT_RUNNER = "mmbid.backtest:run"
DATASETS_USED = ["da_price", "imbalance", "fcr", "fcr_activation", "mfrr_cm", "pv"]  # what MarketData reads


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def _resolve(target: str):
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


def execute(run_id: str) -> RunConfig:
    cfg = store.load_run(run_id)
    if cfg.status not in ("staged", "failed"):
        raise RuntimeError(f"run {run_id} has status {cfg.status}; only staged/failed runs can be executed")

    cat = store.load_catalog()
    cfg.provenance.git_commit = _git("rev-parse", "HEAD")
    cfg.provenance.git_dirty = bool(_git("status", "--porcelain")) if cfg.provenance.git_commit else None
    cfg.provenance.data_hashes = {d: store.sha256(paths.DATA / cat.get(d).file)
                                  for d in DATASETS_USED if (paths.DATA / cat.get(d).file).exists()}
    cfg.provenance.python = platform.python_version()
    cfg.provenance.host = socket.gethostname()
    cfg.status, cfg.started, cfg.finished, cfg.error = "running", _now(), None, None
    target = cfg.params.get("runner", DEFAULT_RUNNER)
    describe = getattr(importlib.import_module(target.partition(":")[0]), "describe", None)
    if describe is not None:  # resolved configuration + methods, see RunConfig.setup
        cfg.setup = describe(cfg)
        cfg.provenance.solver = cfg.setup.get("solver", {}).get("name")
    store.save_run(cfg)

    try:
        days, traj, *extra = _resolve(target)(cfg)  # optional third output: bid curves (storage.bids)
        store.write_days(run_id, days)
        if extra and extra[0] is not None and cfg.storage.bids:
            store.write_bids(run_id, extra[0])
        if traj is not None and cfg.storage.trajectories:
            if cfg.storage.trajectory_variables:
                traj = traj[traj.variable.isin(cfg.storage.trajectory_variables)]
            store.write_trajectories(run_id, traj)
        store.write_summary(run_id)
        cfg.status = "done"
    except Exception:
        cfg.status, cfg.error = "failed", traceback.format_exc(limit=5)
    cfg.finished = _now()
    store.save_run(cfg)
    return cfg
