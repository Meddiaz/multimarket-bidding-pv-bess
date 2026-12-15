"""Read/write the file-based store: data catalog, model specs, runs and studies.

Timeseries are Parquet (zstd), metadata is YAML validated by mmbid.schemas. DuckDB is used only as a
query engine over the Parquet files; there is no database file.
"""
from __future__ import annotations

import hashlib
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from mmbid import paths
from mmbid.schemas import (
    DAY_REQUIRED,
    TRAJECTORY_COLUMNS,
    Catalog,
    Dataset,
    ModelSpec,
    RunConfig,
    RunSummary,
    Study,
)

PARQUET_OPTS = {"compression": "zstd", "index": False}

# ---------------------------------------------------------------- yaml helpers


def read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_yaml(path: Path, obj) -> None:
    data = obj.model_dump(mode="json", exclude_none=True) if hasattr(obj, "model_dump") else obj
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")  # write + rename: a killed process never leaves a partial file
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True, width=110)
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- data catalog


def load_catalog() -> Catalog:
    return Catalog(**read_yaml(paths.CATALOG)) if paths.CATALOG.exists() else Catalog()


def register_dataset(ds: Dataset, df: pd.DataFrame) -> None:
    """Write df to data/<ds.file> and upsert its catalog entry with coverage and row count."""
    out = paths.DATA / ds.file
    out.parent.mkdir(parents=True, exist_ok=True)
    # one timestamp type everywhere (µs, UTC) so DuckDB filters work on every dataset
    df = df.assign(**{ds.time_column: df[ds.time_column].astype("datetime64[us, UTC]")})
    df.to_parquet(out, **PARQUET_OPTS)
    t = df[ds.time_column]
    ds = ds.model_copy(update={
        "coverage_start": t.min().to_pydatetime(), "coverage_end": t.max().to_pydatetime(),
        "n_rows": len(df), "ingested_at": datetime.now(UTC).replace(microsecond=0),
    })
    cat = load_catalog()
    cat.datasets = [d for d in cat.datasets if d.id != ds.id] + [ds]
    cat.datasets.sort(key=lambda d: d.id)
    write_yaml(paths.CATALOG, cat)


def read_dataset(dataset_id: str, start=None, end=None, **filters) -> pd.DataFrame:
    """Load a dataset, optionally restricted to [start, end) (UTC) and equality filters on key columns."""
    ds = load_catalog().get(dataset_id)
    where, params = [], []
    if start is not None:
        where.append(f"{ds.time_column} >= ?")
        params.append(pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tz is None else pd.Timestamp(start))
    if end is not None:
        where.append(f"{ds.time_column} < ?")
        params.append(pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tz is None else pd.Timestamp(end))
    for col, val in filters.items():
        vals = val if isinstance(val, list | tuple) else [val]
        where.append(f"{col} IN ({', '.join('?' * len(vals))})")
        params.extend(vals)
    sql = f"SELECT * FROM read_parquet('{(paths.DATA / ds.file).as_posix()}')"
    if where:
        sql += " WHERE " + " AND ".join(where)
    df = duckdb.execute(sql + f" ORDER BY {ds.time_column}", params).df()
    df[ds.time_column] = pd.to_datetime(df[ds.time_column], utc=True)
    return df


# ---------------------------------------------------------------- models


def load_models() -> list[ModelSpec]:
    specs = [ModelSpec(**read_yaml(p)) for p in sorted(paths.MODELS.glob("*/*.yaml"))]
    return sorted(specs, key=lambda m: (m.level != "planning", m.id))


def model_formulation(spec: ModelSpec) -> str | None:
    if not spec.formulation:
        return None
    p = paths.MODELS / spec.level / spec.formulation
    return p.read_text(encoding="utf-8") if p.exists() else None


# ---------------------------------------------------------------- runs


def new_run_id(policy_label: str, slug: str = "") -> str:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    s = re.sub(r"[^A-Za-z0-9+_-]+", "-", f"{policy_label}_{slug}".strip("_"))
    return f"{stamp}_{s}"


def run_dir(run_id: str) -> Path:
    return paths.RUNS / run_id


def save_run(cfg: RunConfig) -> None:
    write_yaml(run_dir(cfg.id) / "run.yaml", cfg)


def load_run(run_id: str) -> RunConfig:
    return RunConfig(**read_yaml(run_dir(run_id) / "run.yaml"))


def list_runs() -> list[RunConfig]:
    runs = [RunConfig(**read_yaml(p)) for p in paths.RUNS.glob("*/run.yaml")]
    return sorted(runs, key=lambda r: r.created, reverse=True)


def write_days(run_id: str, days: pd.DataFrame) -> None:
    missing = set(DAY_REQUIRED) - set(days.columns)
    if missing:
        raise ValueError(f"days.parquet is missing required columns {missing}")
    days.sort_values("date").to_parquet(run_dir(run_id) / "days.parquet", **PARQUET_OPTS)


def write_trajectories(run_id: str, traj: pd.DataFrame) -> None:
    missing = set(TRAJECTORY_COLUMNS) - set(traj.columns)
    if missing:
        raise ValueError(f"trajectories.parquet is missing columns {missing}")
    traj = traj.astype({"variable": "category", "value": "float32"})
    traj.sort_values(["variable", "ts"]).to_parquet(run_dir(run_id) / "trajectories.parquet", **PARQUET_OPTS)


def write_bids(run_id: str, bids: pd.DataFrame) -> None:
    from mmbid.schemas import BID_COLUMNS
    missing = set(BID_COLUMNS) - set(bids.columns)
    if missing:
        raise ValueError(f"bids.parquet is missing columns {missing}")
    bids = bids.astype({"market": "category", "period": "int16", "point": "int8", "price": "float32",
                        "volume": "float32"})
    bids.sort_values(["date", "market", "period", "point"]).to_parquet(run_dir(run_id) / "bids.parquet", **PARQUET_OPTS)


def read_days(run_id: str) -> pd.DataFrame | None:
    p = run_dir(run_id) / "days.parquet"
    return pd.read_parquet(p) if p.exists() else None


def read_trajectories(run_id: str, start=None, end=None, variables: list[str] | None = None) -> pd.DataFrame | None:
    p = run_dir(run_id) / "trajectories.parquet"
    if not p.exists():
        return None
    filters = []
    if start is not None:
        filters.append(("ts", ">=", pd.Timestamp(start)))
    if end is not None:
        filters.append(("ts", "<", pd.Timestamp(end)))
    if variables:
        filters.append(("variable", "in", variables))
    return pd.read_parquet(p, filters=filters or None)


def write_summary(run_id: str) -> RunSummary:
    days = read_days(run_id)
    num = days.select_dtypes("number")
    from mmbid.kpis import run_kpis

    ok = days["profit_total"].notna()
    summary = RunSummary(
        n_days=int(ok.sum()),
        n_failed=int((~ok).sum()),
        metrics={k: float(v) for k, v in num.mean().items()},
        totals={k: float(v) for k, v in num.sum().items()},
        kpis=run_kpis(days),
        written=datetime.now(UTC).replace(microsecond=0),
    )
    write_yaml(run_dir(run_id) / "summary.yaml", summary)
    return summary


def read_summary(run_id: str) -> RunSummary | None:
    p = run_dir(run_id) / "summary.yaml"
    return RunSummary(**read_yaml(p)) if p.exists() else None


# ---------------------------------------------------------------- studies


def load_studies() -> list[Study]:
    return [Study(**read_yaml(p)) for p in sorted(paths.STUDIES.glob("*.yaml"))]
