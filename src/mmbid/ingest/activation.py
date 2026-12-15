"""Measured FCR activation per quarter-hour (from Fingrid 10 Hz frequency) -> data/market/fcr_activation.parquet.

The 1 s frequency store and the activation computation live in the v1 code (scripts/fetch_v1_sources.py); the
raw frequency (~18 MB per month) stays git-ignored in archive/modelling_v1. The per-quarter activation files are small
and
are copied to data/raw/fcr_activation/.

e_X = energy activated per MW committed in the quarter [MWh/MW], from linear droop curves:
FCR-N 49.9-50.1 Hz (full at ±100 mHz), FCR-D up 49.9-49.5 Hz, FCR-D down 50.1-50.5 Hz.
"""
import shutil

import pandas as pd

from mmbid import paths
from mmbid.schemas import Dataset
from mmbid.store import register_dataset

RAW = paths.RAW / "fcr_activation"
V1_PROCESSED = paths.ROOT / "archive" / "modelling_v1" / "bess-multimarket" / "data" / "processed"
COLS = {"e_N_up": "e_n_up", "e_N_dn": "e_n_down", "e_DU": "e_d_up", "e_DD": "e_d_down"}


def ingest() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for f in V1_PROCESSED.glob("activation_measured_*.parquet"):
        shutil.copy2(f, RAW / f.name)
    df = pd.concat(pd.read_parquet(f) for f in sorted(RAW.glob("*.parquet")))
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    out = df[list(COLS) + ["coverage"]].rename(columns=COLS).rename_axis("ts").reset_index()
    register_dataset(Dataset(
        id="fcr_activation", title="FCR activation energy per MW committed (measured frequency)",
        description="Energy activated per MW of FCR committed in each quarter-hour, from Fingrid 10 Hz frequency.",
        file="market/fcr_activation.parquet", source="Fingrid dataset 339 (frequency, 10 Hz)",
        source_url="https://data.fingrid.fi/en/datasets/339", raw=["raw/fcr_activation/*.parquet"],
        ingest="mmbid ingest activation", resolution="15min",
        value_columns={**{v: "MWh/MW" for v in COLS.values()}, "coverage": "share of seconds with data"},
        notes=["Linear droop: FCR-N full at ±0.1 Hz; FCR-D 49.9→49.5 Hz (up) and 50.1→50.5 Hz (down)."],
    ), out)
