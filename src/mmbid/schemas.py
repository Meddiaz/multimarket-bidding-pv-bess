"""Pydantic schemas for every metadata file in the repo (YAML), plus column contracts for run Parquet files.

File-type overview (see docs/data_model.md):
  data/catalog.yaml          -> Catalog (list of Dataset)
  models/<level>/<id>.yaml   -> ModelSpec   (+ optional <id>.md with the formulation)
  runs/<run_id>/run.yaml     -> RunConfig
  runs/<run_id>/summary.yaml -> RunSummary
  studies/<id>.yaml          -> Study
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel

# ---------------------------------------------------------------- data catalog


class Dataset(BaseModel):
    id: str
    title: str
    description: str = ""
    file: str  # relative to data/
    source: str
    source_url: str | None = None
    raw: list[str] = []  # raw files/globs (relative to data/) it is built from
    ingest: str | None = None  # command that rebuilds it
    resolution: str  # "15min", "1h"
    time_column: str = "ts"  # always UTC, start of period
    key_columns: list[str] = []  # dimensions besides time (area, product, ...)
    value_columns: dict[str, str] = {}  # column -> unit
    coverage_start: datetime | None = None
    coverage_end: datetime | None = None
    n_rows: int | None = None
    ingested_at: datetime | None = None
    notes: list[str] = []


class Catalog(BaseModel):
    datasets: list[Dataset] = []

    def get(self, dataset_id: str) -> Dataset:
        for d in self.datasets:
            if d.id == dataset_id:
                return d
        raise KeyError(dataset_id)


# ---------------------------------------------------------------- models

Level = Literal["planning", "intraday"]


class ModelSpec(BaseModel):
    id: str  # e.g. "S", "D", "A2"
    name: str
    level: Level
    status: Literal["planned", "implemented", "deprecated"] = "planned"
    summary: str
    markets: list[str] = []
    stages: list[str] = []
    uncertainty: str = ""
    formulation: str | None = None  # Markdown file next to the yaml (LaTeX in $...$ / $$...$$)
    pros: list[str] = []
    cons: list[str] = []
    references: list[str] = []


class Policy(BaseModel):
    """A policy is a planning model (S, D, SEQ). `intraday` is kept so archived S+A2 runs stay readable."""

    planning: str
    intraday: str | None = None

    @property
    def label(self) -> str:
        return self.planning if self.intraday is None else f"{self.planning}+{self.intraday}"


# ---------------------------------------------------------------- runs

RunStatus = Literal["staged", "running", "done", "failed"]


class Asset(BaseModel):
    area: str = "NO1"
    bess_mw: float = 10.0
    bess_mwh: float = 20.0
    pv_mw: float = 20.0
    export_mw: float = 20.0
    import_mw: float = 10.0
    # one-way efficiencies: sqrt(0.85) = 0.922, round trip 0.85 (Cole et al. 2025, NREL; report section 7.1).
    # 0.95 each (0.90 round trip) in runs before 3 Dec 2026
    eta_charge: float = 0.922
    eta_discharge: float = 0.922


class Backtest(BaseModel):
    start: date
    end: date
    step_days: int = 1
    training_window_days: int = 90
    data_start: date = date(2025, 10, 1)  # never train on data before the 15-min DA regime


class Storage(BaseModel):
    """What the run writes. Kept small so all runs fit in git (< ~1 GB in total)."""

    trajectories: bool = True  # realised 15-min schedule per day (a few MB per run)
    trajectory_variables: list[str] | None = None  # None = everything the model reports
    bids: bool = False  # submitted bid curves per day -> bids.parquet (~10 MB per run; main runs only)


class Provenance(BaseModel):
    git_commit: str | None = None
    git_dirty: bool | None = None
    data_hashes: dict[str, str] = {}  # dataset id -> sha256 of its parquet file
    solver: str | None = None
    python: str | None = None
    host: str | None = None


class RunConfig(BaseModel):
    id: str
    description: str = ""
    tags: list[str] = []
    created: datetime
    created_by: str | None = None
    status: RunStatus = "staged"
    policy: Policy
    backtest: Backtest
    asset: Asset = Asset()
    params: dict[str, Any] = {}  # overrides of mmbid.case.Case sections (planning, costs, ...) + runner/workers
    storage: Storage = Storage()
    # resolved configuration (all defaults filled in) and the methods used, by section: policy, stages, forecasting,
    # scenarios, bids, battery, imbalance, penalties, costs, solver, case. Written when the run executes
    # (mmbid.backtest.describe), so runs stay comparable when code defaults change.
    setup: dict[str, Any] = {}
    provenance: Provenance = Provenance()
    started: datetime | None = None
    finished: datetime | None = None
    error: str | None = None


class RunSummary(BaseModel):
    n_days: int  # days with a result (profit_total not NaN)
    n_failed: int = 0  # days that raised (profit_total NaN, error column in days.parquet)
    metrics: dict[str, float]  # mean per day of each numeric column in days.parquet
    totals: dict[str, float]  # sum over days
    kpis: dict[str, float] = {}  # mmbid.kpis.run_kpis: indicators aggregated as the catalogue says (ratios of sums)
    written: datetime


# Column contract for runs/<id>/days.parquet (one row per backtest day). Extra columns are allowed.
DAY_REQUIRED = {"date": "date", "profit_total": "EUR, out-of-sample realised profit of the day"}
DAY_RECOMMENDED = {
    "profit_da": "EUR, day-ahead",
    "profit_fcrn2": "EUR, FCR-N D-2 capacity",
    "profit_fcrn1": "EUR, FCR-N D-1 capacity",
    "profit_fcrd1": "EUR, FCR-D up D-1 capacity",
    "profit_cm_up": "EUR, mFRR CM up",
    "profit_cm_dn": "EUR, mFRR CM down",
    "profit_eam_up": "EUR, mFRR EAM up activation",
    "profit_eam_dn": "EUR, mFRR EAM down activation (negative = paid for buying back)",
    "profit_fcr_activation": "EUR, FCR-N activation energy at the mFRR price",
    "cost_imbalance": "EUR, imbalance settlement (cost > 0)",
    "cost_fees": "EUR, eSett imbalance + volume fee on imbalance volume",
    "cost_degradation": "EUR",
    "cost_grid_tariff": "EUR, grid energy tariff (import and export)",
    "cost_penalty": "EUR, scoring penalties (mFRR CM not offered, FCR shortfall, energy/power slacks)",
    "insample_obj": "EUR, planning expected objective at gate 1 (in-sample)",
    "insample_obj_gate2": "EUR, expected objective when re-solved at gate 2 (optional)",
    "insample_obj_gate3": "EUR, expected objective when re-solved at gate 3 (optional)",
    "insample_obj_gate4": "EUR, expected objective when re-solved at gate 4 (optional)",
    "insample_obj_gate5": "EUR, expected objective when re-solved at gate 5 (optional)",
    "insample_profit": "EUR, gate-1 bids fixed, expected cash profit on S's gate-1 tree (in-sample; D = textbook EEV)",
    "insample_eval_obj": "EUR, same evaluation incl. the planning deviation cost",
    "insample_deviation_mwh": "MWh, expected deviation in that evaluation",
    "insample_profit_gate2": "EUR, bids of stages 1..g fixed on S's gate-g tree "
                             "(also _gate3.._gate5; _eval_obj, _deviation_mwh)",
    "insample_ws_obj": "EUR, in-sample wait-and-see on S's gate-1 tree (each leaf solved with full information); "
                       "EVPI = WS - insample_obj",
    "insample_ws_profit": "EUR, expected cash profit of the wait-and-see solution",
    "pf_profit_da": "EUR, perfect-foresight revenue per market (also pf_profit_<market>, pf_cost_<cost>; "
                    "sums to perfect_foresight)",
    "insample_eval_time_s": "s, solve time of the in-sample evaluations",
    "perfect_foresight": "EUR, realised-day LP with all markets free (upper bound)",
    "soc_start": "MWh",
    "soc_end": "MWh",
    "solve_time_s": "s, total over all solves of the day",
    "n_solves": "count",
    "undelivered_mwh": "MWh, committed energy that could not be delivered (imbalance beyond the PV band)",
    "committed_mwh": "MWh committed on the realised day: |DA| + activated mFRR + FCR activation energy",
    "undelivered_share": "undelivered_mwh / committed_mwh (summary: use the ratio of sums)",
    "imbalance_mwh": "MWh, imbalance within the PV-error band",
    "simultaneous_mwh": "MWh, min(charge, discharge) summed: energy cycled through the battery at the same time "
                        "(LP relaxation; burns about 10 % of it as losses)",
    "simultaneous_quarters": "count of quarters with simultaneous charge and discharge (> 1 kW)",
    "plan_slack": "MWh, planning feasibility slack (should be 0)",
}

# Column contract for runs/<id>/bids.parquet (optional, storage.bids): one row per curve point. period = delivery
# hour (capacity markets) or quarter (DA, EAM) of the day, 0-based; point = index on the curve (prices ascending).
BID_COLUMNS = {"date": "delivery day", "market": "str", "period": "int16", "point": "int8",
               "price": "float32, EUR/MWh (energy) or EUR/MW/h (capacity)", "volume": "float32, MW"}

# Column contract for runs/<id>/trajectories.parquet (long format, 15-min).
TRAJECTORY_COLUMNS = {"ts": "UTC timestamp", "variable": "str", "value": "float32"}


# ---------------------------------------------------------------- studies


class Comparison(BaseModel):
    label: str  # "VSS planning"
    a: Policy
    b: Policy  # metric = a - b, paired per day
    metric: str = "profit_total"


class Study(BaseModel):
    id: str
    title: str
    description: str = ""
    run_tag: str | None = None  # only runs with this tag are matched to the policies
    comparisons: list[Comparison]
