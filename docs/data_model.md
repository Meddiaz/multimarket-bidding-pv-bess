# Data model and storage

Everything is stored as files in this repo, so it syncs over git:
- timeseries are Parquet (zstd), in long format with UTC timestamps;
- metadata is YAML, validated by the Pydantic schemas in `src/mmbid/schemas.py`;
- DuckDB is only a query engine over the Parquet files. There is no database file to merge.

**Budget:** the whole repo stays under about 1 GB.
- Market data: about 8 MB.
- Raw downloads: about 40 MB.
- One full backtest run: about 2–3 MB.
- Scenario sets are never stored (see "Forecasts & scenarios page" below).

## Layout

```
data/
  catalog.yaml              one entry per dataset (source, units, coverage, how to rebuild)
  raw/<source>/             original downloads, kept for traceability (statnett CSV, eSett parquet)
  market/<id>.parquet       cleaned datasets, rebuilt with `mmbid ingest`
models/
  planning/<id>.yaml        ModelSpec: summary, markets, stages, uncertainty, pros, cons, parameters
  planning/<id>.md          formulation (Markdown + LaTeX), optional
runs/<run_id>/              one folder per run, immutable once done
  run.yaml                  RunConfig: policy, backtest period, asset, params, storage, setup, provenance, status
  days.parquet              one row per backtest day (results)
  trajectories.parquet      realised 15-min schedule (optional)
  bids.parquet              submitted bid curves per day (optional, storage.bids; ~6.5 MB per 272-day run, main runs only)
  summary.yaml              n_days (solved) + n_failed (raised, profit NaN), aggregates (mean per day, totals) + kpis
                            (mmbid.kpis catalogue: ratios of sums), written last
  scratch/                  git-ignored (logs)
studies/<id>.yaml           named comparisons between policies (e.g. the VSS definitions)
.cache/                     git-ignored (scenario-lab output; forecasts/ = stored daily LEAR forecasts, see forecast.py)
```

## Datasets (`data/market/`)

| id | Resolution | Keys | Values |
|---|---|---|---|
| `da_price` | 15 min | area | price (EUR/MWh) |
| `imbalance` | 15 min | area | imbalance_price, up_price, down_price, direction, spread |
| `fcr` | 1 h | auction, area, product | price (EUR/MW/h), volume (MW) |
| `mfrr_cm` | 1 h | area, direction | price (EUR/MW/h), volume (MW) |

PV, forecasts and frequency will be added the same way: an ingest module, then `register_dataset`.

Every dataset follows the same rules:
- a `ts` column with the UTC start of the period;
- key columns for each dimension;
- one column per value, with its unit given in the catalog.

To read a dataset, call `mmbid.store.read_dataset("fcr", start, end, area="NO1", auction="D-1")`.

## Models and policies

- A **model** is one planning model: S (stochastic, coordinated), D (deterministic EV benchmark) or SEQ
  (stochastic sequential).
- A **policy** is a planning model; its label is the model id, e.g. `S`. `Policy.intraday` is optional and only
  kept so the archived `S+A2` runs stay readable (intraday models return in the master's thesis).
- Each model has a spec YAML, which is what the app shows: pros, cons, formulation and its runs.
- Method settings (branching, tail share, k·σ margin) are not in the spec: they are `mmbid.case.Case` defaults, overridden per run through `run.yaml` `params`.

## Runs

Life cycle: **staged → running → done | failed**.

1. Stage a run, either from the app (Runs → "Stage a new run") or with
   `mmbid runs stage --planning S --end 2026-08-31 --tag main`.
   This writes `run.yaml`.
2. Execute it, either from the app (the "Execute run" button starts a background process) or with
   `mmbid runs exec <run_id>`.
3. The runner (`src/mmbid/runner.py`) then:
   - records provenance (git commit and dirty flag, sha256 of the datasets, host, Python, solver);
   - writes `setup`: the resolved configuration with every default filled in, grouped by topic (policy, stages,
     forecasting, scenarios, bids, battery, imbalance, penalties, costs, solver, full case), from
     `mmbid.backtest.describe`. Runs stay comparable when code defaults change; the Runs page shows it and
     diffs it against another run;
   - calls the backtest function `params.runner` (default `mmbid.backtest:run`);
   - writes the outputs below.

The backtest function returns `(days, trajectories)`:

- **`days`**: one row per day.
  - Required columns: `date` and `profit_total` (out-of-sample, EUR).
  - Recommended columns (`DAY_RECOMMENDED` in `schemas.py`):
    - profit per market (`profit_da`, `profit_fcrn2`, `profit_fcrn1`, `profit_fcrd1`, `profit_cm_up/dn`,
      `profit_eam_up/dn`, `profit_fcr_activation`);
    - costs, positive = cost (`cost_imbalance`, `cost_fees`, `cost_degradation`, `cost_grid_tariff`,
      `cost_penalty` for the scoring penalties), so `profit_total` = Σ `profit_*` − Σ `cost_*`;
    - in-sample planning values (`insample_obj` at gate 1, optionally `insample_obj_gate2..5`);
    - `perfect_foresight` (realised-day LP with all markets free, an upper bound);
    - SoC, solve time, `n_solves`, `plan_slack` (should be 0).
  - Extra columns are allowed and appear in the app automatically.
- **`trajectories`**: long format (`ts`, `variable`, `value` float32).
  - Holds the realised 15-min schedule. The app plots these names when present: `p_R`, `p_ch`, `p_dis`,
    `soc`, `da` (award), `z_plus`, `z_minus`, `pv_avail`, `pv_forecast`, reserve awards `fcr*` and `cm_*`,
    EAM `eam_*` (offered and activated), prices `price_*`.
  - To save space, turn it off or limit the variables with `storage.trajectories` / `storage.trajectory_variables` in `run.yaml`.

**Scoring.** Every planning model is scored the same way: its bids are fixed, cleared at the realised prices,
and the day-D LP is solved once on the realised day (see `models/planning/S.md`).

**Out-of-sample comparisons** are always computed and never stored:
- `mmbid.metrics.compare_runs(a, b)` gives paired per-day differences with mean, 95 % CI and share of days won;
- `studies/main.yaml` names the headline pairs: VSS = S − D, value of coordination = S − SEQ;
- the app matches each pair to the newest finished run per policy that carries the study's tag.

## Forecasts & scenarios page

Scenario trees are too large to keep for every day and run, so they are not stored.

The app's "Forecasts & scenarios" page (`app/app_pages/scenario_lab.py`) regenerates them on demand for a chosen
date and generator configuration (cached in the Streamlit process, not on disk). It shows each forecast model
against the realised data, the candidate paths, and the planning tree at a chosen gate with the realised path.

Runs store only the parameters needed to regenerate their scenarios, in `run.yaml`.
