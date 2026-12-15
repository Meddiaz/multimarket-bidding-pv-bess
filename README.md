# Stochastic multimarket bidding for PV + BESS in NO1

Code, market data and run results behind an NTNU project thesis (TIØ4500, autumn 2026) on bidding a hybrid PV and
battery portfolio in the Norwegian day-ahead, reserve and balancing markets. The thesis text is not part of this
repository. In the report, policy D is called EV and SEQ is called MYO.

## Setup

```bash
uv sync
uv run pytest tests
```

The cleaned market data (`data/market/`) is included, so runs and analyses work without re-downloading. The raw
downloads are not included.

## Layout

| Path | Content |
|---|---|
| `src/mmbid/` | Python package: model, scenario generation, forecasts, backtest, run store, CLI |
| `models/planning/` | Policy specifications S, D (EV) and SEQ (MYO), as YAML and Markdown |
| `data/market/`, `data/catalog.yaml` | Cleaned market data (NO1) and its catalogue |
| `runs/` | Finished backtest runs behind the report: `run.yaml` (full settings), `days.parquet` (one row per test day), `summary.yaml`, and bids and trajectories where stored |
| `studies/main.yaml` | The headline comparisons |
| `analysis/cs_figures/` | `make_figures.py` regenerates the report's figures and tables from `runs/` (CSV tables in `out/`) |
| `analysis/simulated_days/` | `report.py` and `noplan.py` build the simulated-day tables; results in `results/` |
| `docs/data_model.md` | Storage format and run life cycle |

## Reproducing the results

```bash
uv run python analysis/cs_figures/make_figures.py
uv run python analysis/simulated_days/report.py 1 1 2 3 4 5
uv run mmbid runs stage --planning S --start 2026-01-01 --end 2026-09-29 --tag main
uv run mmbid runs exec <run_id>        # new runs need a Gurobi licence
```

Run folders are named `<date>_<time>_<policy>_<slug>`. The test period is 272 delivery days, 1 January to
29 September 2026. A full backtest takes hours on a cluster, so the finished runs are included.
