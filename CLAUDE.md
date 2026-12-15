# CLAUDE.md

Python package `mmbid`: stochastic multimarket bidding for a PV + battery portfolio in NO1 (NTNU project thesis).
Claude Code was used in developing this code. See `README.md` for the layout.

## Commands

- `uv sync` installs the environment.
- `uv run pytest tests` runs the tests. The full suite takes a long time; `tests/test_model.py` and `tests/test_kpis.py` are quick.
- `uv run mmbid runs stage ...` creates a run and `uv run mmbid runs exec <run_id>` executes it. This needs a Gurobi licence.
- `uv run python analysis/cs_figures/make_figures.py` and `uv run python analysis/simulated_days/report.py 1 1 2 3 4 5` rebuild the report's tables from `runs/`.

## Conventions

- Policies are named S, D and SEQ in code and in `runs/`; the report calls D "EV" and SEQ "MYO".
- Each run in `runs/<id>/` holds `run.yaml` (all settings), `days.parquet` and `summary.yaml`. Do not edit finished runs.
- Market data lives in `data/market/` (Parquet, described in `data/catalog.yaml`); the storage format is in `docs/data_model.md`.
- The model is a risk-neutral planning LP solved with Gurobi; results depend on the solver thread count, so compare runs with the same settings.
- Forecasts are cached in `.cache/` (git-ignored) and recomputed when missing, which is slow.
