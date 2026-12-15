"""mmbid command line: ingest data, stage and execute runs.  `uv run mmbid --help`"""
from datetime import UTC, date, datetime

import typer

from mmbid import store

app = typer.Typer(no_args_is_help=True, add_completion=False)
runs_app = typer.Typer(no_args_is_help=True)
app.add_typer(runs_app, name="runs", help="Stage, list and execute runs.")


@app.command()
def ingest(source: str = typer.Argument("all", help="statnett | esett | weather | activation | all")):
    """Rebuild data/market/*.parquet and data/catalog.yaml from data/raw/."""
    from mmbid.ingest import activation, esett, statnett, weather

    for name, mod in (("statnett", statnett), ("esett", esett), ("weather", weather), ("activation", activation)):
        if source in (name, "all"):
            mod.ingest()
            typer.echo(f"ingested {name}")
    for d in store.load_catalog().datasets:
        typer.echo(f"  {d.id:<10} {d.n_rows:>9} rows  {d.coverage_start} -> {d.coverage_end}")


@runs_app.command("stage")
def stage(
    planning: str = typer.Option(..., help="planning model id (models/planning/*.yaml), e.g. S, D, SEQ"),
    start: str = typer.Option("2026-01-01"),
    end: str = typer.Option(..., help="last backtest day (inclusive)"),
    step_days: int = typer.Option(1),
    slug: str = typer.Option("", help="short name appended to the run id"),
    description: str = typer.Option(""),
    tag: list[str] = typer.Option([], help="repeatable"),
    params: str = typer.Option("", help='YAML/JSON overrides, e.g. "{workers: 4, planning: {branching: [2,2,4,2,5]}}"'),
):
    """Write runs/<id>/run.yaml with status 'staged'."""
    import yaml

    from mmbid.schemas import Asset, Backtest, Policy, RunConfig, Storage

    known = {m.id for m in store.load_models() if m.level == "planning"}
    if planning not in known:
        raise typer.BadParameter(f"unknown planning model {planning}; known: {sorted(known)}")
    policy = Policy(planning=planning)
    overrides = yaml.safe_load(params) or {}
    asset = Asset(**overrides.pop("asset", {}))  # e.g. params "{asset: {pv_mw: 0}}"
    storage = Storage(**overrides.pop("storage", {}))  # e.g. params "{storage: {bids: true}}"
    cfg = RunConfig(
        id=store.new_run_id(policy.label, slug), description=description, tags=tag,
        created=datetime.now(UTC).replace(microsecond=0), policy=policy,
        backtest=Backtest(start=date.fromisoformat(start), end=date.fromisoformat(end), step_days=step_days),
        asset=asset, storage=storage, params=overrides,
    )
    store.save_run(cfg)
    typer.echo(cfg.id)


@runs_app.command("list")
def list_runs():
    for r in store.list_runs():
        typer.echo(f"{r.status:<8} {r.policy.label:<8} {r.id}")


@runs_app.command("exec")
def exec_run(run_id: str):
    """Execute a staged (or failed) run."""
    from mmbid.runner import execute

    cfg = execute(run_id)
    typer.echo(f"{cfg.id}: {cfg.status}")
    if cfg.error:
        typer.echo(cfg.error, err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
