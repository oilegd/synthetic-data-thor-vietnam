"""Typer CLI: one command per stage (``thor ingest | quality | describe | ml | tda | panel |
map | synth | synth-missions | fill | evaluate | site | card | release``), plus ``thor all``
and ``thor status``. The stage list itself lives in :mod:`thor_synth.stages`."""

from __future__ import annotations

import contextlib
import random
import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from thor_synth.config import load_config
from thor_synth.io import progress, setup_logging

for _stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
    with contextlib.suppress(AttributeError, ValueError):
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    help="THOR Vietnam: partitioned store, statistics, LightGBM, TDA, maps and MOSTLY AI synthetic gap filling.",
)
_state: dict = {}

Force = Annotated[bool, typer.Option("--force", "-f", help="Re-run even if outputs exist.")]


@app.callback()
def main(
    config: Annotated[
        list[Path] | None,
        typer.Option(
            "--config", "-c", help="Extra YAML merged on top of config/default.yaml (repeatable)."
        ),
    ] = None,
    set_: Annotated[
        list[str] | None,
        typer.Option(
            "--set", "-s", help="Dot-list override, e.g. ml.sample_size=100000 (repeatable)."
        ),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    cfg = load_config(config, set_)
    setup_logging(cfg, "DEBUG" if verbose else "INFO")
    _state["cfg"] = cfg


def _cfg():
    return _state["cfg"]


@app.command()
def ingest(force: Force = False) -> None:
    """Sanitise, clean and Hive-partition the raw CSV; manifest, gaps, schema.md."""
    from thor_synth import ingest as stage

    stage.run(_cfg(), force)


@app.command()
def quality(
    force: Force = False,
    fail_on: Annotated[
        str | None,
        typer.Option(
            help="Exit with code 1 when a check reaches this level: error | warn | never "
            "(default: quality.fail_on in the config)."
        ),
    ] = None,
) -> None:
    """Data-quality checks (schema, completeness, validity, consistency, duplicates, coverage)."""
    from thor_synth import quality as stage

    cfg = _cfg()
    if fail_on is not None:
        if fail_on not in ("error", "warn", "never"):
            raise typer.BadParameter(f"unknown level {fail_on!r}")
        cfg.quality.fail_on = fail_on
    code = stage.exit_code(cfg, stage.run(cfg, force))
    if code:
        logger.error(f"data-quality checks reached the '{cfg.quality.fail_on}' level")
        raise typer.Exit(code)


@app.command()
def describe(
    force: Force = False,
    view: Annotated[
        str | None,
        typer.Option(
            help="Describe a subset of the filled store instead: real | augmented | synthetic | all "
            "(outputs go to reports/views/<view>/)."
        ),
    ] = None,
) -> None:
    """Descriptive statistics as lazy aggregations: tables, figures, descriptive.md."""
    from thor_synth import describe as stage

    if view is not None and view not in ("real", "augmented", "synthetic", "all"):
        raise typer.BadParameter(f"unknown view {view!r}")
    stage.run(_cfg(), force, view=view)


@app.command()
def ml(force: Force = False) -> None:
    """LightGBM multiclass study with time-based split, Optuna and SHAP."""
    from thor_synth import ml as stage

    stage.run(_cfg(), force)


@app.command()
def tda(force: Force = False) -> None:
    """Monthly Vietoris-Rips persistence, topological features and a Mapper graph."""
    from thor_synth import tda as stage

    stage.run(_cfg(), force)


@app.command("map")
def map_(force: Force = False) -> None:
    """Interactive lonboard map, GeoParquet export and datashader density rasters."""
    from thor_synth import maps as stage

    stage.run(_cfg(), force)


@app.command()
def synth(force: Force = False) -> None:
    """Train a MOSTLY AI generator (local mode), generate, QA report and TSTR."""
    from thor_synth import synth as stage

    stage.run(_cfg(), force)


@app.command()
def fill(
    force: Force = False,
    mode: Annotated[
        list[str] | None,
        typer.Option(
            "--mode",
            "-m",
            help="Run only these modes (repeatable): impute | temporal_gap | rebalance. "
            "Default: every mode enabled in the config.",
        ),
    ] = None,
) -> None:
    """Gap filling (imputation, temporal gaps, rebalancing) and real-vs-synthetic report."""
    from thor_synth import fill as stage

    stage.run(_cfg(), force, modes=mode or None)


@app.command()
def evaluate(
    force: Force = False,
    only: Annotated[
        list[str] | None,
        typer.Option(
            "--only",
            "-o",
            help="Run only these parts (repeatable): imputation | gap_backtest | conformal | "
            "spatial_cv | sdmetrics | baselines | sampling | conformance | integrity. Default: "
            "every part enabled in the config.",
        ),
    ] = None,
) -> None:
    """Masked-imputation benchmark, conformal sets, spatial CV, SDMetrics, conformance."""
    from thor_synth import evaluate as stage

    unknown = [p for p in only or [] if p not in stage.PARTS]
    if unknown:
        raise typer.BadParameter(f"unknown parts {unknown}; choose from {list(stage.PARTS)}")
    stage.run(_cfg(), force, parts=only or None)


@app.command()
def panel(force: Force = False) -> None:
    """PRIO-GRID/H3 cell-month panels, Gi* hotspots, Moran's I vs TDA, forecast benchmark."""
    from thor_synth import panel as stage

    stage.run(_cfg(), force)


@app.command("synth-missions")
def synth_missions(
    force: Force = False,
    reuse: Annotated[
        bool,
        typer.Option(
            "--reuse",
            help="Only re-evaluate the saved synthetic missions (no training or generation).",
        ),
    ] = False,
) -> None:
    """Two-table MOSTLY AI generator: missions and their records, with a structure check."""
    from thor_synth import missions as stage

    stage.run(_cfg(), force, reuse=reuse)


@app.command()
def site(
    force: Force = False,
    serve: Annotated[
        bool,
        typer.Option("--serve", help="After building, serve reports/site on 127.0.0.1."),
    ] = False,
) -> None:
    """Static web map: H3 hexagons as vector tiles in one PMTiles file + a MapLibre page."""
    from thor_synth import webmap as stage

    cfg = _cfg()
    stage.run(cfg, force)
    if serve:
        stage.serve(cfg)


@app.command()
def card(force: Force = False) -> None:
    """Datasheet, Hugging Face dataset card and validated Croissant metadata for the output data."""
    from thor_synth import card as stage

    stage.run(_cfg(), force)


@app.command()
def release(
    force: Force = False,
    push: Annotated[
        bool, typer.Option("--push", help="Upload the checked release to the Hugging Face Hub.")
    ] = False,
    public: Annotated[
        bool,
        typer.Option(
            "--public",
            help="Create a new repository public, or allow uploading to an existing public one.",
        ),
    ] = False,
    repo_id: Annotated[
        str | None,
        typer.Option("--repo-id", help="Dataset id 'owner/name' (default: release.repo_id)."),
    ] = None,
) -> None:
    """Filled store as a Hugging Face dataset: yearly Parquet files, card, datasheet, Croissant."""
    from thor_synth import release as stage

    try:
        stage.run(_cfg(), force, push_to_hub=push, public=public, repo_id=repo_id)
    except RuntimeError as e:
        logger.error(str(e))
        raise typer.Exit(2) from e


@app.command("all")
def all_(
    force: Force = False,
    start: Annotated[
        str | None, typer.Option("--from", help="First stage to run (default: ingest).")
    ] = None,
    until: Annotated[
        str | None, typer.Option("--until", help="Last stage to run (default: card).")
    ] = None,
    only: Annotated[
        list[str] | None,
        typer.Option("--only", "-o", help="Run just these stages, in pipeline order (repeatable)."),
    ] = None,
) -> None:
    """Run the stages in order; each one is skipped while its outputs are up to date.

    A stage is rebuilt when its config, a YAML table it reads or an upstream stage changed
    (`thor status` shows which). `--force` rebuilds every selected stage. `thor release` is
    never part of this command.
    """
    from thor_synth import stages

    cfg = _cfg()
    try:
        chain = stages.select(start, until, only)
    except (KeyError, ValueError) as e:
        raise typer.BadParameter(str(e.args[0])) from e
    for st in chain:
        logger.info(f"===== {st.command} =====")
        mod = st.load()
        result = mod.run(cfg, force)
        if st.name == "quality" and mod.exit_code(cfg, result):
            logger.error(
                f"data-quality checks reached the '{cfg.quality.fail_on}' level; stopping "
                "before the stages that build on these data"
            )
            raise typer.Exit(1)


@app.command()
def status(
    check: Annotated[
        bool,
        typer.Option(
            "--check", help="Exit with code 1 unless every stage of `thor all` is up to date."
        ),
    ] = False,
) -> None:
    """Which stages are up to date, and why the others would be rebuilt (reads markers only)."""
    from rich.console import Console
    from rich.table import Table

    from thor_synth import stages
    from thor_synth.io import read_marker, stage_state

    cfg = _cfg()
    table = Table(box=None, pad_edge=False)
    for column in ("stage", "state", "last finished"):
        table.add_column(column)
    stale: set[str] = set()
    for st in stages.STAGES:
        reason = stage_state(cfg, st.name)
        if reason is None:
            waiting = [stages.get(up).command for up in st.upstream if up in stale]
            if waiting:
                reason = f"`{waiting[0]}` upstream is not up to date"
        if reason is not None:
            stale.add(st.name)
        state = "up to date" if reason is None else f"stale: {reason}"
        if reason == "never run":
            state = "never run"
        table.add_row(st.command, state, read_marker(cfg, st.name).get("finished", ""))
    Console().print(table)
    if check and any(st.in_all and st.name in stale for st in stages.STAGES):
        raise typer.Exit(1)


@app.command("make-sample")
def make_sample(
    fraction: Annotated[float, typer.Option(help="Share of data lines to keep.")] = 0.01,
    out: Annotated[Path, typer.Option(help="Output CSV (same raw format as the input).")] = Path(
        "data/raw/thor_sample_1pct.csv"
    ),
) -> None:
    """Write a random line sample of the raw CSV (header kept, bytes untouched)."""
    cfg = _cfg()
    rng = random.Random(cfg.seed)
    src = cfg.paths.raw_csv
    total = src.stat().st_size
    kept = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fin, open(out, "wb") as fout, progress() as prog:
        task = prog.add_task("sampling raw CSV (MB)", total=round(total / 1e6))
        fout.write(fin.readline())
        read = 0
        for i, line in enumerate(fin):
            read += len(line)
            if i % 250_000 == 0:
                prog.update(task, completed=round(read / 1e6))
            if rng.random() < fraction:
                fout.write(line)
                kept += 1
        prog.update(task, completed=round(total / 1e6))
    logger.info(f"wrote {kept:,} lines to {out}")


if __name__ == "__main__":
    app()
