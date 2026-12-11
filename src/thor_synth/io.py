"""Shared I/O helpers: logging, partitioned readers, sampling, stage markers, tables."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from loguru import logger
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from thor_synth import stages
from thor_synth.config import REPO_ROOT, Settings

console = Console(stderr=True)

HIVE_SCHEMA = {"year": pl.Int16, "month": pl.Int8}
ID_COL = "RECORD_ID"
SYNTH_FLAG_COLS = ["is_synthetic", "fill_mode", "filled_columns", "source_record_id"]


# --------------------------------------------------------------------------- logging
def setup_logging(cfg: Settings | None = None, level: str = "INFO") -> None:
    """Route loguru through the shared rich console (so progress bars stay intact)."""
    logger.remove()
    logger.add(
        lambda m: console.print(m, end="", markup=False, highlight=False, soft_wrap=True),
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}",
        colorize=False,
    )
    if cfg is not None:
        cfg.paths.log_dir.mkdir(parents=True, exist_ok=True)
        logger.add(cfg.paths.log_dir / "thor.log", level="DEBUG", rotation="20 MB", enqueue=False)


def progress() -> Progress:
    return Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )


@contextmanager
def timed(label: str) -> Iterator[dict[str, float]]:
    out: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - t0
        logger.info(f"{label}: {out['seconds']:.1f}s")


# --------------------------------------------------------------------------- stage markers
MARKER_SCHEMA = 2  # bump when the marker's meaning changes: older markers then count as stale


def _marker(cfg: Settings, stage: str) -> Path:
    return cfg.paths.stages_dir / f"{stage}.json"


def read_marker(cfg: Settings, stage: str) -> dict[str, Any]:
    """The marker of the stage's last run ({} if it never ran or the file is unreadable)."""
    path = _marker(cfg, stage)
    if not path.exists():
        return {}
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def fingerprint(cfg: Settings, stage: str) -> dict[str, Any]:
    """Everything the stage's outputs depend on, as recorded in its marker.

    * ``config_hash``: the stage's config sections and the seed;
    * ``files``: the YAML tables it reads (content hash) and its large or optional input
      files (name and size);
    * ``inputs``: the run id of each upstream stage (None: that stage has no marker).
    """
    spec = stages.get(stage)
    files: dict[str, str | None] = {}
    for attr in spec.files:
        path = Path(getattr(cfg.paths, attr))
        files[attr] = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else None
    for attr in spec.sized:
        path = Path(getattr(cfg.paths, attr))
        files[attr] = f"{path.name}:{path.stat().st_size}" if path.exists() else None
    return {
        "config_hash": cfg.section_hash(*spec.sections),
        "files": files,
        "inputs": {up: read_marker(cfg, up).get("run_id") for up in spec.upstream},
    }


def stage_state(cfg: Settings, stage: str, outputs: Iterable[Path] | None = None) -> str | None:
    """None when the stage's outputs are current, else the reason they are not.

    ``outputs`` defaults to the paths recorded by the stage's last run.
    """
    meta = read_marker(cfg, stage)
    if not meta:
        return "never run"
    if meta.get("schema") != MARKER_SCHEMA:
        return "its marker was written by an older version of the pipeline"
    if not meta.get("complete", False):
        return "its last run covered only part of the stage"
    paths = [Path(p) for p in (meta.get("outputs", []) if outputs is None else outputs)]
    missing = [p for p in paths if not p.exists()]
    if missing:
        return f"outputs missing ({missing[0].name} ...)"
    now = fingerprint(cfg, stage)
    if meta.get("config_hash") != now["config_hash"]:
        return f"config changed ({', '.join(stages.get(stage).sections)} or the seed)"
    then_files = meta.get("files", {})
    for name, value in now["files"].items():
        if then_files.get(name) != value:
            return f"{name} changed"
    then_inputs = meta.get("inputs", {})
    for up, run_id in now["inputs"].items():
        if then_inputs.get(up) != run_id:
            return f"`{stages.get(up).command}` was rebuilt since"
    return None


def stage_done(cfg: Settings, stage: str, outputs: Iterable[Path], force: bool) -> bool:
    """Return True (and log) if the stage can be skipped.

    A stage is skipped only when its last run was complete, every output still exists, and
    nothing it depends on changed since: its config, the YAML tables it reads, or an upstream
    stage (see :func:`stage_state`). ``force`` always rebuilds.
    """
    if force:
        return False
    reason = stage_state(cfg, stage, outputs)
    if reason is None:
        finished = read_marker(cfg, stage).get("finished")
        logger.info(f"[{stage}] up to date (finished {finished}); skipping. Use --force.")
        return True
    if reason != "never run":
        logger.info(f"[{stage}] re-running: {reason}")
    return False


def mark_stage(
    cfg: Settings,
    stage: str,
    outputs: Iterable[Path] = (),
    complete: bool = True,
    run_id: str | None = None,
    **extra: Any,
) -> str:
    """Record a finished run and return its run id.

    ``complete=False`` marks a run that built only part of the stage (``thor fill --mode``):
    the next run rebuilds it. Pass the previous ``run_id`` when the stage's data products are
    unchanged and only its report was redone, so that downstream stages stay current.
    """
    marker = _marker(cfg, stage)
    marker.parent.mkdir(parents=True, exist_ok=True)
    run_id = run_id or uuid.uuid4().hex[:12]
    meta = {
        "schema": MARKER_SCHEMA,
        "stage": stage,
        "run_id": run_id,
        "finished": dt.datetime.now().isoformat(timespec="seconds"),
        "complete": bool(complete),
        "sections": list(stages.get(stage).sections),
        **fingerprint(cfg, stage),
        "outputs": [str(p) for p in outputs],
        **extra,
    }
    marker.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return run_id


# --------------------------------------------------------------------------- readers
def require(path: Path, hint: str) -> None:
    if not Path(path).exists():
        logger.error(f"Missing input {path}. {hint}")
        sys.exit(2)


def scan_thor(cfg: Settings) -> pl.LazyFrame:
    """Lazy view over the Hive-partitioned processed store (``year=YYYY/month=MM``)."""
    require(cfg.paths.thor_dir, "Run `thor ingest` first.")
    return pl.scan_parquet(
        cfg.paths.thor_dir,
        hive_partitioning=True,
        hive_schema=HIVE_SCHEMA,
    )


def list_partitions(root: Path) -> list[tuple[int, int, Path]]:
    """Return ``(year, month, directory)`` for every Hive partition under ``root``."""
    parts = []
    for ydir in sorted(Path(root).glob("year=*")):
        for mdir in sorted(ydir.glob("month=*")):
            parts.append((int(ydir.name.split("=")[1]), int(mdir.name.split("=")[1]), mdir))
    return parts


def scan_partition(pdir: Path, year: int, month: int) -> pl.LazyFrame:
    return pl.scan_parquet(pdir / "*.parquet").with_columns(
        pl.lit(year, pl.Int16).alias("year"), pl.lit(month, pl.Int8).alias("month")
    )


def scan_filled(cfg: Settings) -> pl.LazyFrame:
    require(cfg.paths.filled_dir, "Run `thor fill` first.")
    return pl.scan_parquet(cfg.paths.filled_dir, hive_partitioning=True, hive_schema=HIVE_SCHEMA)


def with_duplicate_flags(
    lf: pl.LazyFrame, cfg: Settings, rules: Sequence[str] | None = None
) -> pl.LazyFrame:
    """Add one ``dup_<rule>`` boolean per duplicate rule flagged by ``thor quality``.

    The flag is True for every later copy in a duplicate group and False for the first record
    of the group (the one to keep) and for records outside any group. The store itself is never
    modified: the flags live in ``data/processed/quality/duplicates.parquet``.
    """
    path = cfg.paths.quality_dir / "duplicates.parquet"
    require(path, "Run `thor quality` first.")
    names = list(rules) if rules is not None else [r.name for r in cfg.quality.duplicates]
    copies = pl.scan_parquet(path).filter(pl.col("rank") > 1).select("rule", ID_COL)
    out = lf
    for name in names:
        col = f"dup_{name}"
        ids = copies.filter(pl.col("rule") == name).select(ID_COL, pl.lit(True).alias(col))
        out = out.join(ids, on=ID_COL, how="left").with_columns(pl.col(col).fill_null(False))
    return out


View = Literal["real", "augmented", "synthetic", "all"]


def view(lf: pl.LazyFrame, kind: View) -> pl.LazyFrame:
    """Select a consistent subset of the filled store.

    * ``real``      - original records only (``is_synthetic == False``)
    * ``augmented`` - best-estimate dataset: originals that were *not* superseded by an
      imputed copy, plus imputed copies and temporal-gap records (rebalancing rows excluded,
      they only exist for the ML demo). No record is counted twice.
    * ``synthetic`` - every synthetic row
    * ``all``       - everything (only for audits; double counts imputed records)
    """
    if kind == "real":
        return lf.filter(~pl.col("is_synthetic"))
    if kind == "synthetic":
        return lf.filter(pl.col("is_synthetic"))
    if kind == "augmented":
        return lf.filter(
            (~pl.col("is_synthetic") & ~pl.col("has_imputed_version"))
            | (pl.col("is_synthetic") & pl.col("fill_mode").is_in(["impute", "temporal_gap"]))
        )
    return lf


def stratified_sample(
    cfg: Settings,
    n: int,
    columns: Sequence[str] | None = None,
    where: pl.Expr | None = None,
    seed: int | None = None,
    root: Path | None = None,
) -> pl.DataFrame:
    """Proportional stratified sample, drawn partition by partition (bounded memory).

    Each (year, month) partition contributes ``round(n * rows_p / rows_total)`` rows, so
    the temporal distribution of the full data is preserved and at most one partition is
    held in memory at a time.
    """
    seed = cfg.seed if seed is None else seed
    root = root or cfg.paths.thor_dir
    parts = list_partitions(root)
    if not parts:
        raise FileNotFoundError(f"no partitions under {root}")
    cols = list(columns) if columns else None

    def _lf(pdir: Path, y: int, m: int) -> pl.LazyFrame:
        lf = scan_partition(pdir, y, m)
        if where is not None:
            lf = lf.filter(where)
        return lf

    counts = []
    for pdir, y, m in ((p, y, m) for y, m, p in parts):
        counts.append(_lf(pdir, y, m).select(pl.len()).collect().item())
    total = int(sum(counts))
    if total == 0:
        return pl.DataFrame()
    frac = min(1.0, n / total)
    rng = np.random.default_rng(seed)
    out = []
    with progress() as prog:
        task = prog.add_task("sampling partitions", total=len(parts))
        for (y, m, pdir), cnt in zip(parts, counts, strict=True):
            prog.advance(task)
            k = round(cnt * frac)
            if k == 0:
                continue
            lf = _lf(pdir, y, m)
            if cols:
                lf = lf.select([c for c in cols if c in lf.collect_schema().names()])
            df = lf.collect()
            if k < df.height:
                df = df.sample(n=k, seed=int(rng.integers(0, 2**31 - 1)))
            out.append(df)
    res = pl.concat(out, how="diagonal_relaxed")
    logger.info(f"stratified sample: {res.height:,} of {total:,} rows ({frac:.2%})")
    return res


# --------------------------------------------------------------------------- writers
def write_table(df: pl.DataFrame, path: Path, float_precision: int = 4) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path, float_precision=float_precision)
    logger.debug(f"wrote {path} ({df.height} rows)")
    return path


def write_json(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(portable(obj), indent=2, default=_json_default))
    return path


def portable(o: Any) -> Any:
    """Store paths inside the repository relative to it (recursively).

    Tables and summaries are committed, so they must not carry the absolute location of the
    local checkout (which usually contains the user name).
    """
    if isinstance(o, dict):
        return {k: portable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [portable(v) for v in o]
    if isinstance(o, (str, Path)) and Path(o).is_absolute():
        try:
            return Path(o).resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:  # outside the repository: keep as given
            return str(o)
    return o


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (dt.date, dt.datetime, Path)):
        return str(o)
    raise TypeError(type(o))


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def rel(path: Path, start: Path) -> str:
    """Relative POSIX path for markdown links (relative inputs are repo-relative)."""
    import os

    path = path if path.is_absolute() else REPO_ROOT / path
    return Path(os.path.relpath(path, start)).as_posix()
