"""Publish the filled store as a Hugging Face dataset (``thor release``).

``thor release`` repacks ``data/processed/thor_filled/`` into one Parquet file per year
(``year`` and ``month`` stored as columns, rows sorted by date and record id) under
``data/processed/release/<card.name>/``. It adds one column for readers,
``coord_precision_m``: the accuracy the recorded coordinate format allows. It writes the
dataset card (``README.md``), the datasheet and the Croissant metadata for that layout, and
checks the result:

* the row counts per subset (original, each fill mode) match the filled store;
* ``year`` and ``month`` agree with the mission date on every row;
* no document contains a local path, and the card's licence is the configured one.

``--push`` uploads the folder to a Hugging Face dataset repository. A new repository is
created private (``release.private``) unless ``--public`` is given. An existing repository
keeps its visibility, and a push into a public one is refused unless ``--public`` is given.

Only the filled store is published: no PRIO-GRID, H3, map or country-boundary data.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from loguru import logger

from thor_synth import __version__
from thor_synth import card as C
from thor_synth.config import Settings
from thor_synth.geo import ORIG_FORMAT_COL, PRECISION_COL, coord_precision_expr
from thor_synth.io import ID_COL, mark_stage, read_marker, require, stage_state

STAGE = "release"
LOCAL_PATH = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]|/Users/|/home/")
DOCS = ("README.md", "datasheet.md", "croissant.json")


def release_dir(cfg: Settings) -> Path:
    return cfg.paths.processed_dir / "release" / cfg.card.name


def resolve_repo_id(cfg: Settings, repo_id: str | None = None, api: Any = None) -> str:
    """The target dataset id: the argument, the config, or <logged-in user>/<card.name>."""
    repo_id = repo_id or cfg.release.repo_id
    if repo_id:
        return repo_id
    if api is None:
        from huggingface_hub import HfApi, get_token

        if get_token() is None:
            raise RuntimeError(
                "No dataset id: set release.repo_id ('owner/name'), pass --repo-id, or log in "
                "with `uv run hf auth login` to use <your user>/" + cfg.card.name
            )
        api = HfApi()
    return f"{api.whoami()['name']}/{cfg.card.name}"


# --------------------------------------------------------------------------- build
def precision_column(cfg: Settings, names: list[str]) -> list[pl.Expr]:
    """``coord_precision_m`` for the released files (nothing if the store has no format column).

    The accuracy the recorded format allows, for coordinates that were recorded: null where
    the coordinate is missing or came from the generator.
    """
    lat, lon = cfg.ingest.lat_column, cfg.ingest.lon_column
    if any(c not in names for c in (ORIG_FORMAT_COL, lat, lon, "filled_columns")):
        return []
    recorded = (
        pl.col(lat).is_not_null()
        & pl.col(lon).is_not_null()
        & ~pl.col("filled_columns").fill_null("").str.contains(lat, literal=True)
    )
    precision = coord_precision_expr(pl.col(ORIG_FORMAT_COL).cast(pl.String))
    return [pl.when(recorded).then(precision).otherwise(None).alias(PRECISION_COL)]


def write_data(cfg: Settings, out: Path) -> dict[str, Any]:
    """One zstd Parquet file per year, with year and month as columns."""
    src = cfg.paths.filled_dir
    require(src, "Run `thor fill` first.")
    date = cfg.ingest.date_column
    lf = pl.scan_parquet(src / "**" / "*.parquet", hive_partitioning=True)
    stored = [c for c in lf.collect_schema().names() if c not in ("year", "month")]
    lf = lf.select(
        *stored,
        *precision_column(cfg, stored),
        pl.col("year").cast(pl.Int16),
        pl.col("month").cast(pl.Int8),
    )  # same column order in every file
    years = sorted(lf.select(pl.col("year").unique()).collect()["year"].to_list())
    data = out / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    rows = 0
    for y in years:
        df = lf.filter(pl.col("year") == y).sort(date, ID_COL, nulls_last=True).collect()
        df.write_parquet(
            data / f"thor_filled-{y}.parquet",
            compression="zstd",
            row_group_size=cfg.release.row_group_size,
            statistics=True,
        )
        rows += df.height
    size = sum(p.stat().st_size for p in data.glob("*.parquet"))
    logger.info(f"release: {rows:,} rows in {len(years)} yearly files, {size / 1e6:.0f} MB")
    return {"years": years, "rows": rows, "size_mb": round(size / 1e6, 1)}


def write_docs(cfg: Settings, out: Path, repo_id: str) -> dict[str, Any]:
    files = sorted((out / "data").glob("*.parquet"))
    schema = dict(pl.read_parquet_schema(files[0]))
    f = C.facts(cfg)
    layout = C.release_layout(repo_id)
    texts = {
        "README.md": C.dataset_card(cfg, f, schema, layout),
        "datasheet.md": C.datasheet(cfg, f, schema, layout),
        "croissant.json": json.dumps(C.croissant(cfg, schema, f, layout), indent=2, default=str),
    }
    for name, text in texts.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    C.validate_croissant(out / "croissant.json")
    return f


def counts(lf: pl.LazyFrame) -> dict[str, int]:
    """Rows per subset: 'original' and each fill mode."""
    df = (
        lf.select(
            pl.when(pl.col("is_synthetic"))
            .then(pl.col("fill_mode"))
            .otherwise(pl.lit("original"))
            .alias("subset")
        )
        .group_by("subset")
        .len()
        .collect()
    )
    return {r["subset"]: r["len"] for r in df.to_dicts()}


def verify(cfg: Settings, out: Path) -> dict[str, Any]:
    """Raise if the release does not match the filled store or its documents are not clean."""
    problems = []
    rel = pl.scan_parquet(out / "data" / "*.parquet")
    store = pl.scan_parquet(cfg.paths.filled_dir / "**" / "*.parquet", hive_partitioning=True)
    got, want = counts(rel), counts(store)
    if got != want:
        problems.append(f"row counts differ from the filled store: {got} != {want}")
    d = pl.col(cfg.ingest.date_column)
    bad = (
        rel.filter(
            d.is_not_null() & ((d.dt.year() != pl.col("year")) | (d.dt.month() != pl.col("month")))
        )
        .select(pl.len())
        .collect()
        .item()
    )
    if bad:
        problems.append(f"{bad:,} rows whose year/month disagree with {cfg.ingest.date_column}")
    for name in DOCS:
        text = (out / name).read_text(encoding="utf-8")
        if LOCAL_PATH.search(text):
            problems.append(f"{name} contains a local path")
    header = yaml.safe_load((out / "README.md").read_text(encoding="utf-8").split("---\n")[1])
    if header.get("license") != cfg.card.license:
        problems.append(f"README.md licence {header.get('license')!r} != {cfg.card.license!r}")
    if problems:
        raise RuntimeError("release check failed: " + "; ".join(problems))
    return {"subsets": got, "rows": sum(got.values())}


def outputs(cfg: Settings) -> list[Path]:
    return [release_dir(cfg) / n for n in (*DOCS, "release_summary.json")]


def built_for(cfg: Settings) -> str | None:
    """The dataset id the current release folder was built for (None: not built, or stale).

    Stale means the filled store, the card settings or the release settings changed since.
    """
    if stage_state(cfg, STAGE, outputs(cfg)) is not None:
        return None
    return read_marker(cfg, STAGE).get("repo_id")


def build(cfg: Settings, repo_id: str) -> dict[str, Any]:
    if cfg.card.store != "filled":
        raise RuntimeError("thor release publishes the filled store; set card.store: filled")
    fill = read_marker(cfg, "fill")
    if fill and not fill.get("complete", True):
        raise RuntimeError(
            f"the filled store holds only the modes {fill.get('modes')}: run `thor fill` "
            "without --mode before releasing it"
        )
    out = release_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    data = write_data(cfg, out)
    write_docs(cfg, out, repo_id)
    check = verify(cfg, out)
    summary = {
        "repo_id": repo_id,
        "version": cfg.card.version,
        "code": __version__,
        **data,
        **check,
    }
    (out / "release_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    mark_stage(cfg, STAGE, outputs(cfg), repo_id=repo_id)
    logger.info(f"release: {out} checked ({check['rows']:,} rows) for {repo_id}")
    return summary


# --------------------------------------------------------------------------- push
def push(cfg: Settings, repo_id: str, public: bool = False, api: Any = None) -> str:
    """Upload the release folder; create the repository private unless ``public``."""
    if api is None:
        from huggingface_hub import HfApi, get_token

        if get_token() is None:
            raise RuntimeError("Not logged in to Hugging Face: run `uv run hf auth login` first.")
        api = HfApi()
    from huggingface_hub.errors import RepositoryNotFoundError

    private = cfg.release.private and not public
    try:
        info = api.repo_info(repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        info = None
    if info is None:
        api.create_repo(repo_id, repo_type="dataset", private=private)
        logger.info(f"release: created {'private' if private else 'public'} dataset {repo_id}")
    elif not info.private and not public:
        raise RuntimeError(
            f"{repo_id} exists and is public; pass --public to upload to a public repository"
        )
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=release_dir(cfg),
        allow_patterns=["README.md", "datasheet.md", "croissant.json", "data/*.parquet"],
        delete_patterns=["data/*.parquet"],  # drop files of an earlier layout or year range
        commit_message=f"Dataset {cfg.card.version} (thor-vietnam-synth {__version__})",
    )
    url = f"https://huggingface.co/datasets/{repo_id}"
    logger.info(f"release: uploaded to {url}")
    return url


def run(
    cfg: Settings,
    force: bool = False,
    push_to_hub: bool = False,
    public: bool = False,
    repo_id: str | None = None,
    api: Any = None,
) -> dict[str, Any]:
    repo = resolve_repo_id(cfg, repo_id, api)
    if force or built_for(cfg) != repo:
        summary = build(cfg, repo)
    else:
        logger.info(f"[{STAGE}] up to date for {repo}; skipping the build. Use --force.")
        summary = json.loads((release_dir(cfg) / "release_summary.json").read_text())
    if push_to_hub:
        summary["url"] = push(cfg, repo, public=public, api=api)
    return summary
