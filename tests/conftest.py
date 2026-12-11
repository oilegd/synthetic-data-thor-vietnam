from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path, PurePath, PurePosixPath

import polars as pl
import pytest

from thor_synth.config import REPO_ROOT, Settings, load_config
from thor_synth.io import ID_COL, setup_logging

FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "thor_fixture.csv"


def fixture_generator():  # type: ignore[no-untyped-def]
    """tests/fixtures/make_fixture.py as a module (the folder is not a package)."""
    spec = importlib.util.spec_from_file_location(
        "make_fixture", FIXTURE_CSV.with_name("make_fixture.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_cfg(root: Path, *extra: str) -> Settings:
    r = root.as_posix()
    return load_config(
        [REPO_ROOT / "config" / "fixture.yaml"],
        overrides=[
            f"paths.raw_csv={FIXTURE_CSV.as_posix()}",
            f"paths.interim_dir={r}/interim",
            f"paths.processed_dir={r}/processed",
            f"paths.reports_dir={r}/reports",
            f"paths.docs_dir={r}/docs",
            f"paths.log_dir={r}/logs",
            f"synth.local_dir={r}/mostlyai",
            *extra,
        ],
    )


@pytest.fixture(scope="session")
def cfg(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    setup_logging(None, "WARNING")
    return make_cfg(tmp_path_factory.mktemp("thor"))


@pytest.fixture(scope="session")
def ingested(cfg: Settings) -> Settings:
    from thor_synth import ingest

    ingest.run(cfg, force=True)
    return cfg


@pytest.fixture(scope="session")
def trained(ingested: Settings) -> Settings:
    """The shared store with the classifier of `thor ml`, trained once for the whole session."""
    from thor_synth import ml

    ml.run(ingested)
    return ingested


def make_filled(src: Settings, cfg: Settings, n_impute: int = 7) -> tuple[int, int]:
    """A small filled store: the fixture records plus a few flagged imputed copies."""
    real = pl.scan_parquet(src.paths.thor_dir, hive_partitioning=True).collect()
    flags = [
        pl.lit(False).alias("is_synthetic"),
        pl.lit(None, pl.String).alias("fill_mode"),
        pl.lit(None, pl.String).alias("filled_columns"),
        pl.lit(None, pl.Int64).alias("source_record_id"),
        pl.lit(False).alias("has_imputed_version"),
        pl.lit(None, pl.Int16).alias("impute_draws"),
        pl.lit(None, pl.Float32).alias("impute_agreement"),
        pl.lit(None, pl.Float32).alias("impute_spread_km"),
    ]
    orig = real.with_columns(flags)
    copies = (
        real.head(n_impute)
        .with_columns(
            pl.lit(True).alias("is_synthetic"),
            pl.lit("impute").alias("fill_mode"),
            pl.lit("WEAPONTYPECLASS").alias("filled_columns"),
            pl.col(ID_COL).alias("source_record_id"),
            pl.lit(False).alias("has_imputed_version"),
            pl.lit(10, pl.Int16).alias("impute_draws"),
            pl.lit(0.5, pl.Float32).alias("impute_agreement"),
            pl.lit(None, pl.Float32).alias("impute_spread_km"),
        )
        .with_columns((pl.col(ID_COL) + 10_000_000).alias(ID_COL))
    )
    df = pl.concat([orig, copies], how="vertical_relaxed")
    # as `thor fill` writes it: Hive paths year=/month=MM, keys not stored in the files
    for (y, m), part in df.partition_by(["year", "month"], as_dict=True).items():
        out = cfg.paths.filled_dir / f"year={y}" / f"month={int(m):02d}"
        out.mkdir(parents=True, exist_ok=True)
        part.drop("year", "month").write_parquet(out / "00000000.parquet")
    return real.height, n_impute


def fake_boundaries(path: Path) -> Path:
    """Rectangles standing in for the real countries (the tests need no download)."""

    def box(x0: float, y0: float, x1: float, y1: float) -> dict:
        ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
        return {"type": "Polygon", "coordinates": [ring]}

    shapes = {
        "Vietnam": box(105, 8, 110, 23),
        "Laos": box(100, 14, 105, 23),
        "Cambodia": box(102, 9, 105, 14),
        "Thailand": box(96, 6, 100, 20),
        "China": box(97, 23, 112, 25),
    }
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"NAME": k}, "geometry": g} for k, g in shapes.items()
        ],
    }
    path.write_text(json.dumps(fc))
    return path


@pytest.fixture
def posix_paths_for_mlcroissant(monkeypatch: pytest.MonkeyPatch) -> None:
    """mlcroissant 1.1.1 matches FileSet globs against Windows paths (backslashes and a
    leading separator), so no local file ever matches there. Normalise them on Windows only;
    the metadata itself uses '/' as the format requires."""
    if sys.platform != "win32":
        return
    from mlcroissant._src.operation_graph.operations import filter as mlc_filter

    orig = mlc_filter.match_path

    def match_path(patterns, path):  # type: ignore[no-untyped-def]
        return orig(patterns, PurePosixPath(PurePath(path).as_posix().lstrip("/")))

    monkeypatch.setattr(mlc_filter, "match_path", match_path)
