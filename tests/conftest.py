from __future__ import annotations

import sys
from pathlib import Path, PurePath, PurePosixPath

import polars as pl
import pytest

from thor_synth.config import REPO_ROOT, Settings, load_config
from thor_synth.io import ID_COL, setup_logging

FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "thor_fixture.csv"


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


def make_filled(src: Settings, cfg: Settings, n_impute: int = 7) -> tuple[int, int]:
    """A small filled store: the fixture records plus a few flagged imputed copies."""
    real = pl.scan_parquet(src.paths.thor_dir, hive_partitioning=True).collect()
    flags = [
        pl.lit(False).alias("is_synthetic"),
        pl.lit(None, pl.String).alias("fill_mode"),
        pl.lit(None, pl.String).alias("filled_columns"),
        pl.lit(None, pl.Int64).alias("source_record_id"),
        pl.lit(False).alias("has_imputed_version"),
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
