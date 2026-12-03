"""thor card: datasheet, Hugging Face dataset card and Croissant metadata."""

from __future__ import annotations

import itertools
import json
import re
import sys
import tomllib
from pathlib import Path, PurePath, PurePosixPath

import polars as pl
import pytest
import yaml
from conftest import make_cfg

import thor_synth
from thor_synth import card as C
from thor_synth.config import Settings
from thor_synth.fill import FLAG_DTYPES
from thor_synth.io import ID_COL


def test_every_fill_flag_is_documented() -> None:
    assert set(C.FLAG_DOCS) == set(FLAG_DTYPES)


def test_package_version_comes_from_pyproject() -> None:
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert thor_synth.__version__ == project["version"]


def test_field_rows_keep_three_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(C.COLUMN_DOCS, "PIPED", "one | two | three")
    schema = {name: pl.String for name in [*C.FLAG_DOCS, "PIPED", "SOME_SOURCE_COLUMN"]}
    for row in C.field_rows(schema):
        cells = re.split(r"(?<!\\)\|", row)
        assert len(cells) == 5, row  # empty edges plus column, type, description
    assert C.md_cell("a | b") == r"a \| b"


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


@pytest.fixture(scope="module")
def carded(ingested: Settings, tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, dict]:
    cfg = make_cfg(tmp_path_factory.mktemp("card"))
    n_real, n_imp = make_filled(ingested, cfg)
    res = C.run(cfg, force=True)
    assert res is not None
    return cfg, {"real": n_real, "impute": n_imp, "res": res}


def test_outputs_and_counts(carded: tuple[Settings, dict]) -> None:
    cfg, info = carded
    for path in C.outputs(cfg):
        assert path.exists(), path
        assert "Users" not in path.read_text(encoding="utf-8")  # no local paths
    f = info["res"]["facts"]
    assert f["real_rows"] == info["real"]
    assert f["synthetic"] == {"impute": info["impute"]}
    sheet = (cfg.paths.docs_dir / "datasheet.md").read_text(encoding="utf-8")
    assert f"{info['real']:,} original records" in sheet
    assert "unexploded-ordnance" in sheet
    assert "| `is_synthetic` | Boolean |" in sheet
    assert C.run(cfg) is None  # up to date


def test_dataset_card_has_a_valid_yaml_header(carded: tuple[Settings, dict]) -> None:
    cfg, info = carded
    text = (cfg.paths.docs_dir / "dataset_card.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    header = yaml.safe_load(text.split("---\n")[1])
    assert header["license"] == "other"
    assert header["configs"][0]["data_files"][0]["path"] == "thor_filled/**/*.parquet"
    assert f"| synthetic, `impute` | {info['impute']:,} |" in text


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


@pytest.mark.usefixtures("posix_paths_for_mlcroissant")
def test_croissant_validates_and_reads_records(carded: tuple[Settings, dict]) -> None:
    import mlcroissant as mlc

    cfg, info = carded
    path = info["res"]["croissant"]
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert meta["conformsTo"].startswith("http://mlcommons.org/croissant/")
    fields = {f["name"] for f in meta["recordSet"][0]["field"]}
    assert {ID_COL, "is_synthetic", "fill_mode", cfg.ingest.lat_column} <= fields
    assert "year" not in fields  # partition keys live in the paths
    assert any("UXO" in x for x in meta["rai:dataLimitations"])
    # the data version and the version of the code that built it, each named as such
    assert meta["version"] == cfg.card.version
    assert f"Dataset version {cfg.card.version}" in meta["citeAs"]
    assert f"built with thor-vietnam-synth {thor_synth.__version__}" in meta["citeAs"]
    ds = mlc.Dataset(jsonld=str(path))
    rows = list(itertools.islice(ds.records("records"), 3))
    assert len(rows) == 3
    assert any(k.endswith(ID_COL) for k in rows[0])
    # the docs copy is identical
    assert (cfg.paths.docs_dir / "croissant.json").read_text(encoding="utf-8") == path.read_text(
        encoding="utf-8"
    )
