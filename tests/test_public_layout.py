"""The 47-column public release: the layout a new user can still download.

The pipeline was built on the 85-column data.mil export. These tests write the same fake rows
in the public layout and run the stages that read the most columns, so "another export of
THOR works" is tested and not only claimed.
"""

from __future__ import annotations

import json

import polars as pl
import pytest
from conftest import FIXTURE_CSV, fixture_generator, make_cfg
from test_synth_fill import FakeGenerator

from thor_synth import describe, fill, ingest, ml, quality, synth
from thor_synth.config import Settings
from thor_synth.io import ID_COL, scan_filled, scan_thor, view


@pytest.fixture(scope="module")
def public(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("public")
    csv = fixture_generator().write_public(root / "thor_public.csv")
    cfg = make_cfg(root, f"paths.raw_csv={csv.as_posix()}")
    ingest.run(cfg, force=True)
    return cfg


def test_the_committed_fixture_is_what_the_generator_writes() -> None:
    g = fixture_generator()
    body = "\r\n".join(g.make_rows()) + "\r\n"
    assert ("\ufeff" + g.HEADER + "\r\n" + body).encode("utf-8") == FIXTURE_CSV.read_bytes()
    assert len(g.COLS) == 85 and len(g.PUBLIC_COLS) == 47


def test_ingest_reads_the_public_layout(public: Settings, ingested: Settings) -> None:
    g = fixture_generator()
    ic = public.ingest
    df = scan_thor(public).collect().sort(ID_COL)
    ref = scan_thor(ingested).collect().sort(ID_COL)
    assert set(g.PUBLIC_COLS) <= set(df.columns)
    # the same rows survive, with the same dates: all three date spellings were parsed
    assert df.height == ref.height
    assert df[ic.date_column].equals(ref[ic.date_column])
    assert df["is_valid_coord"].equals(ref["is_valid_coord"])
    assert df["campaign_phase"].equals(ref["campaign_phase"])
    # the class column this layout ships is kept as it is, not derived again
    assert set(df["WEAPONTYPECLASS"].drop_nulls().unique()) <= set(g.PUBLIC_CLASSES.values())
    assert df["WEAPONTYPECLASS"].null_count() < df.height


def test_the_stages_run_on_the_public_layout(public: Settings) -> None:
    p = public.paths
    suite = quality.run(public, force=True)
    statuses = {c.id: c.status for c in suite.checks}
    assert "skipped" in statuses.values()  # checks on columns this layout lacks
    assert (p.reports_dir / "data_quality.md").exists()

    describe.run(public, force=True)
    assert (p.reports_dir / "descriptive.md").exists()

    ml.run(public, force=True)
    metrics = json.loads((p.tables_dir / "ml_metrics.json").read_text())
    assert 0.0 <= metrics["time_split_test"]["macro_f1"] <= 1.0

    synth.make_split(public)
    fill.run(public, force=True, generator=FakeGenerator(public), quiet=True)
    filled = scan_filled(public)
    n_real = scan_thor(public).select(pl.len()).collect().item()
    assert view(filled, "real").select(pl.len()).collect().item() == n_real
    modes = set(view(filled, "synthetic").select("fill_mode").unique().collect()["fill_mode"])
    assert {"impute", "temporal_gap"} <= modes
