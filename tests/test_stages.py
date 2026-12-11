"""Stage registry and markers: a stage is skipped only while nothing it depends on changed."""

from __future__ import annotations

import json
import shutil
from importlib import import_module
from pathlib import Path

import polars as pl
import pytest
from conftest import make_cfg
from test_synth_fill import FakeGenerator
from typer.testing import CliRunner

from thor_synth import stages
from thor_synth.config import PathsCfg, Settings
from thor_synth.io import mark_stage, read_marker, stage_done, stage_state


def _done(cfg: Settings, stage: str, out: Path) -> bool:
    return stage_done(cfg, stage, [out], force=False)


@pytest.fixture
def out(tmp_path: Path) -> Path:
    path = tmp_path / "output.txt"
    path.write_text("x", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- registry
def test_registry_order_sections_and_modules(cfg: Settings) -> None:
    seen: set[str] = set()
    for st in stages.STAGES:
        assert set(st.upstream) <= seen, f"{st.name} runs before one of {st.upstream}"
        seen.add(st.name)
        cfg.section_hash(*st.sections)  # every section or dotted key exists
        for attr in (*st.files, *st.sized):
            assert attr in PathsCfg.model_fields, f"{st.name}: no paths.{attr}"
        assert st.name == import_module(st.module).STAGE
    assert stages.get("synth-missions").name == "missions"
    assert stages.get("describe_augmented").upstream == ("fill",)
    with pytest.raises(KeyError):
        stages.get("nonsense")


def test_select_from_until_only() -> None:
    names = [s.command for s in stages.select()]
    assert names[0] == "ingest" and names[-1] == "card" and "release" not in names
    assert [s.command for s in stages.select("fill", "evaluate")] == ["fill", "evaluate"]
    assert [s.command for s in stages.select(start="site")] == ["site", "card"]
    assert [s.command for s in stages.select(only=["ml", "ingest"])] == ["ingest", "ml"]
    with pytest.raises(ValueError, match="comes after"):
        stages.select("card", "ingest")
    with pytest.raises(KeyError):
        stages.select(only=["release"])
    with pytest.raises(KeyError):
        stages.select(start="release")


# --------------------------------------------------------------------------- what makes a stage stale
def test_a_config_change_reruns_the_stage(tmp_path: Path, out: Path) -> None:
    cfg = make_cfg(tmp_path)
    assert not _done(cfg, "ml", out)  # never run
    mark_stage(cfg, "ml", [out])
    assert _done(cfg, "ml", out)
    changed = make_cfg(tmp_path, "ml.sample_size=123")
    assert not _done(changed, "ml", out)
    assert "config changed" in (stage_state(changed, "ml", [out]) or "")
    assert not _done(make_cfg(tmp_path, "seed=7"), "ml", out)  # the seed counts for every stage
    assert _done(make_cfg(tmp_path, "tda.max_points=7"), "ml", out)  # another stage's setting
    assert not stage_done(cfg, "ml", [out], force=True)


def test_settings_that_only_say_where_or_how_do_not_count(tmp_path: Path, out: Path) -> None:
    cfg = make_cfg(tmp_path / "a")
    for stage in ("quality", "synth", "site"):
        mark_stage(cfg, stage, [out])
    assert _done(make_cfg(tmp_path / "a", "quality.fail_on=error"), "quality", out)
    assert _done(make_cfg(tmp_path / "a", "site.port=9999"), "site", out)
    # another checkout: other absolute paths, same hashes
    other = make_cfg(tmp_path / "b")
    for st in stages.STAGES:
        assert cfg.section_hash(*st.sections) == other.section_hash(*st.sections), st.name


def test_a_changed_yaml_table_reruns_ingest(tmp_path: Path, out: Path) -> None:
    base = make_cfg(tmp_path)
    phases = tmp_path / "phases.yaml"
    shutil.copy(base.paths.phases_file, phases)
    cfg = make_cfg(tmp_path, f"paths.phases_file={phases.as_posix()}")
    mark_stage(cfg, "ingest", [out])
    assert _done(cfg, "ingest", out)
    phases.write_text(phases.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert stage_state(cfg, "ingest", [out]) == "phases_file changed"
    assert not _done(cfg, "ingest", out)


def test_an_optional_input_file_appearing_reruns_quality(tmp_path: Path, out: Path) -> None:
    glossary = tmp_path / "weapons.csv"
    cfg = make_cfg(tmp_path, f"paths.weapons_glossary={glossary.as_posix()}")
    mark_stage(cfg, "quality", [out])
    assert _done(cfg, "quality", out)
    glossary.write_text("WEAPONTYPE\nMK-82\n", encoding="utf-8")
    assert stage_state(cfg, "quality", [out]) == "weapons_glossary changed"


def test_an_upstream_rebuild_cascades(tmp_path: Path, out: Path) -> None:
    cfg = make_cfg(tmp_path)
    first = mark_stage(cfg, "ingest", [out])
    mark_stage(cfg, "ml", [out])
    assert _done(cfg, "ml", out)
    mark_stage(cfg, "ingest", [out])  # ingest ran again
    assert stage_state(cfg, "ml", [out]) == "`ingest` was rebuilt since"
    assert not _done(cfg, "ml", out)
    mark_stage(cfg, "ingest", [out], run_id=first)  # same data products as before
    assert _done(cfg, "ml", out)


def test_partial_runs_missing_outputs_and_old_markers_are_not_done(
    tmp_path: Path, out: Path
) -> None:
    cfg = make_cfg(tmp_path)
    mark_stage(cfg, "fill", [out], complete=False, modes=["impute"])
    assert "only part" in (stage_state(cfg, "fill", [out]) or "")
    assert not _done(cfg, "fill", out)
    mark_stage(cfg, "fill", [out])
    assert _done(cfg, "fill", out)
    assert stage_state(cfg, "fill") is None  # the outputs recorded in the marker
    out.unlink()
    assert "outputs missing" in (stage_state(cfg, "fill") or "")
    assert not _done(cfg, "fill", out)
    # a marker as the pipeline wrote it before stage tracking (no schema, no run id)
    out.write_text("x", encoding="utf-8")
    old = {
        "stage": "tda",
        "finished": "2026-12-04T10:00:00",
        "sections": ["tda"],
        "config_hash": "x",
    }
    (cfg.paths.stages_dir / "tda.json").write_text(json.dumps(old), encoding="utf-8")
    assert "older version" in (stage_state(cfg, "tda", [out]) or "")
    assert not _done(cfg, "tda", out)


# --------------------------------------------------------------------------- CLI
def _cli_args(cfg: Settings) -> list[str]:
    p = cfg.paths
    return [
        "-c", str(Path(__file__).parents[1] / "config" / "fixture.yaml"),
        "-s", f"paths.raw_csv={p.raw_csv.as_posix()}",
        "-s", f"paths.interim_dir={p.interim_dir.as_posix()}",
        "-s", f"paths.processed_dir={p.processed_dir.as_posix()}",
        "-s", f"paths.reports_dir={p.reports_dir.as_posix()}",
        "-s", f"paths.docs_dir={p.docs_dir.as_posix()}",
        "-s", f"paths.log_dir={p.log_dir.as_posix()}",
    ]  # fmt: skip


def test_status_and_all_selection_on_the_command_line(tmp_path: Path, out: Path) -> None:
    from thor_synth.cli import app

    cfg = make_cfg(tmp_path)
    mark_stage(cfg, "ingest", [out])
    mark_stage(cfg, "ml", [out])
    mark_stage(cfg, "synth", [out])
    mark_stage(cfg, "ingest", [out])  # rebuilt: ml is stale, and synth waits for ml
    runner = CliRunner()
    res = runner.invoke(app, [*_cli_args(cfg), "status"])
    assert res.exit_code == 0, res.output
    rows = {line.split()[0]: line for line in res.output.splitlines() if line.strip()}
    assert "up to date" in rows["ingest"]
    assert "`ingest` was rebuilt since" in rows["ml"]
    assert "stale" in rows["synth"]
    assert "never run" in rows["quality"] and "never run" in rows["release"]
    assert runner.invoke(app, [*_cli_args(cfg), "status", "--check"]).exit_code == 1
    assert runner.invoke(app, [*_cli_args(cfg), "all", "--from", "nonsense"]).exit_code != 0
    assert runner.invoke(app, [*_cli_args(cfg), "all", "--only", "release"]).exit_code != 0


# --------------------------------------------------------------------------- real stages
@pytest.fixture(scope="module")
def own(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """A store of its own: these tests leave partial and failed runs behind on purpose."""
    from thor_synth import ingest

    cfg = make_cfg(tmp_path_factory.mktemp("stages"))
    ingest.run(cfg, force=True)
    return cfg


def test_a_partial_fill_is_rebuilt_and_cannot_be_released(own: Settings) -> None:
    from thor_synth import fill, synth
    from thor_synth import release as R

    synth.make_split(own)
    gen = FakeGenerator(own)
    fill.run(own, modes=["impute"], generator=gen, quiet=True)
    marker = read_marker(own, "fill")
    assert marker["complete"] is False and marker["modes"] == ["impute"]
    assert "only part" in (stage_state(own, "fill", fill.outputs(own)) or "")
    with pytest.raises(RuntimeError, match="without --mode"):
        R.build(own, "someone/thor-test")
    calls = len(gen.calls)
    fill.run(own, generator=gen, quiet=True)  # not skipped: the store was partial
    assert len(gen.calls) > calls
    marker = read_marker(own, "fill")
    assert marker["complete"] is True and marker["modes"] == fill.enabled_modes(own)
    modes = set(
        pl.scan_parquet(own.paths.filled_dir / "**" / "*.parquet", hive_partitioning=True)
        .select(pl.col("fill_mode").drop_nulls().unique())
        .collect()["fill_mode"]
    )
    assert {"impute", "temporal_gap"} <= modes  # the fixture has no rare class to rebalance
    calls = len(gen.calls)
    fill.run(own, generator=gen, quiet=True)  # complete and unchanged: skipped
    assert len(gen.calls) == calls


def test_a_failed_evaluate_part_leaves_the_stage_unmarked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from thor_synth import evaluate as E

    cfg = make_cfg(tmp_path)
    monkeypatch.setattr(E, "enabled_parts", lambda cfg: ["integrity"])
    real = E.integrity  # with no filled store it reports "skipped", which is not a failure

    def broken(cfg: Settings) -> dict:
        raise ValueError("planted failure")

    monkeypatch.setattr(E, "integrity", broken)
    with pytest.raises(RuntimeError, match="integrity"):
        E.run(cfg, force=True)
    assert read_marker(cfg, "evaluate") == {}
    assert "planted failure" in (cfg.paths.reports_dir / "evaluation.md").read_text(
        encoding="utf-8"
    )
    monkeypatch.setattr(E, "integrity", real)
    assert E.run(cfg) is not None  # tried again, and marked this time
    assert read_marker(cfg, "evaluate")["complete"] is True


def test_synth_reevaluates_without_retraining_when_only_ml_changed(
    own: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`thor ml` rebuilt -> TSTR is redone on the saved samples; `fill` stays current."""
    from thor_synth import synth

    trained: list[int] = []

    class FakeTrained:
        id = "fake-generator"

        def export_to_file(self, path: Path) -> None:
            Path(path).write_bytes(b"not a real generator")

    def fake_train(cfg: Settings, mostly: object, train_mf: pl.DataFrame, quiet: bool = False):
        trained.append(train_mf.height)
        return FakeTrained()

    monkeypatch.setattr(synth, "connect", lambda cfg, quiet=False: None)
    monkeypatch.setattr(synth, "train_generator", fake_train)
    monkeypatch.setattr(synth, "MostlyGenerator", lambda mostly, g, quiet=False: FakeGenerator(own))

    synth.run(own, quiet=True)
    assert len(trained) == 1
    first = read_marker(own, "synth")
    mark_stage(own, "fill", [own.paths.synth_dir])  # a fill built on this generator
    assert stage_state(own, "fill") is None
    synth.run(own, quiet=True)  # up to date
    assert len(trained) == 1

    mark_stage(own, "ml", [own.paths.synth_dir])  # `thor ml` was rebuilt
    assert stage_state(own, "synth", synth.outputs(own)) == "`ml` was rebuilt since"
    tstr = own.paths.tables_dir / "synth_tstr.json"
    before = tstr.stat().st_mtime_ns
    synth.run(own, quiet=True)
    assert len(trained) == 1, "the generator must not be trained again"
    assert tstr.stat().st_mtime_ns > before
    again = read_marker(own, "synth")
    assert again["run_id"] == first["run_id"] and again["finished"] >= first["finished"]
    assert stage_state(own, "synth", synth.outputs(own)) is None
    assert stage_state(own, "fill") is None  # not invalidated by the re-evaluation

    changed = own.model_copy(update={"synth": own.synth.model_copy(update={"sample_size": 900})})
    synth.run(changed, quiet=True)  # a generator setting changed: train again
    assert len(trained) == 2
    assert read_marker(own, "synth")["run_id"] != first["run_id"]
    assert stage_state(own, "fill") == "`synth` was rebuilt since"
