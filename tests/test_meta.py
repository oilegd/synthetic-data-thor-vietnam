"""Repository metadata stays in step with the package."""

from __future__ import annotations

import importlib.util
import json
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, TypeAdapter

import thor_synth
from thor_synth.config import REPO_ROOT, load_config

_ANY = TypeAdapter(Any)
# resolved to absolute paths when the config is loaded, so they never equal their defaults
_LOCATIONS = ("paths.", "synth.local_dir")


def _plain(value: Any) -> str:
    return json.dumps(_ANY.dump_python(value, mode="json"), sort_keys=True, default=str)


def _drift(model: BaseModel, prefix: str = "") -> list[str]:
    """Fields whose code default and ``default.yaml`` value are both set and differ."""
    out: list[str] = []
    for name, field in type(model).model_fields.items():
        key, value = f"{prefix}{name}", getattr(model, name)
        if isinstance(value, BaseModel):
            out += _drift(value, f"{key}.")
            continue
        if field.is_required() or key.startswith(_LOCATIONS):
            continue
        default = field.get_default(call_default_factory=True)
        if default in (None, [], {}, ""):  # "no default": the YAML is the only source
            continue
        if _plain(value) != _plain(default):
            out.append(f"{key}: code default {default!r}, default.yaml {value!r}")
    return out


def test_code_defaults_match_default_yaml() -> None:
    """One source of truth: a default written in config.py must be the default.yaml value.

    Otherwise an overlay that drops a key silently runs with another number than the one
    behind the published reports.
    """
    assert not _drift(load_config()), "config.py defaults differ from config/default.yaml"


def test_every_profile_loads_and_keeps_its_outputs_apart() -> None:
    default = load_config()
    seen = {default.paths.processed_dir, default.paths.reports_dir}
    for name in ("sample", "fixture", "long"):
        cfg = load_config(REPO_ROOT / "config" / f"{name}.yaml")
        for d in (cfg.paths.processed_dir, cfg.paths.reports_dir, cfg.synth.local_dir):
            assert d not in seen and d != default.synth.local_dir, f"{name}: {d} is shared"
        seen |= {cfg.paths.processed_dir, cfg.paths.reports_dir}
    long = load_config(REPO_ROOT / "config" / "long.yaml")
    # the long profile changes the generator's size and time only: same sample, same months
    assert long.synth.model != default.synth.model
    assert long.synth.max_training_time > default.synth.max_training_time
    assert long.missions.max_training_time > default.missions.max_training_time
    same = ("sample_size", "holdout_frac", "holdout_months", "derived_columns", "max_epochs")
    assert all(getattr(long.synth, k) == getattr(default.synth, k) for k in same)
    assert long.paths.raw_csv == default.paths.raw_csv and long.seed == default.seed


def test_generator_comparison_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "compare_generators", REPO_ROOT / "scripts" / "compare_generators.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    capped = {
        "model": "MOSTLY_AI/Small",
        "train_rows": 159_998,
        "training_seconds": 1269.7,
        "max_training_time_minutes": 20.0,
        "qa": {
            "accuracy": {"overall": 0.9276, "univariate": 0.9634},
            "distances": {"dcr_share": 0.515},
        },
        "macro_f1_ratio": 0.631,
        "phase_consistency": 0.967,
    }
    row = mod.flat_row("default", capped)
    assert row[:5] == ["default", "MOSTLY_AI/Small", "159,998", "20", "21 (cap)"]
    assert row[5:7] == ["92.8%", "96.3%"] and row[7] == "—" and row[9] == "0.63"
    early = mod.flat_row("long", capped | {"max_training_time_minutes": 240.0})
    assert early[4] == "21"  # stopped on its own, well before the limit
    assert mod.flat_row("x", None)[1] == "not run" and len(mod.flat_row("x", None)) == len(row)

    missions = {
        "qa": {"overall": 0.907, "coherence": 0.888},
        "size_tvd": 0.0214,
        "timings": {"training_s": 3051.7},
        "structure": {
            "real": {"coherence": {"LATLON": 0.694, "WEAPONTYPE": 0.264}, "within_km": {"5": 0.9}},
            "synthetic": {"coherence": {"LATLON": 0.074, "WEAPONTYPE": 0.187}},
        },
    }
    mrow = mod.missions_row("default", missions, "MOSTLY_AI/Small", 15.0)
    assert mrow[2:5] == ["15", "51", "90.7%"]
    assert mrow[7] == "7.4% (69.4%)" and mrow[8] == "— (90.0%)"  # an older run: no 5 km share
    assert len(mod.missions_row("x", None, "m", 1.0)) == len(mrow) == len(mod.MISSIONS_HEADER)
    assert len(row) == len(mod.FLAT_HEADER)

    # end to end on a profile that has not run: both tables, every profile listed
    profile = tmp_path / "empty.yaml"
    profile.write_text(f"paths: {{reports_dir: {(tmp_path / 'reports').as_posix()}}}\n")
    out = tmp_path / "out" / "generators.md"
    assert mod.main([str(profile), "-o", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.count("| empty | not run |") == 2 and "thor synth-missions" in text
    assert mod.main([]) == 2


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fetch_script_places_plain_and_zipped_files(tmp_path: Path) -> None:
    mod = _script("fetch_data")
    plain = tmp_path / "served" / "glossary.csv"
    plain.parent.mkdir()
    plain.write_bytes(b"A,B\r1,2\r")
    zipped = tmp_path / "served" / "records.zip"
    with zipfile.ZipFile(zipped, "w") as z:
        z.writestr("records.csv", "ID\n1\n")
    two = tmp_path / "served" / "two.zip"
    with zipfile.ZipFile(two, "w") as z:
        z.writestr("a.csv", "1")
        z.writestr("b.csv", "2")

    target = tmp_path / "data" / "raw" / "glossary.csv"
    assert mod.fetch(plain.as_uri(), target) is True
    assert target.read_bytes() == plain.read_bytes()  # bytes untouched: the reader copes with them
    target.write_text("edited")
    assert mod.fetch(plain.as_uri(), target) is False and target.read_text() == "edited"
    assert (
        mod.fetch(plain.as_uri(), target, force=True) and target.read_bytes() == plain.read_bytes()
    )

    records = tmp_path / "data" / "raw" / "records.csv"
    assert mod.fetch(zipped.as_uri(), records) and records.read_text() == "ID\n1\n"
    with pytest.raises(ValueError, match="one file"):
        mod.fetch(two.as_uri(), tmp_path / "data" / "two.csv")
    assert sorted(p.name for p in records.parent.iterdir()) == ["glossary.csv", "records.csv"]

    cfg = load_config()
    names = [t.name for _, t in mod.wanted(cfg)]
    assert names == [
        cfg.paths.weapons_glossary.name,
        cfg.paths.aircraft_glossary.name,
        cfg.paths.cambodia_sites.name,
    ]
    full = mod.wanted(cfg, records=True, dictionary=True)
    assert [t.name for _, t in full][-2:] == [mod.RECORDS, mod.DICTIONARY]
    assert all(u.startswith("https://") for u, _ in full)


def test_citation_matches_the_package() -> None:
    cff = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert cff["cff-version"] == "1.2.0"
    assert cff["version"] == thor_synth.__version__ == project["version"]
    assert cff["license"] == "MIT"  # the code; the released data are CC BY 4.0 (card.license)
    assert any("THOR" in r["title"] for r in cff["references"])
