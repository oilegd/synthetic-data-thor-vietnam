"""The pipeline's stages in one place: order, what each one depends on, what it hashes.

``thor all``, ``thor status`` and the stage markers (:func:`thor_synth.io.stage_done`) all
read this list, so a stage is described once. A stage is rebuilt when

* one of its config ``sections`` changed (the seed always counts),
* one of the small YAML tables in ``files`` changed (hashed by content),
* one of the ``sized`` files appeared, disappeared or changed size,
* or one of its ``upstream`` stages was rebuilt since.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType


class Skip(Exception):
    """A part of a stage cannot run on this data or without an earlier stage (not an error).

    The message is the reason; the stage reports the part as skipped and carries on.
    """


@dataclass(frozen=True)
class Stage:
    name: str  # marker name: the module's STAGE constant
    command: str  # `thor <command>`
    module: str
    sections: tuple[str, ...]  # config sections or dotted keys the outputs depend on
    upstream: tuple[str, ...] = ()  # stages whose outputs this one reads
    files: tuple[str, ...] = ()  # `paths.<name>`: small tables, hashed by content
    sized: tuple[str, ...] = ()  # `paths.<name>`: large or optional files, by name and size
    in_all: bool = True  # part of `thor all`

    def load(self) -> ModuleType:
        return import_module(self.module)


STAGES: tuple[Stage, ...] = (
    Stage(
        "ingest",
        "ingest",
        "thor_synth.ingest",
        ("ingest",),
        files=("phases_file", "weapon_classes_file"),
        sized=("raw_csv",),
    ),
    Stage(
        "quality",
        "quality",
        "thor_synth.quality",
        ("ingest", "quality"),
        upstream=("ingest",),
        files=("references_file",),
        sized=("weapons_glossary", "aircraft_glossary"),
    ),
    Stage("describe", "describe", "thor_synth.describe", ("describe",), upstream=("ingest",)),
    Stage("ml", "ml", "thor_synth.ml", ("ml",), upstream=("ingest",)),
    Stage("tda", "tda", "thor_synth.tda", ("tda",), upstream=("ingest",)),
    Stage("panel", "panel", "thor_synth.panel", ("panel",), upstream=("ingest", "quality", "tda")),
    Stage("map", "map", "thor_synth.maps", ("maps",), upstream=("ingest",)),
    Stage("synth", "synth", "thor_synth.synth", ("synth", "ml"), upstream=("ingest", "ml")),
    Stage(
        "missions",
        "synth-missions",
        "thor_synth.missions",
        ("missions", "synth.model", "synth.value_protection", "synth.qa", "synth.derived_columns"),
        upstream=("ingest",),
    ),
    Stage(
        "fill",
        "fill",
        "thor_synth.fill",
        ("fill", "synth", "quality.boundaries"),
        upstream=("ingest", "synth"),
    ),
    Stage(
        "evaluate",
        "evaluate",
        "thor_synth.evaluate",
        ("evaluate", "ml", "synth", "fill", "quality.boundaries"),
        upstream=("ml", "synth", "fill"),
    ),
    Stage("site", "site", "thor_synth.webmap", ("site", "maps"), upstream=("ingest", "quality")),
    Stage(
        "card",
        "card",
        "thor_synth.card",
        ("card", "fill"),
        upstream=("ingest", "quality", "synth", "fill", "evaluate"),
    ),
    Stage(
        "release",
        "release",
        "thor_synth.release",
        ("card", "release", "fill"),
        upstream=("fill",),
        in_all=False,  # publishing is a decision, never a side effect of `thor all`
    ),
)

_BY_NAME = {s.name: s for s in STAGES}
_BY_COMMAND = {s.command: s for s in STAGES}
VIEW_PREFIX = "describe_"  # `thor describe --view <kind>` has one marker per view


def get(name: str) -> Stage:
    """The stage with this marker name (or CLI command)."""
    if name in _BY_NAME:
        return _BY_NAME[name]
    if name in _BY_COMMAND:
        return _BY_COMMAND[name]
    if name.startswith(VIEW_PREFIX):
        base = _BY_NAME["describe"]
        return Stage(name, base.command, base.module, base.sections, ("fill",), in_all=False)
    raise KeyError(f"unknown stage {name!r}; choose from {[s.command for s in STAGES]}")


def select(
    start: str | None = None, until: str | None = None, only: Sequence[str] | None = None
) -> list[Stage]:
    """The stages `thor all` runs, in order, narrowed by ``--from``, ``--until`` or ``--only``."""
    chain = [s for s in STAGES if s.in_all]
    if only:
        wanted = {get(n).name for n in only}
        skipped = wanted - {s.name for s in chain}
        if skipped:
            raise KeyError(f"not part of `thor all`: {sorted(skipped)}")
        return [s for s in chain if s.name in wanted]
    names = [s.name for s in chain]

    def position(given: str) -> int:
        name = get(given).name
        if name not in names:
            raise KeyError(f"`{given}` is not part of `thor all`")
        return names.index(name)

    lo = position(start) if start else 0
    hi = position(until) if until else len(chain) - 1
    if lo > hi:
        raise ValueError(f"--from {start} comes after --until {until}")
    return chain[lo : hi + 1]
