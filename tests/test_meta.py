"""Repository metadata stays in step with the package."""

from __future__ import annotations

import tomllib

import yaml

import thor_synth
from thor_synth.config import REPO_ROOT


def test_citation_matches_the_package() -> None:
    cff = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert cff["cff-version"] == "1.2.0"
    assert cff["version"] == thor_synth.__version__ == project["version"]
    assert cff["license"] == "MIT"  # the code; the released data are CC BY 4.0 (card.license)
    assert any("THOR" in r["title"] for r in cff["references"])
