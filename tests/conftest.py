from __future__ import annotations

from pathlib import Path

import pytest

from thor_synth.config import REPO_ROOT, Settings, load_config
from thor_synth.io import setup_logging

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
