"""Execute the notebooks headlessly (checks that they run against the current outputs).

    uv run python scripts/run_notebooks.py                         # full-data config
    THOR_CONFIG=config/sample.yaml uv run python scripts/run_notebooks.py
    uv run python scripts/run_notebooks.py --inplace              # keep the outputs

Without ``--inplace`` the executed copies go to ``logs/notebooks/`` and the committed
notebooks stay output-free.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str]) -> int:
    inplace = "--inplace" in argv
    out_dir = ROOT / "logs" / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        t0 = time.perf_counter()
        try:
            NotebookClient(
                nb,
                timeout=1800,
                kernel_name="python3",
                resources={"metadata": {"path": str(path.parent)}},
            ).execute()
            status = "ok"
        except Exception as e:  # report and continue with the next notebook
            status, failed = f"FAILED: {type(e).__name__}: {str(e)[:300]}", failed + 1
        nbformat.write(nb, path if inplace else out_dir / path.name)
        print(f"{path.name}: {status} ({time.perf_counter() - t0:.0f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
