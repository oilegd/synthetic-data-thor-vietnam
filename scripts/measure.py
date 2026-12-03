"""Run a ``thor`` command and record wall-clock time and peak memory.

Peak memory is the highest sampled resident set size (RSS) of the process tree (the
``thor`` launcher, Python and any worker processes), sampled every 0.5 s.

    uv run python scripts/measure.py ingest --force
    uv run python scripts/measure.py -c config/sample.yaml synth --force

Results are appended to ``logs/runtime.jsonl`` (one JSON object per run).

On Windows the script keeps the system and display awake while the command runs: on a
Modern Standby laptop the display timing out puts the machine into standby, which pauses
the process and inflates the wall-clock time (closing the lid still does).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import psutil


def tree_rss(proc: psutil.Process) -> int:
    total = 0
    for p in [proc, *proc.children(recursive=True)]:
        with contextlib.suppress(psutil.Error):  # ended between listing and sampling
            total += p.memory_info().rss
    return total


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Block idle sleep and display timeout (Windows only) for the duration of the run."""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    es_continuous, es_system_required, es_display_required = 0x80000000, 0x1, 0x2
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state(es_continuous | es_system_required | es_display_required)
    try:
        yield
    finally:
        set_state(es_continuous)


def main(args: list[str]) -> int:
    exe = shutil.which("thor") or sys.exit("`thor` not found: run inside `uv run`")
    with keep_awake():
        t0 = time.perf_counter()
        child = subprocess.Popen([exe, *args])
        proc = psutil.Process(child.pid)
        peak = 0
        while child.poll() is None:
            with contextlib.suppress(psutil.Error):
                peak = max(peak, tree_rss(proc))
            time.sleep(0.5)
        seconds = time.perf_counter() - t0
    rec = {
        "command": "thor " + " ".join(args),
        "exit_code": child.returncode,
        "seconds": round(seconds, 1),
        "peak_rss_gb": round(peak / 1e9, 2),
        "finished": dt.datetime.now().isoformat(timespec="seconds"),
        "cpus": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
    }
    out = Path("logs") / "runtime.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), file=sys.stderr)
    return child.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
