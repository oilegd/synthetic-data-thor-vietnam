"""Generator scores against training time, one row per profile.

Reads the summaries that ``thor synth`` and ``thor synth-missions`` wrote for each config
file and prints one Markdown table per generator:

    uv run python scripts/compare_generators.py config/default.yaml config/long.yaml
    uv run python scripts/compare_generators.py config/default.yaml config/long.yaml -o reports/long/generators.md

A profile whose stage has not run yet is listed as "not run". Nothing is trained here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from thor_synth.config import load_config

CAP_REACHED = 0.95  # training time at or above this share of the cap: the cap ended the run


def read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return None


def number(value: Any, fmt: str) -> str:
    return "—" if value is None else format(value, fmt)


def minutes(seconds: float | None) -> str:
    return "—" if seconds is None else f"{seconds / 60:.0f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join([" --- "] + [" ---: "] * (len(header) - 1)) + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def flat_row(name: str, s: dict[str, Any] | None) -> list[str]:
    """One profile's single-table generator (``synth_summary.json``)."""
    if s is None:
        return [name, "not run", *["—"] * 10]
    qa = (s.get("qa") or {}).get("accuracy") or {}
    dist = (s.get("qa") or {}).get("distances") or {}
    cap, seconds = s.get("max_training_time_minutes"), s.get("training_seconds")
    reached = cap is not None and seconds is not None and seconds >= CAP_REACHED * cap * 60
    return [
        name,
        str(s.get("model", "—")),
        f"{s['train_rows']:,}" if "train_rows" in s else "—",
        number(cap, ".0f"),
        minutes(seconds) + (" (cap)" if reached else ""),
        number(qa.get("overall"), ".1%"),
        number(qa.get("univariate"), ".1%"),
        number(qa.get("bivariate"), ".1%"),
        number(qa.get("trivariate"), ".1%"),
        number(s.get("macro_f1_ratio"), ".2f"),
        number(s.get("phase_consistency"), ".1%"),
        number(dist.get("dcr_share"), ".3f"),
    ]


FLAT_HEADER = [
    "profile",
    "model",
    "training rows",
    "cap (min)",
    "trained (min)",
    "QA accuracy",
    "one column",
    "two columns",
    "three columns",
    "TSTR / TRTR macro-F1",
    "phase consistent",
    "DCR share",
]


def missions_row(name: str, s: dict[str, Any] | None, model: str, cap: float) -> list[str]:
    """One profile's two-table generator (``missions_summary.json``)."""
    if s is None:
        return [name, "not run", *["—"] * 8]
    qa = s.get("qa") or {}
    real = (s.get("structure") or {}).get("real") or {}
    syn = (s.get("structure") or {}).get("synthetic") or {}

    def pair(key: str, sub: str | None = None) -> str:
        a = (real.get(key) or {}).get(sub) if sub else real.get(key)
        b = (syn.get(key) or {}).get(sub) if sub else syn.get(key)
        return f"{number(b, '.1%')} ({number(a, '.1%')})"

    return [
        name,
        model,
        number(cap, ".0f"),
        minutes((s.get("timings") or {}).get("training_s")),
        number(qa.get("overall"), ".1%"),
        number(qa.get("coherence"), ".1%"),
        number(s.get("size_tvd"), ".3f"),
        pair("coherence", "LATLON"),
        pair("within_km", "5"),
        pair("coherence", "WEAPONTYPE"),
    ]


MISSIONS_HEADER = [
    "profile",
    "model",
    "cap per table (min)",
    "trained, both tables (min)",
    "QA accuracy",
    "QA coherence",
    "size TVD",
    "one coordinate per mission: synthetic (real)",
    "within 5 km: synthetic (real)",
    "one weapon type per mission: synthetic (real)",
]


def report(config_files: list[str]) -> str:
    flat, missions = [], []
    for f in config_files:
        cfg = load_config(f)
        name = Path(f).stem
        tables = cfg.paths.tables_dir
        flat.append(flat_row(name, read(tables / "synth_summary.json")))
        missions.append(
            missions_row(
                name,
                read(tables / "missions_summary.json"),
                cfg.synth.model,
                cfg.missions.max_training_time,
            )
        )
    return "\n".join(
        [
            "# Generator scores against training time",
            "",
            "## Single-table generator (`thor synth`)",
            "",
            table(FLAT_HEADER, flat),
            "",
            '"(cap)" marks a run that the time limit ended. QA accuracy is the MOSTLY AI QA score '
            "(1 = the synthetic sample matches the training sample as well as a second real "
            "sample would). TSTR / TRTR is the macro-F1 of a classifier trained on synthetic "
            "records divided by one trained on real records, both scored on the same real "
            "holdout. DCR share is the share of synthetic records closer to a training record "
            "than to a holdout record (0.5 = no sign of copying).",
            "",
            "## Two-table generator (`thor synth-missions`)",
            "",
            table(MISSIONS_HEADER, missions),
            "",
            "Size TVD is the total variation distance between the real and the synthetic "
            "distribution of records per mission (0 = identical). The last three columns are "
            "shares of missions with more than one record.",
            "",
        ]
    )


def main(argv: list[str]) -> int:
    out = None
    if "-o" in argv:
        i = argv.index("-o")
        out, argv = Path(argv[i + 1]), argv[:i] + argv[i + 2 :]
    if not argv:
        print(__doc__)
        return 2
    text = report(argv)
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print(f"written to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
