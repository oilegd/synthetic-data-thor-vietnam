"""Download the public input and reference files to the places the config names.

    uv run python scripts/fetch_data.py               # the two glossaries and the Cambodia sites file
    uv run python scripts/fetch_data.py --records     # also the records (1.6 GB, 47-column layout)
    uv run python scripts/fetch_data.py --dictionary  # also the 2016 draft data dictionary (PDF)

The glossaries, the records and the data dictionary come from the public Kaggle dataset
``usaf/vietnam-war-bombing-operations`` (no account needed), the Cambodia sites file from
Open Development Cambodia (``quality.cambodia_sites.url``, CC BY 3.0 IGO). A file that is
already there is left alone unless ``--force`` is given. None of these files is committed:
``data/`` is git-ignored.

``thor quality`` uses the glossaries and the sites file when they are present and reports
their checks as skipped when they are not.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from thor_synth.config import Settings, load_config

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/usaf/vietnam-war-bombing-operations/"
RECORDS = "THOR_Vietnam_Bombing_Operations.csv"
DICTIONARY = "thor_data_dictionary_2016.pdf"
CHUNK = 1 << 20


def unpack(part: Path, target: Path) -> None:
    """Move a finished download into place; a zip archive of one file is unpacked first."""
    if zipfile.is_zipfile(part):  # the dataset's larger files are served zipped
        with zipfile.ZipFile(part) as z:
            members = [m for m in z.infolist() if not m.is_dir()]
            if len(members) != 1:
                raise ValueError(f"expected one file in the archive, found {len(members)}")
            tmp = target.with_suffix(target.suffix + ".unzipped")
            with z.open(members[0]) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
        tmp.replace(target)
        part.unlink()
    else:
        part.replace(target)


def fetch(url: str, target: Path, force: bool = False) -> bool:
    """Download ``url`` to ``target``. Returns False when the file was already there."""
    target = Path(target)
    if target.exists() and not force:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(part, "wb") as fh:
        shutil.copyfileobj(resp, fh, CHUNK)
    unpack(part, target)
    return True


def wanted(
    cfg: Settings, records: bool = False, dictionary: bool = False
) -> list[tuple[str, Path]]:
    """(url, target) of every file asked for."""
    p = cfg.paths
    out = [
        (KAGGLE + "THOR_Vietnam_Weapons_Glossary.csv", p.weapons_glossary),
        (KAGGLE + "THOR_Vietnam_Aircraft_Glossary.csv", p.aircraft_glossary),
    ]
    if cfg.quality.cambodia_sites.url:
        out.append((cfg.quality.cambodia_sites.url, p.cambodia_sites))
    if records:
        out.append((KAGGLE + RECORDS, p.raw_csv.parent / RECORDS))
    if dictionary:
        out.append((KAGGLE + DICTIONARY, p.external_dir / DICTIONARY))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--config", action="append", default=None, help="config overlay(s)")
    ap.add_argument("--records", action="store_true", help="also the records file (1.6 GB)")
    ap.add_argument("--dictionary", action="store_true", help="also the data dictionary (PDF)")
    ap.add_argument("--force", action="store_true", help="download again what is already there")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    failed = 0
    for url, target in wanted(cfg, args.records, args.dictionary):
        try:
            new = fetch(url, target, args.force)
        except (OSError, ValueError) as e:  # offline, moved, or not the file expected
            print(f"FAILED   {target}: {e}", file=sys.stderr)
            failed += 1
            continue
        size = target.stat().st_size
        shown = f"{size / 1e6:,.1f} MB" if size >= 1e6 else f"{size / 1e3:,.0f} kB"
        print(f"{'fetched ' if new else 'present '} {target} ({shown})")
    if args.records and not failed:
        print(
            f"\nThe records are in the public 47-column layout. Run the pipeline on them with\n"
            f"  uv run thor --set paths.raw_csv={(cfg.paths.raw_csv.parent / RECORDS).as_posix()} all"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
