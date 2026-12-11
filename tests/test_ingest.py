from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from thor_synth.config import OUT_OF_RANGE_PHASE, REPO_ROOT, PhaseTable
from thor_synth.ingest import (
    classify_weapon,
    normalise_name,
    phase_expr,
    sanitize_csv,
    weapon_class_expr,
)
from thor_synth.io import ID_COL, list_partitions, portable, rel, scan_thor, write_json


# --------------------------------------------------------------------------- header / sanitiser
def test_normalise_name() -> None:
    assert normalise_name("﻿SourceRecord") == "SOURCERECORD"
    assert normalise_name("TgtLatDD_DDD_WGS84") == "TGTLATDD_DDD_WGS84"
    assert normalise_name(" Aircraft Root ") == "AIRCRAFT_ROOT"


def test_sanitizer_repairs_quotes(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    raw.write_bytes(
        "﻿A,b,C\r\n"
        "1,plain,x\r\n"
        '2,"FACTORY,ANY",y\r\n'  # quoted field with embedded comma
        '3,"OB   33,z\r\n'  # stray, unterminated quote
        "4,too,many,fields\r\n".encode()  # unrecoverable
    )
    out, rej = tmp_path / "out.csv", tmp_path / "rej.tsv"
    st = sanitize_csv(raw, out, rej)
    assert st.header == ["A", "B", "C"]
    assert (st.passthrough, st.repaired_quoted, st.repaired_stray_quotes, st.rejected) == (
        1,
        1,
        1,
        1,
    )
    df = pl.read_csv(out, infer_schema=False)
    assert df.height == 3
    assert df["B"].to_list() == ["plain", "FACTORY,ANY", "OB   33"]
    assert "too,many" in rej.read_text()


# --------------------------------------------------------------------------- schema inference
def test_schema_inference(ingested) -> None:
    schema = scan_thor(ingested).collect_schema()
    assert schema["MSNDATE"] == pl.Date
    assert schema["TGTLATDD_DDD_WGS84"] == pl.Float64
    assert schema["NUMWEAPONSDELIVERED"] == pl.Int64
    assert schema["TIMEONTARGET"] == pl.String  # leading zeros -> code
    assert schema["MFUNC"] == pl.String  # configured as code
    assert schema["TGTCOUNTRY"] == pl.String
    assert schema["is_valid_coord"] == pl.Boolean
    doc = (ingested.paths.docs_dir / "schema.md").read_text(encoding="utf-8")
    for col in ["MSNDATE", "TGTLATDD_DDD_WGS84", "WEAPONTYPECLASS", "campaign_phase"]:
        assert f"`{col}`" in doc


def test_string_normalisation(ingested) -> None:
    df = (
        scan_thor(ingested)
        .select("TGTCOUNTRY", "PERIODOFDAY", "NUMWEAPONSDELIVERED", "TGTTYPE")
        .collect()
    )
    countries = set(df["TGTCOUNTRY"].drop_nulls().to_list())
    assert countries <= {"SOUTH VIETNAM", "LAOS", "NORTH VIETNAM", "CAMBODIA"}  # stripped + upper
    assert set(df["PERIODOFDAY"].drop_nulls().to_list()) <= {
        "D",
        "N",
        "M",
        "E",
    }  # junk codes -> null
    assert (df["NUMWEAPONSDELIVERED"].drop_nulls() >= 0).all()  # -1 sentinel -> null
    assert "FACTORY,ANY" in df["TGTTYPE"].to_list()  # repaired quoted field survives
    assert "UNKNOWN" not in df["TGTTYPE"].to_list()  # null token


# --------------------------------------------------------------------------- dates
def test_date_parsing() -> None:
    from thor_synth.config import load_config

    cfg = load_config()
    raw = pl.Series("d", ["19721226", "1972-12-26", "12/26/1972", "19691341", "19700229", "", None])
    parsed = pl.select(
        pl.coalesce(
            [
                raw.str.strip_chars().str.strptime(pl.Date, f, strict=False)
                for f in cfg.ingest.date_formats
            ]
        )
    ).to_series()
    d = dt.date(1972, 12, 26)
    assert parsed.to_list() == [d, d, d, None, None, None, None]


def test_invalid_dates_quarantined(ingested) -> None:
    q = pl.read_parquet(ingested.paths.quarantine_dir / "invalid_dates.parquet")
    assert q.height == 3
    assert set(q["MSNDATE_RAW"].to_list()) == {"19691341", "NOTADATE", None}


# --------------------------------------------------------------------------- bounding box
def test_bbox_flag(ingested) -> None:
    df = (
        scan_thor(ingested)
        .select("TGTLATDD_DDD_WGS84", "TGTLONDDD_DDD_WGS84", "is_valid_coord")
        .collect()
    )
    lat, lon = pl.col("TGTLATDD_DDD_WGS84"), pl.col("TGTLONDDD_DDD_WGS84")
    inside = df.filter(lat.is_between(5, 25) & lon.is_between(95, 115) & (lat != 0))
    assert inside["is_valid_coord"].all()
    assert not df.filter(lat.is_null())["is_valid_coord"].any()
    assert not df.filter(lat == 0)["is_valid_coord"].any()
    assert not df.filter(lat > 30)["is_valid_coord"].any()
    assert 0.7 < df["is_valid_coord"].mean() < 0.9  # fixture: ~80% valid


# --------------------------------------------------------------------------- partitions
def test_partition_manifest(ingested) -> None:
    man = pl.read_csv(ingested.paths.tables_dir / "partition_manifest.csv")
    parts = list_partitions(ingested.paths.thor_dir)
    assert man.height == len(parts)
    total = scan_thor(ingested).select(pl.len()).collect().item()
    assert man["rows"].sum() == total == 2000 - 3
    assert man["partition"].str.contains(r"^year=\d{4}/month=\d{2}$").all()
    for r in man.iter_rows(named=True):
        assert dt.date.fromisoformat(r["date_min"]).year == r["year"]
        assert dt.date.fromisoformat(r["date_max"]).month == r["month"]
    ids = scan_thor(ingested).select(ID_COL).collect()[ID_COL]
    assert ids.n_unique() == total


def test_temporal_gaps_detected(ingested) -> None:
    gaps = pl.read_csv(ingested.paths.tables_dir / "temporal_gaps.csv")
    months = gaps.filter(pl.col("level") == "month").select("year", "month").rows()
    assert (1970, 3) in months  # empty month
    assert (1971, 8) in months  # under-recorded month


def test_each_gap_says_why_it_is_short(ingested) -> None:
    from thor_synth import ingest

    gaps = pl.read_csv(ingested.paths.tables_dir / "temporal_gaps.csv")
    assert set(gaps["cause"].unique()) == {"statistical"}  # nothing documented in the fixture

    # 1965-07..09 predate the record, 1967-11 is a documented loss, 1966-08 is just low
    months = [(y, m) for y in (1965, 1966, 1967) for m in range(1, 13)][6:]
    low = {(1965, 7): 1, (1965, 8): 2, (1965, 9): 2, (1966, 8): 100, (1967, 11): 10}
    table = pl.DataFrame(
        {
            "year": [y for y, _ in months],
            "month": [m for _, m in months],
            "observed": [low.get(ym, 1000) for ym in months],
        },
        schema={"year": pl.Int16, "month": pl.Int8, "observed": pl.Int64},
    )
    cfg = ingested.model_copy(deep=True)
    assert cfg.ingest.gaps.coverage_start == dt.date(1965, 10, 1)
    out = ingest._flag(table, [], cfg)
    got = {(r["year"], r["month"]): r for r in out.iter_rows(named=True)}
    causes = {ym: r["cause"] for ym, r in got.items() if r["flagged"]}
    assert causes == {
        (1965, 7): "out_of_coverage",
        (1965, 8): "out_of_coverage",
        (1965, 9): "out_of_coverage",
        (1966, 8): "statistical",
        (1967, 11): "documented_loss",
    }
    assert all(r["cause"] is None for r in got.values() if not r["flagged"])
    # second pass: the short months no longer pull their neighbours' expected volume down
    assert got[(1965, 10)]["expected"] == 1000 and got[(1965, 12)]["expected"] == 1000
    assert got[(1967, 11)]["deficit"] == 990

    cfg.ingest.gaps.coverage_start = None  # no stated start: the early months are only low
    cfg.ingest.gaps.documented = []
    causes = {
        r["cause"] for r in ingest._flag(table, [], cfg).iter_rows(named=True) if r["flagged"]
    }
    assert causes == {"statistical"}


def test_stage_is_idempotent(ingested) -> None:
    from thor_synth import ingest

    before = (ingested.paths.stages_dir / "ingest.json").stat().st_mtime
    ingest.run(ingested, force=False)  # must skip
    assert (ingested.paths.stages_dir / "ingest.json").stat().st_mtime == before


# --------------------------------------------------------------------------- phases
def test_phase_assignment(cfg) -> None:
    dates = [
        dt.date(1965, 3, 1),
        dt.date(1965, 3, 2),
        dt.date(1968, 10, 31),
        dt.date(1968, 11, 1),
        dt.date(1972, 4, 6),
        dt.date(1972, 12, 18),
        dt.date(1972, 12, 29),
        dt.date(1973, 1, 1),
        dt.date(1980, 1, 1),
        None,
    ]
    out = (
        pl.DataFrame({"d": dates}).select(phase_expr(pl.col("d"), cfg.phases)).to_series().to_list()
    )
    assert out == [
        "pre_rolling_thunder",
        "rolling_thunder",
        "rolling_thunder",
        "post_halt",
        "freedom_train_linebacker_i",
        "linebacker_ii",
        "linebacker_ii",
        "wind_down",
        OUT_OF_RANGE_PHASE,
        None,
    ]


def test_phases_must_be_contiguous() -> None:
    base = {"id": "a", "label": "A", "start": "1965-01-01", "end": "1965-12-31"}
    with pytest.raises(ValidationError):
        PhaseTable.model_validate(
            {"phases": [base, {**base, "id": "b", "start": "1966-01-05", "end": "1967-01-01"}]}
        )
    with pytest.raises(ValidationError):
        PhaseTable.model_validate(
            {"phases": [base, {**base, "id": "b", "start": "1965-06-01", "end": "1967-01-01"}]}
        )


def test_phase_column_matches_dates(ingested) -> None:
    df = scan_thor(ingested).select("MSNDATE", "campaign_phase").collect()
    lb2 = df.filter(pl.col("campaign_phase") == "linebacker_ii")["MSNDATE"]
    assert lb2.len() == 0 or (
        lb2.min() >= dt.date(1972, 12, 18) and lb2.max() <= dt.date(1972, 12, 29)
    )
    assert df["campaign_phase"].null_count() == 0


# --------------------------------------------------------------------------- weapon classes
@pytest.mark.parametrize(
    ("weapon", "code", "expected"),
    [
        ("500LB GP MK-82", 1, "GP_BOMB"),
        ("M-39", 1, "GUN"),  # 20 mm cannon miscoded as bomb in the source
        ("MK-24", 1, "NON_ORDNANCE"),  # parachute flare
        ("2.75IN PWP RKT", 2, "ROCKET"),  # rocket wins over the WP warhead
        ("CBU22 INCEN SMOKE", 1, "CLUSTER"),
        ("750LB BLU-1/27", 1, "INCENDIARY"),
        ("MK82(LGB) LASER G/BMB", 1, "GUIDED_BOMB"),
        ("MK-36 DESTRUCT", 1, "MINE"),
        ("SOMETHING NEW", 2, "ROCKET"),  # code fallback
        ("UNKNOWN", 0, None),
        (None, 0, None),
    ],
)
def test_weapon_classes(cfg, weapon, code, expected) -> None:
    assert classify_weapon(weapon, code, cfg.weapon_classes)[0] == expected


def test_weapon_class_polars_matches_python(cfg) -> None:
    import csv

    with open(Path(__file__).parent / "fixtures" / "weapon_types.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    df = pl.DataFrame(
        {
            "WEAPONTYPE": [r["WEAPONTYPE"] for r in rows],
            "GUNMISSILEBOMBTYPE": [int(r["CODE"]) for r in rows],
        }
    )
    got = df.select(weapon_class_expr(cfg.weapon_classes, df.columns)).to_series().to_list()
    want = [classify_weapon(r["WEAPONTYPE"], int(r["CODE"]), cfg.weapon_classes)[0] for r in rows]
    assert got == want


def test_written_json_has_no_local_checkout_paths(tmp_path: Path) -> None:
    """Committed summaries must not leak the absolute checkout path (user name)."""
    fig = REPO_ROOT / "reports" / "figures" / "x.png"
    outside = tmp_path / "elsewhere.csv"
    out = write_json(
        {"figures": {"a": fig, "b": str(fig)}, "raw": [str(outside)], "note": "D", "n": 3},
        tmp_path / "s.json",
    )
    data = json.loads(out.read_text())
    assert data["figures"] == {"a": "reports/figures/x.png", "b": "reports/figures/x.png"}
    assert data["raw"] == [str(outside)]  # outside the repository: kept as given
    assert (data["note"], data["n"]) == ("D", 3)
    assert portable(("reports/x", 1.5)) == ["reports/x", 1.5]
    # repo-relative paths read back from a summary still give working markdown links
    assert rel(Path(data["figures"]["a"]), REPO_ROOT / "reports") == "figures/x.png"
