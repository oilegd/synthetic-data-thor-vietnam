"""Data-quality suite (`thor quality`), tested by fault injection.

Each check is run twice: on a clean copy of the fixture store, where it must pass, and on a
copy with one defect injected on purpose, where it must report exactly the injected rows.
That proves both halves of a check: it raises no false alarm, and it catches the fault.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import fake_boundaries

from thor_synth import quality as Q
from thor_synth.config import Settings
from thor_synth.io import ID_COL, scan_thor, with_duplicate_flags

LAT, LON = "TGTLATDD_DDD_WGS84", "TGTLONDDD_DDD_WGS84"
IND_LAT = "TGTLATDD_DDD_IND60"


# =========================================================================== helpers
def ctx_of(cfg: Settings, df: pl.DataFrame) -> Q.Ctx:
    return Q.Ctx(cfg=cfg, lf=df.lazy(), names=df.columns, n=df.height)


def run(
    fn: Callable[[Q.Ctx], list[Q.Check]], cfg: Settings, df: pl.DataFrame
) -> dict[str, Q.Check]:
    checks = fn(ctx_of(cfg, df))
    ids = [c.id for c in checks]
    assert len(ids) == len(set(ids)), f"duplicate check ids: {ids}"
    return {c.id: c for c in checks}


def first(df: pl.DataFrame, k: int, **values: object) -> pl.DataFrame:
    """Overwrite columns on the first ``k`` rows (the injected fault), keeping dtypes."""
    hit = pl.int_range(pl.len()) < k
    return df.with_columns(
        pl.when(hit).then(pl.lit(v, dtype=df.schema[c])).otherwise(pl.col(c)).alias(c)
        for c, v in values.items()
    )


def where(df: pl.DataFrame, cond: pl.Expr, k: int, **values: object) -> pl.DataFrame:
    """Overwrite columns on the first ``k`` rows that satisfy ``cond``."""
    hit = cond & (cond.cast(pl.Int64).cum_sum() <= k)
    return df.with_columns(
        pl.when(hit).then(pl.lit(v, dtype=df.schema[c])).otherwise(pl.col(c)).alias(c)
        for c, v in values.items()
    )


def copies(df: pl.DataFrame, k: int, **changes: object) -> pl.DataFrame:
    """Append copies of the first ``k`` rows with fresh keys (and optional changes)."""
    top = int(df[ID_COL].max()) + 1
    dup = df.head(k).with_columns(
        (pl.int_range(pl.len()) + top).cast(df.schema[ID_COL]).alias(ID_COL),
        (pl.int_range(pl.len()) + 10**9).cast(df.schema["ID"]).alias("ID"),
        *[pl.lit(v, dtype=df.schema[c]).alias(c) for c, v in changes.items()],
    )
    return pl.concat([df, dup])


def edited(cfg: Settings, **paths: Path) -> Settings:
    c = cfg.model_copy(deep=True)
    for k, v in paths.items():
        setattr(c.paths, k, v)
    return c


# =========================================================================== fixtures
@pytest.fixture(scope="module")
def base(ingested: Settings) -> pl.DataFrame:
    return scan_thor(ingested).collect().sort(ID_COL)


@pytest.fixture(scope="module")
def clean(ingested: Settings, base: pl.DataFrame) -> pl.DataFrame:
    """The fixture store without its deliberate defects: the 'pass' baseline."""
    grid = ingested.quality.floor_grid
    return base.filter(
        pl.col("is_valid_coord")
        & pl.col("TGTCOUNTRY").is_not_null()
        & pl.col("MFUNC_DESC").is_not_null()
    ).with_columns(
        ("M" + pl.col(ID_COL).cast(pl.String)).alias("MISSIONID"),  # one record per mission
        # the grid columns are empty strings in the fixture: fill them the way THOR does
        *[
            ((pl.col(src) / step).floor() * step).cast(pl.String).alias(col)
            for col, (src, step) in grid.items()
        ],
    )


# =========================================================================== clean baseline
CLEAN_PASS = {
    Q.check_schema: ["schema.expected_columns", "schema.dtypes_match_inference"],
    Q.check_completeness: [
        "completeness.null_share.MSNDATE",
        "completeness.null_share.MILSERVICE",
        "completeness.null_share.AIRCRAFT_ROOT",
        "completeness.null_share.TGTCOUNTRY",
        "completeness.null_share.MFUNC_DESC",
        "completeness.null_share_jumps",
    ],
    Q.check_validity: [
        "validity.date_range",
        "validity.coords_physical",
        "validity.coords_in_bbox",
        "validity.coord_precision",
        "validity.range.NUMWEAPONSDELIVERED",
        "validity.range.NUMOFACFT",
        "validity.range.WEAPONTYPEWEIGHT",
        "validity.placeholder.NUMWEAPONSDELIVERED",
        "validity.placeholder.NUMOFACFT",
        "validity.time_format.TIMEONTARGET",
        "validity.time_format.TIMEOFFTARGET",
        "validity.domain.PERIODOFDAY",
        "validity.domain.TGTCOUNTRY",
        "validity.weapon_unclassified",
    ],
    Q.check_consistency: [
        "consistency.partition_keys",
        "consistency.phase_vs_date",
        "consistency.valid_coord_flag",
        "consistency.fd.WEAPONTYPE->WEAPONTYPEWEIGHT",
        "consistency.fd.WEAPONTYPE->WEAPONTYPECLASS",
        "consistency.weapon_code_vs_class",
        "consistency.service_vs_country",
        "consistency.mission_constant.AIRCRAFT_ROOT",
        "consistency.mission_constant.UNIT",
        "consistency.copy.KMLLATDEGDECIMAL",
        "consistency.grid.TGTLATROUNDPT25",
        "consistency.grid.TGTLONROUNDPT125",
        "consistency.datum_shift",
    ],
    Q.check_uniqueness: [
        "uniqueness.key.RECORD_ID",
        "uniqueness.key.ID",
        "uniqueness.exact_duplicates",
        "uniqueness.rule.thor_faq",
        "uniqueness.rule.data_dictionary",
        "uniqueness.rule.relaxed_no_callsign",
    ],
    Q.check_coverage: [
        "coverage.time_heaping.TIMEONTARGET",
        "coverage.time_heaping.TIMEOFFTARGET",
        "coverage.day_of_month_heaping",
    ],
}


@pytest.mark.parametrize("fn", list(CLEAN_PASS), ids=lambda f: f.__name__)
def test_clean_data_passes(ingested: Settings, clean: pl.DataFrame, fn) -> None:
    got = run(fn, ingested, clean)
    for cid in CLEAN_PASS[fn]:
        assert cid in got, f"{cid} not produced"
        assert got[cid].status == "pass", f"{cid}: {got[cid]}"


# =========================================================================== injected faults
def _null_month_tgttype(d: pl.DataFrame) -> pl.DataFrame:
    return d.with_columns(
        pl.when(pl.col("year") == 1968).then(None).otherwise(pl.col("TGTTYPE")).alias("TGTTYPE")
    )


def _coarse_coords(d: pl.DataFrame) -> pl.DataFrame:
    hit = pl.int_range(pl.len()) < 300
    return d.with_columns(
        pl.when(hit).then(pl.col(c).round(1)).otherwise(pl.col(c)).alias(c) for c in (LAT, LON)
    )


def _shift(col: str, by: float, k: int) -> Callable[[pl.DataFrame], pl.DataFrame]:
    def f(d: pl.DataFrame) -> pl.DataFrame:
        hit = pl.int_range(pl.len()) < k
        return d.with_columns(pl.when(hit).then(pl.col(col) + by).otherwise(pl.col(col)).alias(col))

    return f


def _dup_record_id(d: pl.DataFrame) -> pl.DataFrame:
    return d.with_columns(
        pl.when(pl.int_range(pl.len()) == 1)
        .then(pl.col(ID_COL).first())
        .otherwise(pl.col(ID_COL))
        .alias(ID_COL)
    )


ROCKET = pl.col("WEAPONTYPECLASS") == "ROCKET"
USAF = pl.col("MILSERVICE") == "USAF"

# (check function, check id, fault, expected status, expected number of affected units)
FAULTS: dict[str, tuple] = {
    "column dropped": (
        Q.check_schema, "schema.expected_columns",
        lambda d: d.drop("AIRCRAFT_ROOT"), "fail", 1,
    ),
    "dtype changed": (
        Q.check_schema, "schema.dtypes_match_inference",
        lambda d: d.with_columns(pl.col("NUMOFACFT").cast(pl.String)), "fail", 1,
    ),
    "mission date missing": (
        Q.check_completeness, "completeness.null_share.MSNDATE",
        lambda d: first(d, 1, MSNDATE=None), "fail", 1,
    ),
    "target country missing": (
        Q.check_completeness, "completeness.null_share.TGTCOUNTRY",
        lambda d: first(d, 300, TGTCOUNTRY=None), "warn", 300,
    ),
    "a year without target types": (
        Q.check_completeness, "completeness.null_share_jumps",
        _null_month_tgttype, "warn", None,
    ),
    "date outside the war": (
        Q.check_validity, "validity.date_range",
        lambda d: first(d, 3, MSNDATE=dt.date(1980, 1, 1)), "fail", 3,
    ),
    "impossible latitude": (
        Q.check_validity, "validity.coords_physical",
        lambda d: first(d, 2, **{LAT: 123.0}), "fail", 2,
    ),
    "coordinates outside the theatre": (
        Q.check_validity, "validity.coords_in_bbox",
        lambda d: first(d, 40, **{LAT: 40.0, "is_valid_coord": False}), "warn", 40,
    ),
    "coordinates rounded to 0.1 deg": (
        Q.check_validity, "validity.coord_precision", _coarse_coords, "warn", 300,
    ),
    "implausible weapon count": (
        Q.check_validity, "validity.range.NUMWEAPONSDELIVERED",
        lambda d: first(d, 3, NUMWEAPONSDELIVERED=6000), "warn", 3,
    ),
    "placeholder weapon count": (
        Q.check_validity, "validity.placeholder.NUMWEAPONSDELIVERED",
        lambda d: first(d, 2, NUMWEAPONSDELIVERED=9999), "warn", 2,
    ),
    "placeholder aircraft count": (
        Q.check_validity, "validity.placeholder.NUMOFACFT",
        lambda d: first(d, 1, NUMOFACFT=999), "warn", 1,
    ),
    "unknown target country": (
        Q.check_validity, "validity.domain.TGTCOUNTRY",
        lambda d: first(d, 5, TGTCOUNTRY="WESTPAC WATERS"), "warn", 5,
    ),
    "unknown period code": (
        Q.check_validity, "validity.domain.PERIODOFDAY",
        lambda d: first(d, 2, PERIODOFDAY="X"), "fail", 2,
    ),
    "weapon the rules do not know": (
        Q.check_validity, "validity.weapon_unclassified",
        lambda d: first(d, 50, WEAPONTYPE="ZZ-99 NEW WEAPON", WEAPONTYPECLASS=None), "warn", 50,
    ),
    "partition year disagrees with date": (
        Q.check_consistency, "consistency.partition_keys",
        lambda d: first(d, 1, year=1999), "fail", 1,
    ),
    "wrong campaign phase": (
        Q.check_consistency, "consistency.phase_vs_date",
        lambda d: first(d, 3, campaign_phase="out_of_range"), "fail", 3,
    ),
    "valid-coordinate flag flipped": (
        Q.check_consistency, "consistency.valid_coord_flag",
        lambda d: first(d, 2, is_valid_coord=False), "fail", 2,
    ),
    "weapon with two unit weights": (
        Q.check_consistency, "consistency.fd.WEAPONTYPE->WEAPONTYPEWEIGHT",
        lambda d: where(d, pl.col("WEAPONTYPE") == "750LB GP M-117", 1, WEAPONTYPEWEIGHT=1),
        "warn", None,
    ),
    "gun code on rockets": (
        Q.check_consistency, "consistency.weapon_code_vs_class",
        lambda d: where(d, ROCKET, 50, GUNMISSILEBOMBTYPE=4), "warn", 50,
    ),
    "US service flying for Laos": (
        Q.check_consistency, "consistency.service_vs_country",
        lambda d: where(d, USAF, 30, COUNTRYFLYINGMISSION="LAOS"), "warn", 30,
    ),
    "KML copy differs": (
        Q.check_consistency, "consistency.copy.KMLLATDEGDECIMAL",
        _shift("KMLLATDEGDECIMAL", 0.5, 4), "info", 4,
    ),
    "grid cell wrong": (
        Q.check_consistency, "consistency.grid.TGTLATROUNDPT25",
        lambda d: first(d, 5, TGTLATROUNDPT25="0.0"), "warn", 5,
    ),
    "datum copy 11 km off": (
        Q.check_consistency, "consistency.datum_shift", _shift(IND_LAT, 0.1, 5), "warn", 5,
    ),
    "repeated record id": (
        Q.check_uniqueness, "uniqueness.key.RECORD_ID", _dup_record_id, "fail", 1,
    ),
    "exact copies": (
        Q.check_uniqueness, "uniqueness.exact_duplicates", lambda d: copies(d, 3), "warn", 3,
    ),
    "placeholder clock time": (
        Q.check_coverage, "coverage.time_heaping.TIMEONTARGET",
        lambda d: first(d, d.height // 3, TIMEONTARGET="0800"), "warn", None,
    ),
    "default day of month": (
        Q.check_coverage, "coverage.day_of_month_heaping",
        lambda d: d.with_columns(
            pl.when(pl.int_range(pl.len()) < d.height // 4)
            .then(pl.col("MSNDATE").dt.truncate("1mo"))
            .otherwise(pl.col("MSNDATE"))
            .alias("MSNDATE")
        ),
        "warn", None,
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", list(FAULTS))
def test_injected_fault_is_caught(ingested: Settings, clean: pl.DataFrame, name: str) -> None:
    fn, cid, fault, status, affected = FAULTS[name]
    before = run(fn, ingested, clean)[cid]
    after = run(fn, ingested, fault(clean))[cid]
    assert before.status in ("pass", "info"), f"baseline already flags {cid}: {before}"
    assert after.status == status, f"{name}: {after}"
    if affected is not None:
        base_affected = before.affected or 0
        assert after.affected - base_affected == affected, f"{name}: {after}"


def test_examples_name_the_injected_records(ingested: Settings, clean: pl.DataFrame) -> None:
    bad = first(clean, 3, NUMWEAPONSDELIVERED=6000)
    c = run(Q.check_validity, ingested, bad)["validity.range.NUMWEAPONSDELIVERED"]
    for rid in clean[ID_COL].head(3):
        assert f"#{rid} " in c.examples
    assert "NUMWEAPONSDELIVERED=6000" in c.examples


def test_time_format_counts_each_kind(ingested: Settings, clean: pl.DataFrame) -> None:
    d = clean.with_columns(
        pl.when(pl.int_range(pl.len()) < 2).then(pl.lit("2575"))  # impossible minute
        .when(pl.int_range(pl.len()) < 5).then(pl.lit("12:30"))  # not HHMM
        .when(pl.int_range(pl.len()) < 9).then(pl.lit("2400"))  # end-of-day, legal
        .otherwise(pl.col("TIMEONTARGET"))
        .alias("TIMEONTARGET")
    )  # fmt: skip
    c = run(Q.check_validity, ingested, d)["validity.time_format.TIMEONTARGET"]
    assert c.status == "warn"
    assert c.affected == 5
    assert "3 not HHMM, 2 impossible" in c.observed
    assert "4 '2400'" in c.observed


def test_mission_attributes_must_agree(ingested: Settings) -> None:
    n = 40  # 20 two-record missions
    d = pl.DataFrame(
        {
            ID_COL: range(n),
            "MSNDATE": [dt.date(1968, 1, 2)] * n,
            "MISSIONID": [f"M{i // 2}" for i in range(n)],
            "AIRCRAFT_ROOT": ["F-4"] * n,
            "UNIT": ["8TFW"] * n,
        }
    )
    ok = run(Q.check_consistency, ingested, d)["consistency.mission_constant.AIRCRAFT_ROOT"]
    assert (ok.status, ok.scope, ok.affected) == ("pass", 20, 0)
    bad = d.with_columns(
        pl.when(pl.col(ID_COL).is_in([1, 3])).then(pl.lit("F-105")).otherwise("AIRCRAFT_ROOT")
        .alias("AIRCRAFT_ROOT")
    )  # fmt: skip
    got = run(Q.check_consistency, ingested, bad)
    c = got["consistency.mission_constant.AIRCRAFT_ROOT"]
    assert (c.status, c.scope, c.affected) == ("warn", 20, 2)  # 2 of 20 missions = 10% > 5%
    assert got["consistency.mission_constant.UNIT"].status == "pass"


@pytest.mark.parametrize(("utc", "reading"), [(True, "UTC"), (False, "local time")])
def test_period_code_reveals_time_zone(ingested: Settings, utc: bool, reading: str) -> None:
    shift = 7 if utc else 0  # clock times stored in UTC appear 7 hours early
    day = [f"{(h - shift) % 24:02d}00" for h in range(8, 17)] * 20
    night = [f"{(h - shift) % 24:02d}00" for h in (20, 21, 22, 23, 0, 1, 2, 3, 4)] * 20
    d = pl.DataFrame(
        {
            ID_COL: range(len(day) + len(night)),
            "PERIODOFDAY": ["D"] * len(day) + ["N"] * len(night),
            "TIMEONTARGET": day + night,
        }
    )
    c = run(Q.check_consistency, ingested, d)["consistency.period_vs_time"]
    assert c.status == "info"
    assert f"read as {reading}" in c.details


def test_placeholder_times_are_excluded_from_the_period_test(
    ingested: Settings, clean: pl.DataFrame
) -> None:
    ctx = ctx_of(ingested, first(clean, clean.height // 3, TIMEONTARGET="0800"))
    Q.check_heaping(ctx)
    assert ctx.facts["heaped_times"]["TIMEONTARGET"] == ["0800"]
    c = {x.id: x for x in Q.check_period_vs_time(ctx)}["consistency.period_vs_time"]
    assert "excluded: 0800" in c.details
    counted = int(ctx.tables["dq_period_vs_time"]["rows"].sum())
    assert counted < clean.filter(pl.col("PERIODOFDAY").is_in(["D", "N"])).height


# =========================================================================== countries
def test_country_vs_coordinates(ingested: Settings, tmp_path: Path) -> None:
    cfg = edited(ingested, external_dir=tmp_path)
    cfg.quality.boundaries.enabled = True
    cfg.quality.boundaries.url = ""
    cfg.quality.boundaries.file = fake_boundaries(tmp_path / "fake.geojson").name
    rows = [
        ("LAOS", 18.0, 102.0),  # consistent
        ("LAOS", 18.0, 107.5),  # in Vietnam -> other country
        ("NORTH VIETNAM", 20.0, 107.0),  # consistent
        ("NORTH VIETNAM", 12.0, 107.0),  # south of the 17th parallel -> wrong side
        ("SOUTH VIETNAM", 12.0, 107.0),  # consistent
        ("SOUTH VIETNAM", 12.0, 112.0),  # 2 deg off the coast -> at sea
        ("CAMBODIA", 12.0, 103.0),  # consistent
        ("CAMBODIA", 12.0, 105.05),  # 5 km into Vietnam: inside the 10 km tolerance
        ("THAILAND", 15.0, 98.0),  # consistent
        ("LAOS", 24.0, 103.0),  # in China -> other country
    ]
    d = pl.DataFrame(
        {
            ID_COL: range(len(rows)),
            "TGTCOUNTRY": [r[0] for r in rows],
            LAT: [r[1] for r in rows],
            LON: [r[2] for r in rows],
            "is_valid_coord": [True] * len(rows),
        }
    )
    ctx = ctx_of(cfg, d)
    c = {x.id: x for x in Q.check_country_vs_coords(ctx)}["consistency.country_vs_coordinates"]
    assert c.status == "warn"
    assert (c.affected, c.scope) == (3, 10)  # 2 other country + 1 wrong side; sea not judged
    assert "10.00% at sea" in c.observed
    t = {r["TGTCOUNTRY"]: r for r in ctx.tables["dq_country_vs_coords"].to_dicts()}
    assert t["LAOS"]["other_country_share"] == pytest.approx(2 / 3)
    assert t["NORTH VIETNAM"]["wrong_side_share"] == pytest.approx(0.5)
    assert t["SOUTH VIETNAM"]["at_sea_share"] == pytest.approx(0.5)
    assert t["CAMBODIA"]["consistent_share"] == 1.0
    assert sorted(c.examples.split(", ")) == ["#1", "#3", "#9"]


def test_country_check_is_skipped_without_boundaries(ingested: Settings, tmp_path: Path) -> None:
    cfg = edited(ingested, external_dir=tmp_path / "empty")
    cfg.quality.boundaries.enabled = True
    cfg.quality.boundaries.url = ""  # nothing cached and nothing to download
    d = pl.DataFrame({ID_COL: [0], "TGTCOUNTRY": ["LAOS"], LAT: [18.0], LON: [102.0]})
    d = d.with_columns(pl.lit(True).alias("is_valid_coord"))
    (c,) = Q.check_country_vs_coords(ctx_of(cfg, d))
    assert c.status == "skipped"


# =========================================================================== duplicates
def _rule_ready(clean: pl.DataFrame, cfg: Settings) -> pl.DataFrame:
    cols = {c for r in cfg.quality.duplicates for c in r.columns}
    return clean.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in cols))


def test_duplicate_rules_flag_cross_source_copies(ingested: Settings, clean: pl.DataFrame) -> None:
    ready = _rule_ready(clean, ingested).sort(ID_COL)
    other = pl.col("SOURCERECORD").replace_strict({"SEADAB": "CACTA6669"}, default="SEADAB")
    dup = copies(ready, 4).with_columns(  # the copies come from another source system
        pl.when(pl.int_range(pl.len()) >= ready.height).then(other).otherwise("SOURCERECORD")
        .alias("SOURCERECORD"),
        pl.when(pl.int_range(pl.len()) >= ready.height).then(pl.lit("COPY")).otherwise("TGTTYPE")
        .alias("TGTTYPE"),  # not an exact duplicate: only the rule columns agree
    )  # fmt: skip
    got = run(Q.check_uniqueness, ingested, dup)
    assert got["uniqueness.exact_duplicates"].status == "pass"
    for rule in ingested.quality.duplicates:
        c = got[f"uniqueness.rule.{rule.name}"]
        assert c.affected == 4, c
        assert c.scope == dup.height
        assert "4 spanning several source systems" in c.details
    side = pl.read_parquet(ingested.paths.quality_dir / "duplicates.parquet")
    faq = side.filter(pl.col("rule") == "thor_faq")
    assert faq.height == 8 and faq["cross_source"].all()
    assert set(faq.filter(pl.col("rank") == 1)[ID_COL]) == set(ready[ID_COL].head(4))
    # the join helper flags the later copy only, never the original
    flagged = with_duplicate_flags(dup.lazy(), ingested).collect()
    assert flagged["dup_thor_faq"].sum() == 4
    assert not flagged.filter(pl.col(ID_COL).is_in(ready[ID_COL].head(4).to_list()))[
        "dup_thor_faq"
    ].any()


def test_duplicate_rules_ignore_incomplete_records(ingested: Settings, clean: pl.DataFrame) -> None:
    """Two records without a callsign must not be 'equal' on the callsign (null != null)."""
    ready = _rule_ready(clean, ingested).sort(ID_COL)
    dup = copies(ready, 3).with_columns(pl.lit(None, pl.String).alias("CALLSIGN"))
    got = run(Q.check_uniqueness, ingested, dup)
    assert got["uniqueness.rule.thor_faq"].affected == 0
    assert got["uniqueness.rule.thor_faq"].scope == 0
    assert got["uniqueness.rule.relaxed_no_callsign"].affected == 3  # rule without callsign


def test_duplicate_groups_rank_and_size() -> None:
    lf = pl.LazyFrame(
        {
            ID_COL: [5, 2, 9, 7, 1],
            "A": ["x", "x", "x", "y", None],
            "B": [1, 1, 1, 2, 1],
            "S": ["s1", "s1", "s2", "s1", "s1"],
        }
    )
    g = Q.duplicate_groups(lf, "r", ["A", "B"], "S").collect().sort(ID_COL)
    assert g[ID_COL].to_list() == [2, 5, 9]
    assert g["group_id"].to_list() == [2, 2, 2]
    assert g["rank"].to_list() == [1, 2, 3]
    assert g["group_size"].to_list() == [3, 3, 3]
    assert g["cross_source"].all()


def _later(minutes: int) -> pl.Expr:
    t = pl.col("TIMEONTARGET")
    m = (t.str.slice(0, 2).cast(pl.Int32) * 60 + t.str.slice(2, 2).cast(pl.Int32) + minutes) % 1440
    return pl.format(
        "{}{}", (m // 60).cast(pl.String).str.zfill(2), (m % 60).cast(pl.String).str.zfill(2)
    )


def test_splink_finds_fuzzy_copies_the_exact_rule_misses(
    ingested: Settings, clean: pl.DataFrame
) -> None:
    """Exact and fuzzy copies are found, other rows of the same flight are not."""
    pytest.importorskip("splink")
    pool = _rule_ready(clean, ingested).sort(ID_COL)
    n_exact, n_fuzzy = 15, 40
    n_sib = min(300, pool.height)
    assert n_sib > n_exact + n_fuzzy
    top = int(pool[ID_COL].max()) + 1
    data = copies(copies(pool, n_exact + n_fuzzy), n_sib)  # copies get ids top, top+1, ...
    i = pl.int_range(pl.len())
    is_fuzzy = (i >= pool.height + n_exact) & (i < pool.height + n_exact + n_fuzzy)
    is_sib = i >= pool.height + n_exact + n_fuzzy
    odd = i % 2 == 1
    data = data.with_columns(  # fuzzy: ~100 m and 5 minutes off, the exact rule cannot see them
        pl.when(is_fuzzy).then(pl.col(LAT) + 0.001)
        .when(is_sib).then(pl.col(LAT) + pl.when(odd).then(0.3).otherwise(0.02))
        .otherwise(LAT).alias(LAT),
        pl.when(is_fuzzy).then(_later(5)).when(is_sib).then(_later(180))
        .otherwise("TIMEONTARGET").alias("TIMEONTARGET"),
        # siblings: another aircraft of the same flight, later, elsewhere, another load
        pl.when(is_sib).then(pl.col("NUMWEAPONSDELIVERED") + 7)
        .otherwise("NUMWEAPONSDELIVERED").alias("NUMWEAPONSDELIVERED"),
        pl.when(is_sib & odd).then(pl.lit("OTHER WEAPON"))
        .otherwise("WEAPONTYPE").alias("WEAPONTYPE"),
        pl.when(is_sib).then(pl.col("MISSIONID") + "9")
        .otherwise("MISSIONID").alias("MISSIONID"),
    )  # fmt: skip
    ctx = ctx_of(ingested, data)
    Q.check_uniqueness(ctx)  # writes the exact-rule flags the Splink pairs are compared with
    (c,) = Q.check_near_duplicates(ctx)
    assert c.status == "info", c
    pairs = pl.read_parquet(ingested.paths.quality_dir / "splink_pairs.parquet")
    assert (pairs["match_probability"] >= ingested.quality.splink.threshold).all()
    found = {
        (min(a, b), max(a, b)): caught
        for a, b, caught in pairs.select(
            f"{ID_COL}_l", f"{ID_COL}_r", "caught_by_exact_rule"
        ).iter_rows()
    }
    orig = [int(x) for x in pool[ID_COL].to_list()]
    exact = [(orig[k], top + k) for k in range(n_exact)]
    fuzzy = [(orig[k], top + k) for k in range(n_exact, n_exact + n_fuzzy)]
    sib = [(orig[k], top + n_exact + n_fuzzy + k) for k in range(n_sib)]
    assert sum(p in found for p in exact) >= 0.9 * n_exact
    assert all(found[p] for p in exact if p in found)  # the exact rule already has these
    hit = [p for p in fuzzy if p in found]
    assert len(hit) >= 0.9 * n_fuzzy, f"recall {len(hit) / n_fuzzy:.2f}; {c}"
    assert not any(found[p] for p in hit)  # ...but not these
    false = [p for p in sib if p in found]
    assert len(false) <= 0.05 * n_sib, f"{len(false)} siblings flagged; {c}"
    facts = ctx.facts["splink"]
    assert facts["pairs_beyond_exact_rules"] >= len(hit)
    assert facts["exact_pairs"] >= n_exact
    assert "thor_faq pairs" in facts["prior_from"]
    assert {"MISSIONID", "time_over_target", "distance"} <= set(facts["levels"])
    assert "WEAPONTYPE" not in facts["levels"]  # part of the block, not compared
    why = ctx.tables["dq_splink_beyond"]
    assert why["pairs"].sum() == facts["pairs_beyond_exact_rules"]
    assert why["differs_or_missing"].str.contains("distance|time_over_target").any()
    assert (ingested.paths.quality_dir / "splink_model.json").exists()
    assert "#" in c.examples


def test_splink_config_rejects_bad_m() -> None:
    from thor_synth.config import SplinkCfg

    with pytest.raises(ValueError, match="levels"):
        SplinkCfg(m={"time_over_target": [0.9, 0.1]})
    with pytest.raises(ValueError, match="sum to 1"):
        SplinkCfg(m={"WEAPONTYPE": [0.9, 0.2]})


# =========================================================================== coverage
def test_source_month_gap_is_found(ingested: Settings, base: pl.DataFrame) -> None:
    src = ingested.quality.source_column
    hole = (pl.col(src) == "CACTA6669") & (pl.col("year") == 1968) & (pl.col("month") == 5)
    ctx = ctx_of(ingested, base.filter(~hole))
    got = {c.id: c for c in Q.check_source_coverage(ctx)}
    gaps = ctx.tables["dq_source_gaps"]
    assert (
        gaps.filter(
            (pl.col(src) == "CACTA6669") & (pl.col("year") == 1968) & (pl.col("month") == 5)
        ).height
        == 1
    )
    assert got["coverage.source_gaps"].status == "warn"
    before = ctx_of(ingested, base)
    Q.check_source_coverage(before)
    assert before.tables["dq_source_gaps"].height == gaps.height - 1


def test_split_periods() -> None:
    low = [False, True, False, False, True, True, True, False, True, False]
    gaps, periods = Q.split_periods(list(range(10)), low, break_months=3)
    assert gaps == [1, 8]  # short silences inside a period
    assert periods == [(0, 3), (7, 9)]  # three silent months end a period
    gaps, periods = Q.split_periods(list(range(6)), [False, True, True, False, True, False], 3)
    assert (gaps, periods) == ([1, 2, 4], [(0, 5)])


def test_active_span_trims_stragglers() -> None:
    m = pl.DataFrame({"k": [0, 10, 11, 12, 13, 30], "rows": [1, 100, 100, 100, 100, 1]})
    assert Q.active_span(m, trim=0.01) == (10, 13)
    assert Q.active_span(m, trim=0.0) == (0, 30)


def test_monthly_gaps_come_from_ingest(ingested: Settings, base: pl.DataFrame) -> None:
    c = {x.id: x for x in Q.check_coverage(ctx_of(ingested, base))}["coverage.monthly_gaps"]
    assert c.status == "warn"
    assert "1970-03" in c.details and "1971-08" in c.details  # the fixture's planted gaps


# =========================================================================== accuracy
def _refs(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "references.yaml"
    p.write_text(body)
    return p


def test_tonnage_against_published_figures(
    ingested: Settings, base: pl.DataFrame, tmp_path: Path
) -> None:
    from thor_synth.describe import tonnage_expr

    laos = base.filter(pl.col("TGTCOUNTRY") == "LAOS").select(tonnage_expr(ingested).sum()).item()
    refs = _refs(
        tmp_path,
        f"""
tonnage:
  - {{country: LAOS, value: {laos * 2}, source: test}}          # data hold half: ratio 0.5
  - {{country: CAMBODIA, value: 1.0e9, source: test}}           # far off: ratio ~0
""",
    )
    cfg = edited(ingested, references_file=refs)
    got = run(Q.check_accuracy, cfg, base)
    assert got["accuracy.tonnage.LAOS"].status == "pass"
    assert "ratio 0.50" in got["accuracy.tonnage.LAOS"].observed
    assert got["accuracy.tonnage.CAMBODIA"].status == "warn"
    cfg.quality.data_fraction = 0.5  # the store holds half the export: published total halves
    got = run(Q.check_accuracy, cfg, base)
    assert "ratio 1.00" in got["accuracy.tonnage.LAOS"].observed


def test_tonnage_is_compared_within_the_published_years(
    ingested: Settings, base: pl.DataFrame, tmp_path: Path
) -> None:
    from thor_synth.describe import tonnage_expr

    laos = base.filter(pl.col("TGTCOUNTRY") == "LAOS")
    part = laos.filter(pl.col("year").is_between(1966, 1967)).select(tonnage_expr(ingested).sum())
    assert 0 < part.item() < laos.select(tonnage_expr(ingested).sum()).item()
    refs = _refs(
        tmp_path,
        f"""
tonnage:
  - {{country: LAOS, value: {part.item()}, years: [1966, 1967], source: test}}
""",
    )
    got = run(Q.check_accuracy, edited(ingested, references_file=refs), base)
    assert "ratio 1.00" in got["accuracy.tonnage.LAOS"].observed  # not the whole war


def test_published_counts(ingested: Settings, base: pl.DataFrame, tmp_path: Path) -> None:
    laos = base.filter(pl.col("TGTCOUNTRY") == "LAOS").height
    refs = _refs(
        tmp_path,
        f"""
counts:
  - {{name: rows, value: {base.height}, tolerance: 0.0001, source: test}}
  - {{name: four_more, value: {base.height - 4}, tolerance: 0.01, source: test}}
  - {{name: laos, value: {laos * 2}, where: "TGTCOUNTRY = 'LAOS'", source: test}}
  - {{name: other_layout, value: 10, where: "NO_SUCH_COLUMN = 'X' AND year > 1970", source: test}}
""",
    )
    cfg = edited(ingested, references_file=refs)
    ctx = ctx_of(cfg, base)
    got = {c.id: c for c in Q.check_accuracy(ctx)}
    assert got["accuracy.count.rows"].status == "pass"
    assert got["accuracy.count.four_more"].status == "pass"
    assert f"{base.height:,} vs {base.height - 4:,}" in got["accuracy.count.four_more"].observed
    assert (
        got["accuracy.count.laos"].status == "info"
    )  # half the published count: reported, no alarm
    assert "-50.00%)" in got["accuracy.count.laos"].observed
    assert "(+4; " in got["accuracy.count.four_more"].observed
    assert got["accuracy.count.other_layout"].status == "skipped"
    assert "NO_SUCH_COLUMN" in got["accuracy.count.other_layout"].details
    assert ctx.tables["dq_counts_vs_references"]["name"].to_list() == ["rows", "four_more", "laos"]
    cfg.quality.data_fraction = 0.5  # the store holds half the export: the published count halves
    got = run(Q.check_accuracy, cfg, base)
    assert got["accuracy.count.laos"].status == "pass"


def test_shipped_references_load() -> None:
    refs = Q.load_references(Path("config/references.yaml"))
    names = [c.name for c in refs.counts]
    assert len(names) == len(set(names)) and "rows" in names
    for c in refs.counts:
        if c.where:
            assert pl.sql_expr(c.where).meta.root_names()  # every condition parses
    assert all(t.years and t.years[0] <= t.years[1] for t in refs.tonnage)


# =========================================================================== load weights
def _weights(cfg: Settings, base: pl.DataFrame) -> tuple[Settings, pl.DataFrame]:
    """A store whose load weights are what they should be: count x unit weight."""
    c = cfg.model_copy(deep=True)
    c.quality.weights.min_rows = 50
    n, w = pl.col("NUMWEAPONSDELIVERED"), pl.col("WEAPONTYPEWEIGHT")
    ok = base.with_columns(
        pl.when((n > 0) & (w > 0))
        .then(n * w)
        .otherwise(None)
        .cast(pl.Int64)
        .alias("WEAPONSLOADEDWEIGHT")
    )
    return c, ok


WEIGHT_CHECKS = (
    "consistency.load_weight_trailing_zero",
    "consistency.load_weight_vs_count",
    "consistency.bomber_load.recorded",
    "consistency.bomber_load.count_x_unit",
)


def test_consistent_load_weights_pass(ingested: Settings, base: pl.DataFrame) -> None:
    cfg, ok = _weights(ingested, base)
    got = run(Q.check_weights, cfg, ok)
    assert set(got) == set(WEIGHT_CHECKS)
    for cid in WEIGHT_CHECKS:
        assert got[cid].status == "pass", got[cid]
    assert "median ratio 1.00" in got["consistency.load_weight_vs_count"].observed


def test_a_source_system_recorded_ten_times_too_heavy(
    ingested: Settings, base: pl.DataFrame
) -> None:
    cfg, ok = _weights(ingested, base)
    seadab = pl.col("SOURCERECORD") == "SEADAB"
    bad = ok.with_columns(
        pl.when(seadab)
        .then(pl.col("WEAPONSLOADEDWEIGHT") * 10)
        .otherwise(pl.col("WEAPONSLOADEDWEIGHT"))
        .alias("WEAPONSLOADEDWEIGHT")
    )
    hit = bad.filter(seadab & (pl.col("WEAPONSLOADEDWEIGHT") > 0)).height
    ctx = ctx_of(cfg, bad)
    got = {c.id: c for c in Q.check_weights(ctx)}
    zero, ratio = (
        got["consistency.load_weight_trailing_zero"],
        got["consistency.load_weight_vs_count"],
    )
    assert (zero.status, zero.affected) == ("warn", hit)
    assert "SEADAB: 100.00%" in zero.observed
    assert (ratio.status, ratio.affected) == ("warn", hit)
    assert "SEADAB: median ratio 10.00" in ratio.observed
    assert "CACTA6669: median ratio 1.00" in ratio.observed  # the other systems are not blamed
    t = ctx.tables["dq_weight_reconciliation"]
    assert t.filter(pl.col("source") == "SEADAB")["ratio_median"].item() == pytest.approx(10.0)


def test_a_bomber_cannot_carry_that(ingested: Settings, base: pl.DataFrame) -> None:
    cfg, ok = _weights(ingested, base)
    b52 = (pl.col("AIRCRAFT_ROOT") == "B52") & (pl.col("WEAPONSLOADEDWEIGHT") > 0)
    assert ok.filter(b52).height >= 5
    bad = where(ok, b52, 5, WEAPONSLOADEDWEIGHT=1_500_000, NUMOFACFT=3)  # 250 tons per aircraft
    got = run(Q.check_weights, cfg, bad)
    c = got["consistency.bomber_load.recorded"]
    assert (c.status, c.affected) == ("warn", 5)
    assert "AIRCRAFT_ROOT=B52" in c.examples
    assert got["consistency.bomber_load.count_x_unit"].status == "pass"  # the counts are untouched


def test_weight_checks_skip_without_the_columns(ingested: Settings, base: pl.DataFrame) -> None:
    cfg, ok = _weights(ingested, base)
    got = run(Q.check_weights, cfg, ok.drop("WEAPONSLOADEDWEIGHT"))
    assert [c.status for c in got.values()] == ["skipped"]
    few = cfg.model_copy(deep=True)
    few.quality.weights.min_rows = 10**6
    got = run(Q.check_weights, few, ok)
    assert got["consistency.load_weight_vs_count"].status == "skipped"
    off = cfg.model_copy(deep=True)
    off.quality.weights.enabled = False
    assert Q.check_weights(ctx_of(off, ok)) == []


def test_reported_gaps_are_corroborated(
    ingested: Settings, base: pl.DataFrame, tmp_path: Path
) -> None:
    refs = _refs(
        tmp_path,
        """
reported_gaps:
  - {start: "1970-03", end: "1970-03", claim: planted empty month, source: test}
  - {start: "1968-05", end: "1968-06", claim: not a gap, source: test}
  - {start: "1964-01", end: "1964-02", claim: before the first record, source: test}
""",
    )
    cfg = edited(ingested, references_file=refs)
    ctx = ctx_of(cfg, base)
    Q.check_coverage(ctx)  # provides the ingest and source-system gaps
    got = {c.id: c for c in Q.check_accuracy(ctx)}
    assert got["accuracy.reported_gap.1970-03"].status == "pass"
    assert got["accuracy.reported_gap.1968-05"].status == "warn"
    assert got["accuracy.reported_gap.1968-05"].observed.startswith("0/2")
    assert got["accuracy.reported_gap.1964-01"].status == "pass"  # no records at all


def test_glossaries(ingested: Settings, clean: pl.DataFrame, tmp_path: Path) -> None:
    known = (
        clean.filter(pl.col("WEAPONTYPE").is_not_null())
        .group_by("WEAPONTYPE")
        .agg(pl.col("WEAPONTYPEWEIGHT").first())
    )
    missing = "750LB GP M-117"
    gl = known.filter(pl.col("WEAPONTYPE") != missing).with_columns(
        pl.when(pl.col("WEAPONTYPE") == "500LB GP MK-82").then(999).otherwise("WEAPONTYPEWEIGHT")
        .alias("WEAPONTYPEWEIGHT")
    )  # fmt: skip
    path = tmp_path / "weapons.csv"
    gl.rename({"WEAPONTYPE": "Weapon Type", "WEAPONTYPEWEIGHT": "Weapon Type Weight"}).write_csv(
        path
    )
    cfg = edited(ingested, weapons_glossary=path, aircraft_glossary=tmp_path / "absent.csv")
    got = run(Q.check_glossaries, cfg, clean)
    c = got["accuracy.glossary.weapons"]
    assert c.status == "warn"
    assert c.affected == clean.filter(pl.col("WEAPONTYPE") == missing).height
    assert missing in c.details
    w = got["accuracy.glossary.weapon_weight"]
    assert w.status == "warn" and "500LB GP MK-82" in w.details
    assert got["accuracy.glossary.aircraft"].status == "skipped"


def test_glossaries_as_published(ingested: Settings, clean: pl.DataFrame, tmp_path: Path) -> None:
    """The public files: bare carriage returns, a Windows-1252 byte, F-4 where the data says F4."""
    kinds = ingested.quality.glossary_classes
    types = (
        clean.filter(pl.col("WEAPONTYPE").is_not_null())
        .group_by("WEAPONTYPE")
        .agg(pl.len().alias("n"), pl.col("WEAPONTYPECLASS").drop_nulls().mode().sort().first())
        .sort("n", "WEAPONTYPE", descending=[True, False])
    )
    doubled, moved = types.row(0, named=True), types.row(1, named=True)
    lines = [
        "WEAPON_ID,WEAPONTYPE,WEAPONTYPE_COMMON_NAME,WEAPON_CLASS,WEAPONTYPE_DESC,WEAPON_COUNT"
    ]
    for i, r in enumerate(types.to_dicts()):
        cls = kinds.get(r["WEAPONTYPECLASS"], r["WEAPONTYPECLASS"]) or "BOMB"
        cls = "SUPPORT" if r["WEAPONTYPE"] == moved["WEAPONTYPE"] and cls != "SUPPORT" else cls
        n = r["n"] * (2 if r["WEAPONTYPE"] == doubled["WEAPONTYPE"] else 1)
        lines.append(f'{i},"{r["WEAPONTYPE"].lower()}",name,{cls},"250\xa0lb, general purpose",{n}')
    weapons = tmp_path / "weapons.csv"
    weapons.write_bytes("\r".join(lines).encode("cp1252"))
    assert Q.read_glossary(weapons).height == types.height
    assert Q.read_glossary(weapons).columns[1] == "WEAPONTYPE"

    roots = clean.group_by("AIRCRAFT_ROOT").len().drop_nulls().sort("len", descending=True)
    absent, twice = roots.row(0, named=True), roots.row(1, named=True)

    def hyphen(root: str) -> str:  # A4 -> A-4, as the glossary writes it
        k = next((i for i, ch in enumerate(root) if ch.isdigit()), len(root))
        return f"{root[:k]}-{root[k:]}"

    lines = ["GLOSS_ID,VALIDATED_ROOT,AIRCRAFT_NAME,AC_MISSION_COUNT"]
    for i, r in enumerate(
        roots.filter(pl.col("AIRCRAFT_ROOT") != absent["AIRCRAFT_ROOT"]).to_dicts()
    ):
        row = f"{i},{hyphen(r['AIRCRAFT_ROOT'])},Some {r['AIRCRAFT_ROOT']} aircraft,{r['len']}"
        lines += [row] * (2 if r["AIRCRAFT_ROOT"] == twice["AIRCRAFT_ROOT"] else 1)
    aircraft = tmp_path / "aircraft.csv"
    aircraft.write_bytes("\r".join(lines).encode("cp1252"))

    cfg = edited(ingested, weapons_glossary=weapons, aircraft_glossary=aircraft)
    ctx = ctx_of(cfg, clean)
    got = {c.id: c for c in Q.check_glossaries(ctx)}
    assert got["accuracy.glossary.weapons"].status == "pass"  # lower case in the file
    counts = got["accuracy.glossary.weapons_counts"]
    assert (counts.affected, counts.scope) == (1, types.height)
    assert f"{doubled['n']:,} here, {2 * doubled['n']:,} in the glossary" in counts.details
    cls = got["accuracy.glossary.weapon_class"]
    assert cls.status == "info" and cls.affected == moved["n"]
    assert f"{moved['WEAPONTYPE']}: {moved['WEAPONTYPECLASS']} here, SUPPORT there" in cls.details
    assert "accuracy.glossary.weapon_weight" not in got  # this file has no weight column

    air = got["accuracy.glossary.aircraft"]
    assert air.status == "warn" and air.affected == absent["len"]
    assert "'VALIDATED_ROOT'" in air.details and absent["AIRCRAFT_ROOT"] in air.details
    assert "(0.00% of records are spelled as in the glossary)" in air.details
    assert got["accuracy.glossary.aircraft_counts"].affected == 0  # listed twice, counted once
    table = ctx.tables["dq_glossary_counts"].filter(pl.col("glossary") == "aircraft")
    assert table.filter(pl.col("listed") == 2)["glossary_key"].to_list() == [
        hyphen(twice["AIRCRAFT_ROOT"])
    ]

    sample = cfg.model_copy(deep=True)
    sample.quality.data_fraction = 0.01
    assert run(Q.check_glossaries, sample, clean)["accuracy.glossary.weapons_counts"].status == (
        "skipped"
    )
    aircraft.write_bytes(b"\x00\x01")
    assert run(Q.check_glossaries, cfg, clean)["accuracy.glossary.aircraft"].status == "skipped"


# =========================================================================== coordinate formats
FORMAT_CHECK = "validity.coord_format_precision"
DMS, GRID8 = "DDMMSSN DDDMMSSE", "##ABC11112222"


def test_coordinate_formats(ingested: Settings, clean: pl.DataFrame) -> None:
    assert run(Q.check_coord_formats, ingested, clean)[FORMAT_CHECK].status == "skipped"
    df = first(clean, 40, TGTORIGCOORDS="174230N1054618E", TGTORIGCOORDSFORMAT=DMS)
    df = first(df, 10, TGTORIGCOORDS="174000N1054600E")  # seconds 00 twice: given to the minute
    df = where(
        df,
        pl.col("TGTORIGCOORDSFORMAT").is_null(),
        20,
        TGTORIGCOORDS="49PCN09006700",  # an 8-digit grid reference that holds 6 digits
        TGTORIGCOORDSFORMAT=GRID8,
    )
    df = where(df, pl.col("TGTORIGCOORDSFORMAT").is_null(), 5, TGTORIGCOORDSFORMAT="SOMETHING ELSE")
    ctx = ctx_of(ingested, df)
    c = {c.id: c for c in Q.check_coord_formats(ctx)}[FORMAT_CHECK]
    assert c.status == "info" and (c.affected, c.scope) == (30, 60)
    assert "25.00% written to 1,868 m" in c.details and "allows 10 m" in c.details
    assert f"{clean.height - 60:,} coordinates have no format" in c.details
    t = {r["format"]: r for r in ctx.tables["dq_coord_precision"].to_dicts()}
    assert (t[DMS]["records"], t[DMS]["coarser_share"]) == (40, 0.25)
    assert t[DMS]["precision_m"] == pytest.approx(31.133) and t[GRID8]["coarser_share"] == 1.0
    assert t["SOMETHING ELSE"]["precision_m"] is None
    no_column = clean.drop("TGTORIGCOORDSFORMAT")
    assert run(Q.check_coord_formats, ingested, no_column)[FORMAT_CHECK].status == "skipped"
    assert FORMAT_CHECK in run(Q.check_validity, ingested, df)


# =========================================================================== Cambodia sites
def write_sites(path: Path, rows: pl.DataFrame, north_deg: float = 0.0, days: int = 0) -> Path:
    """Rows as the Cambodia file gives them: DATE with a clock time, LAT, LON."""
    rows.select(
        (pl.col("MSNDATE") + dt.timedelta(days=days)).dt.strftime("%Y/%m/%d 00:00:00.000").alias("DATE"),
        (pl.col(LAT) + north_deg).alias("LAT"),
        pl.col(LON).alias("LON"),
        pl.lit("F4").alias("AIRCRAFT"),
    ).write_csv(path)  # fmt: skip
    return path


def test_nearest_same_day() -> None:
    a = (np.array([10, 10, 11]), np.array([12.0, 12.0, 12.0]), np.array([105.0, 106.0, 105.0]))
    b = (np.array([10, 10, 12]), np.array([12.0, 12.009, 12.0]), np.array([105.5, 106.0, 105.0]))
    km, i = Q.nearest_same_day(a, b)
    assert i.tolist()[:2] == [0, 1]  # the nearest record of the day, however far
    assert km[0] == pytest.approx(54.4, abs=0.1) and km[1] == pytest.approx(1.0, abs=0.01)
    assert np.isinf(km[2])  # the same spot a day later is another strike
    none = (np.array([]), np.array([]), np.array([]))
    assert np.isinf(Q.nearest_same_day(a, none)[0]).all()
    assert Q.nearest_same_day(none, b)[0].size == 0


def test_cambodia_sites(ingested: Settings, clean: pl.DataFrame, tmp_path: Path) -> None:
    assert Q.check_cambodia_sites(ctx_of(ingested, clean)) == []  # off in the fixture profile
    ingested = ingested.model_copy(deep=True)
    ingested.quality.cambodia_sites.enabled = True
    key = ["MSNDATE", LAT, LON]
    cam = clean.filter(pl.col("TGTCOUNTRY") == "CAMBODIA")
    listed = cam.head(60)
    # 15 of those strikes carry another country in the record
    moved = listed.head(15).select(key).unique()
    df = clean.join(moved.with_columns(pl.lit(True).alias("__moved")), on=key, how="left").with_columns(
        pl.when(pl.col("__moved")).then(pl.lit("LAOS")).otherwise("TGTCOUNTRY").alias("TGTCOUNTRY")
    ).drop("__moved")  # fmt: skip
    n_moved = listed.join(moved, on=key, how="semi").height
    still = df.filter(pl.col("TGTCOUNTRY") == "CAMBODIA")
    in_file = still.join(listed.select(key).unique(), on=key, how="semi").height

    cfg = edited(ingested, cambodia_sites=write_sites(tmp_path / "sites.csv", listed, 0.001))
    ctx = ctx_of(cfg, df)
    got = {c.id: c for c in Q.check_cambodia_sites(ctx)}
    found = got["accuracy.cambodia_sites.found"]
    assert found.status == "pass" and (found.affected, found.scope) == (0, 60)
    assert "(median distance 111 m)" in found.observed  # a thousandth of a degree north
    country = got["accuracy.cambodia_sites.country"]
    assert (country.affected, country.scope) == (n_moved, 60) and "LAOS" in country.details
    back = got["accuracy.cambodia_sites.records"]
    assert (back.scope, back.scope - back.affected) == (still.height, in_file)
    by_year = ctx.tables["dq_cambodia_sites"]
    assert by_year["sites"].sum() == 60 and by_year["records"].sum() == still.height
    assert ctx.facts["cambodia_sites"]["found"] == 60

    # the same sites a day later, or three kilometres north, are not in the record
    for name, kw in (("late.csv", {"days": 1}), ("far.csv", {"north_deg": 0.03})):
        miss = edited(ingested, cambodia_sites=write_sites(tmp_path / name, listed, **kw))
        c = run(Q.check_cambodia_sites, miss, df)["accuracy.cambodia_sites.found"]
        assert c.status == "warn" and c.affected > 50, name

    def status(cfg: Settings) -> str:
        return run(Q.check_cambodia_sites, cfg, df)["accuracy.cambodia_sites.found"].status

    assert status(edited(ingested, cambodia_sites=tmp_path / "absent.csv")) == "skipped"
    sample = cfg.model_copy(deep=True)
    sample.quality.data_fraction = 0.01
    assert status(sample) == "skipped"  # a sample holds a share of the records
    (tmp_path / "other.csv").write_text("a,b\n1,2\n")
    assert status(edited(ingested, cambodia_sites=tmp_path / "other.csv")) == "skipped"


# =========================================================================== drift
def test_psi() -> None:
    a = pl.Series([100, 100, 100]).to_numpy()
    assert Q.psi(a, a) == pytest.approx(0.0)
    assert Q.psi(a, pl.Series([10, 100, 300]).to_numpy()) > 0.25


def test_drift_flags_a_regime_change(ingested: Settings, clean: pl.DataFrame) -> None:
    shifted = clean.with_columns(
        pl.when(pl.col("year") >= 1972).then(pl.lit("USMC")).otherwise("MILSERVICE")
        .alias("MILSERVICE")
    )  # fmt: skip
    c = run(Q.check_drift, ingested, shifted)["drift.psi.MILSERVICE"]
    assert "1971->1972" in c.details


# =========================================================================== contract
def test_contract_accepts_clean_partitions(ingested: Settings) -> None:
    batches = list(Q.contract_batches(ingested))
    assert len(batches) == 1  # 119 small partitions validated in one call
    assert batches[0].height == scan_thor(ingested).select(pl.len()).collect().item()
    assert Q.validate_contract(ingested, batches).height == 0


def test_contract_batches_respect_the_row_budget(ingested: Settings) -> None:
    cfg = ingested.model_copy(deep=True)
    cfg.quality.contract_batch_rows = 100
    sizes = [b.height for b in Q.contract_batches(cfg)]
    assert sum(sizes) == scan_thor(ingested).select(pl.len()).collect().item()
    assert len(sizes) > 10 and max(sizes) <= 100 + 40  # a batch closes before it overflows


def test_contract_reports_each_violation(ingested: Settings, base: pl.DataFrame) -> None:
    bad = (
        first(base, 2, **{LAT: 95.0})
        .pipe(lambda d: where(d, pl.int_range(pl.len()) >= 10, 1, campaign_phase="bogus"))
        .pipe(lambda d: where(d, pl.int_range(pl.len()) >= 20, 3, MSNDATE=None))
        .pipe(lambda d: where(d, pl.int_range(pl.len()) >= 30, 1, NUMOFACFT=-4))
        .pipe(_dup_record_id)
    )
    res = Q.validate_contract(ingested, [bad])
    by_col = {r["column"]: r["failures"] for r in res.to_dicts()}
    assert by_col[LAT] == 2
    assert by_col["campaign_phase"] == 1
    assert by_col["MSNDATE"] == 3
    assert by_col["NUMOFACFT"] == 1
    assert by_col[ID_COL] >= 1  # pandera reports every row of a repeated value


# =========================================================================== whole stage
@pytest.fixture(scope="module")
def suite(ingested: Settings) -> Q.Suite:
    out = Q.run(ingested, force=True)
    assert out is not None
    return out


def test_no_check_raises(suite: Q.Suite) -> None:
    raised = [c for c in suite.checks if c.details.startswith("check raised")]
    assert not raised, raised


def test_suite_shape(suite: Q.Suite) -> None:
    ids = [c.id for c in suite.checks]
    assert len(ids) == len(set(ids))
    assert len(ids) >= 60
    assert {c.dimension for c in suite.checks} == set(Q.DIMENSIONS)
    assert {c.status for c in suite.checks} <= set(Q.STATUS_ORDER)
    for c in suite.checks:
        if c.status == "fail":
            assert c.severity == "error", c
        if c.affected is not None and c.scope:
            assert 0 <= c.affected <= c.scope, c


def test_error_severity_checks_pass_on_the_fixture(suite: Q.Suite) -> None:
    """The fixture is messy, but nothing the pipeline relies on may be broken."""
    assert not [c for c in suite.checks if c.status == "fail"]


def test_fixture_defects_are_reported(suite: Q.Suite) -> None:
    got = {c.id: c for c in suite.checks}
    assert got["validity.coords_in_bbox"].status == "warn"  # 0/0 and out-of-box coordinates
    assert got["validity.quarantined_dates"].affected == 3  # 3 unparseable dates
    assert got["coverage.monthly_gaps"].status == "warn"


def test_stage_outputs(suite: Q.Suite, ingested: Settings) -> None:
    t, rep = ingested.paths.tables_dir, ingested.paths.reports_dir
    checks = pl.read_csv(t / "dq_checks.csv")
    assert checks.height == len(suite.checks)
    assert {"id", "dimension", "status", "severity", "observed", "expected"} <= set(checks.columns)
    md = (rep / "data_quality.md").read_text(encoding="utf-8")
    for c in suite.checks:
        assert f"`{c.id}`" in md
    assert (ingested.paths.figures_dir / "dq_source_coverage.png").exists()
    assert (ingested.paths.quality_dir / "duplicates.parquet").exists()
    summary = json.loads((t / "dq_summary.json").read_text())
    assert summary["counts"] == suite.counts()
    assert Q.run(ingested, force=False) is None  # idempotent: up to date, skipped


def test_exit_code_follows_fail_on(ingested: Settings) -> None:
    def suite_of(*statuses: str) -> Q.Suite:
        checks = [Q.Check(f"c{i}", "schema", "t", "error", s) for i, s in enumerate(statuses)]
        return Q.Suite(checks, {}, {}, {})

    cfg = ingested.model_copy(deep=True)
    cfg.quality.fail_on = "never"
    assert Q.exit_code(cfg, suite_of("fail")) == 0
    cfg.quality.fail_on = "error"
    assert Q.exit_code(cfg, suite_of("pass", "warn")) == 0
    assert Q.exit_code(cfg, suite_of("pass", "fail")) == 1
    cfg.quality.fail_on = "warn"
    assert Q.exit_code(cfg, suite_of("pass", "warn")) == 1
    assert Q.exit_code(cfg, suite_of("pass", "info", "skipped")) == 0


def test_cli_fail_on(ingested: Settings, suite: Q.Suite) -> None:
    from typer.testing import CliRunner

    from thor_synth.cli import app

    p = ingested.paths
    args = [
        "-c", str(Path(__file__).parents[1] / "config" / "fixture.yaml"),
        "-s", f"paths.raw_csv={p.raw_csv.as_posix()}",
        "-s", f"paths.interim_dir={p.interim_dir.as_posix()}",
        "-s", f"paths.processed_dir={p.processed_dir.as_posix()}",
        "-s", f"paths.reports_dir={p.reports_dir.as_posix()}",
        "-s", f"paths.docs_dir={p.docs_dir.as_posix()}",
        "-s", f"paths.log_dir={p.log_dir.as_posix()}",
    ]  # fmt: skip
    runner = CliRunner()
    assert runner.invoke(app, [*args, "quality", "--fail-on", "error"]).exit_code == 0
    assert runner.invoke(app, [*args, "quality", "--fail-on", "warn"]).exit_code == 1
    assert runner.invoke(app, [*args, "quality", "--fail-on", "sometimes"]).exit_code != 0
