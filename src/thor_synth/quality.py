"""Data-quality checks for the processed THOR store (``thor quality``).

Every check is a small, documented test with an explicit rule and threshold (all in
``config/default.yaml`` under ``quality``), grouped by the usual data-quality dimensions:

* **schema**       - expected columns, inferred dtypes, a pandera contract, empty/constant columns
* **completeness** - null shares, null-share jumps between years, completeness by source system
* **validity**     - ranges, placeholders ("magic numbers"), clock-time format, domains, dates
* **consistency**  - functional dependencies, derived columns, datums, missions, countries vs
                     coordinates (Natural Earth boundaries), period-of-day vs clock time
* **uniqueness**   - keys, exact duplicates, three rule-based duplicate definitions and
                     probabilistic near-duplicates (Splink) on a sample of months
* **coverage**     - monthly gaps, gaps per source system, clock-time and day heaping
* **accuracy**     - comparison with published figures and reported gaps
  (``config/references.yaml``), with the THOR glossaries and with another copy of the
  Cambodia strikes when those files are available (``scripts/fetch_data.py``)
* **drift**        - population stability between consecutive years

A check never changes the data. Duplicates are *flagged* in a side table
(``data/processed/quality/duplicates.parquet``) so that originals stay untouched; use
:func:`thor_synth.io.with_duplicate_flags` to join the flags when an analysis needs them.

Statuses: ``pass``; ``warn`` / ``fail`` (rule violated; ``fail`` only for error-severity
checks); ``info`` (descriptive, no threshold); ``skipped`` (column, file or library missing).
"""

from __future__ import annotations

import datetime as dt
import io
import itertools
import json
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict

from thor_synth import plotting
from thor_synth.config import OUT_OF_RANGE_PHASE, Settings, Severity
from thor_synth.geo import (
    COORD_FORMATS,
    KM_PER_DEGREE,
    ORIG_COORDS_COL,
    ORIG_FORMAT_COL,
    boundary_file,
    coord_coarser_expr,
    country_masks,
    country_status,
    haversine_km,
    haversine_km_expr,
)
from thor_synth.io import (
    ID_COL,
    list_partitions,
    mark_stage,
    rel,
    scan_partition,
    scan_thor,
    stage_done,
    timed,
    write_json,
    write_table,
)

STAGE = "quality"
DIMENSIONS = [
    "schema",
    "completeness",
    "validity",
    "consistency",
    "uniqueness",
    "coverage",
    "accuracy",
    "drift",
]
Status = Literal["pass", "warn", "fail", "info", "skipped"]
STATUS_ORDER = {"fail": 0, "warn": 1, "info": 2, "skipped": 3, "pass": 4}


# --------------------------------------------------------------------------- results
@dataclass
class Check:
    id: str
    dimension: str
    title: str
    severity: Severity
    status: Status
    observed: str = ""
    expected: str = ""
    affected: int | None = None
    scope: int | None = None
    details: str = ""
    examples: str = ""

    @property
    def share(self) -> float | None:
        if self.affected is None or not self.scope:
            return None
        return self.affected / self.scope


def judge(ok: bool, severity: Severity) -> Status:
    """``pass`` when the rule holds, otherwise the status implied by the severity."""
    if ok:
        return "pass"
    return {"error": "fail", "warn": "warn", "info": "info"}[severity]


def skipped(cid: str, dim: str, title: str, reason: str) -> Check:
    return Check(cid, dim, title, "info", "skipped", details=reason)


def pct(x: float | None, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if 0 < abs(x) < 10 ** -(digits + 2):
        return f"<{10**-(digits):.{digits}f}%"
    return f"{x:.{digits}%}"


def num(x: float | int | None) -> str:
    if x is None:
        return "n/a"
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.3g}"


def _c(q: pl.LazyFrame) -> pl.DataFrame:
    return q.collect(engine="streaming")


def _num(col: str) -> pl.Expr:
    """Column as Float64 whatever dtype ingest inferred (an all-null column is a String)."""
    return pl.col(col).cast(pl.Float64, strict=False)


# --------------------------------------------------------------------------- context
@dataclass
class Ctx:
    cfg: Settings
    lf: pl.LazyFrame
    names: list[str]
    n: int
    tables: dict[str, pl.DataFrame] = field(default_factory=dict)
    figures: dict[str, Path] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def q(self):
        return self.cfg.quality

    def missing(self, *cols: str | None) -> list[str]:
        return [c for c in cols if c and c not in self.names]

    def examples(self, lf: pl.LazyFrame, cols: list[str]) -> str:
        """A few concrete examples (RECORD_ID + values) of a finding, for the report."""
        k = self.q.examples
        cols = [c for c in cols if c in self.names and c != ID_COL]
        df = _c(lf.select([ID_COL, *cols]).head(k))
        parts = []
        for r in df.iter_rows(named=True):
            vals = ", ".join(f"{c}={r[c]}" for c in cols)
            parts.append(f"#{r[ID_COL]} ({vals})" if vals else f"#{r[ID_COL]}")
        return "; ".join(parts)


@dataclass
class Suite:
    """Checks plus the side outputs they produced (tables, figures, facts)."""

    checks: list[Check]
    tables: dict[str, pl.DataFrame]
    figures: dict[str, Path]
    facts: dict[str, Any]

    def frame(self) -> pl.DataFrame:
        return pl.DataFrame([asdict(c) for c in self.checks], infer_schema_length=None)

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(STATUS_ORDER, 0)
        for c in self.checks:
            out[c.status] += 1
        return out


# --------------------------------------------------------------------------- references
class TonnageRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    country: str
    value: float
    unit: str = "tons"
    period: str = ""
    claim: str = ""
    source: str
    url: str = ""
    verified: bool = False
    expected_ratio: tuple[float, float] = (0.2, 1.25)
    years: tuple[int, int] | None = None  # first and last year the figure covers


class CountRef(BaseModel):
    """A record count someone else reports for the same file."""

    model_config = ConfigDict(extra="forbid")
    name: str
    value: float
    where: str | None = None  # SQL condition on the processed columns; None = every record
    tolerance: float = 0.05  # relative difference still called agreement
    claim: str = ""
    source: str
    url: str = ""
    verified: bool = False


class GapRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: str  # YYYY-MM
    end: str
    claim: str
    source: str
    url: str = ""
    verified: bool = False


class References(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tonnage: list[TonnageRef] = []
    counts: list[CountRef] = []
    reported_gaps: list[GapRef] = []


def load_references(path: Path) -> References:
    if not Path(path).exists():
        return References()
    with open(path, encoding="utf-8") as fh:
        return References.model_validate(yaml.safe_load(fh) or {})


def _months(start: str, end: str) -> list[tuple[int, int]]:
    y0, m0 = (int(x) for x in start.split("-"))
    y1, m1 = (int(x) for x in end.split("-"))
    out = []
    while (y0, m0) <= (y1, m1):
        out.append((y0, m0))
        y0, m0 = (y0 + 1, 1) if m0 == 12 else (y0, m0 + 1)
    return out


# =========================================================================== schema
def check_schema(ctx: Ctx) -> list[Check]:
    from thor_synth.ingest import EXPECTED_COLUMNS

    dim, out = "schema", []
    missing = [c for c in EXPECTED_COLUMNS if c not in ctx.names]
    out.append(
        Check(
            "schema.expected_columns",
            dim,
            "Columns the pipeline relies on are present",
            "error",
            judge(not missing, "error"),
            observed=f"{len(EXPECTED_COLUMNS) - len(missing)}/{len(EXPECTED_COLUMNS)} present",
            expected="all present",
            affected=len(missing),
            scope=len(EXPECTED_COLUMNS),
            details=("missing: " + ", ".join(missing)) if missing else "",
        )
    )

    # dtypes vs the types inferred (and documented) by `thor ingest`
    summ = ctx.cfg.paths.tables_dir / "ingest_summary.json"
    if summ.exists():
        kinds = json.loads(summ.read_text()).get("column_types", {})
        want = {"string": pl.String, "int": pl.Int64, "float": pl.Float64, "date": pl.Date}
        schema = ctx.lf.collect_schema()
        bad = [
            f"{c}: {schema[c]} (inferred {k})"
            for c, k in kinds.items()
            if c in schema and k in want and schema[c] != want[k]
        ]
        out.append(
            Check(
                "schema.dtypes_match_inference",
                dim,
                "Stored dtypes match the types inferred at ingest",
                "error",
                judge(not bad, "error"),
                observed=f"{len(bad)} mismatches",
                expected="0",
                affected=len(bad),
                scope=len(kinds),
                details="; ".join(bad[:10]),
            )
        )
    else:
        out.append(
            skipped(
                "schema.dtypes_match_inference",
                dim,
                "Stored dtypes match the types inferred at ingest",
                "ingest_summary.json not found",
            )
        )

    # empty and constant columns (one pass over every column)
    stats = _c(
        ctx.lf.select(
            [pl.col(c).null_count().alias(f"n|{c}") for c in ctx.names]
            + [pl.col(c).drop_nulls().n_unique().alias(f"u|{c}") for c in ctx.names]
        )
    ).row(0, named=True)
    nulls = {c: stats[f"n|{c}"] for c in ctx.names}
    uniques = {c: stats[f"u|{c}"] for c in ctx.names}
    ctx.facts["null_counts"] = nulls
    empty = [c for c in ctx.names if nulls[c] == ctx.n]
    const = [c for c in ctx.names if uniques[c] == 1 and nulls[c] < ctx.n]
    out.append(
        Check(
            "schema.empty_columns",
            dim,
            "Columns that are entirely null (no information in this export)",
            "info",
            "info",
            observed=f"{len(empty)} columns",
            affected=len(empty),
            scope=len(ctx.names),
            details=", ".join(empty),
        )
    )
    out.append(
        Check(
            "schema.constant_columns",
            dim,
            "Columns with a single non-null value",
            "info",
            "info",
            observed=f"{len(const)} columns",
            affected=len(const),
            scope=len(ctx.names),
            details=", ".join(f"{c}" for c in const),
        )
    )
    return out


def contract(cfg: Settings, schema: pl.Schema, name: str = "thor_processed"):
    """Pandera contract for a THOR frame, built from its (runtime-inferred) schema.

    The contract encodes what downstream code relies on: dtypes, non-null keys, a unique
    ``RECORD_ID``, physically possible coordinates, non-negative counts and closed domains
    (period of day, campaign phase, weapon class, month). Plausibility rules with thresholds
    (ranges, placeholders, clock times) are separate checks, so a dirty-but-legal value does
    not break the contract.
    """
    import pandera.polars as pa

    ic, q = cfg.ingest, cfg.quality
    non_null = {ID_COL, ic.date_column, "year", "month", "is_valid_coord", "campaign_phase"}
    cols: dict[str, Any] = {}
    for col, dtype in schema.items():
        checks = []
        if col == ic.lat_column:
            checks.append(pa.Check.in_range(-90.0, 90.0))
        elif col == ic.lon_column:
            checks.append(pa.Check.in_range(-180.0, 180.0))
        if col in q.ranges and dtype.is_numeric():
            checks.append(pa.Check.ge(0))
        if col in ic.allowed_values:
            checks.append(pa.Check.isin(ic.allowed_values[col]))
        if col == "campaign_phase":
            checks.append(pa.Check.isin([*cfg.phases.ids, OUT_OF_RANGE_PHASE]))
        if col == "WEAPONTYPECLASS":
            checks.append(pa.Check.isin(cfg.weapon_classes.classes))
        if col == "month":
            checks.append(pa.Check.in_range(1, 12))
        if col == "year":
            checks.append(pa.Check.in_range(q.date_range[0].year, q.date_range[1].year))
        cols[col] = pa.Column(
            dtype, checks=checks, nullable=col not in non_null, unique=col == ID_COL
        )
    return pa.DataFrameSchema(cols, strict=False, name=name)


def validate_contract(
    cfg: Settings, frames: Iterable[pl.DataFrame], name: str = "thor_processed"
) -> pl.DataFrame:
    """Validate frames against :func:`contract`; one row per (column, check) with failures.

    ``frames`` may be a generator, so only one partition is in memory at a time.
    """
    import pandera.polars as pa

    rows: list[dict[str, Any]] = []
    schema = None
    for df in frames:
        if schema is None:
            schema = contract(cfg, df.schema, name)
        try:
            schema.validate(df, lazy=True)
        except pa.errors.SchemaErrors as e:
            fc = e.failure_cases
            agg = fc.group_by(["column", "check"]).agg(
                pl.len().alias("failures"),
                pl.col("failure_case").cast(pl.String).head(3).alias("examples"),
            )
            rows.extend(agg.to_dicts())
    if not rows:
        return pl.DataFrame(
            schema={
                "column": pl.String,
                "check": pl.String,
                "failures": pl.Int64,
                "examples": pl.String,
            }
        )
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:  # one entry per (column, check) over all partitions
        m = merged.setdefault(
            (r["column"], r["check"]),
            {"column": r["column"], "check": r["check"], "failures": 0, "examples": []},
        )
        m["failures"] += r["failures"]
        m["examples"] += [str(x) for x in r["examples"] if str(x) not in m["examples"]]
    return pl.DataFrame(
        [{**m, "examples": ", ".join(m["examples"][:3])} for m in merged.values()]
    ).sort(["failures", "column", "check"], descending=[True, False, False])


def contract_batches(cfg: Settings) -> Iterable[pl.DataFrame]:
    """The store in batches of whole partitions, at most ``contract_batch_rows`` rows each.

    Validation has a fixed cost per call, so tiny partitions are grouped; a large partition
    is validated on its own (or on a sample of ``contract_partition_sample`` rows).
    """
    q = cfg.quality
    batch: list[pl.DataFrame] = []
    rows = 0
    for y, m, pdir in list_partitions(cfg.paths.thor_dir):
        df = _c(scan_partition(pdir, y, m))
        if q.contract_partition_sample and df.height > q.contract_partition_sample:
            df = df.sample(q.contract_partition_sample, seed=cfg.seed)
        if batch and rows + df.height > q.contract_batch_rows:
            yield pl.concat(batch, how="vertical_relaxed")
            batch, rows = [], 0
        batch.append(df)
        rows += df.height
    if batch:
        yield pl.concat(batch, how="vertical_relaxed")


def check_contract(ctx: Ctx) -> list[Check]:
    title = "Pandera contract (dtypes, non-null keys, domains, physical ranges)"
    try:
        import pandera.polars  # noqa: F401
    except ImportError:
        return [skipped("schema.contract", "schema", title, "pandera not installed")]
    with timed("pandera contract"):
        res = validate_contract(ctx.cfg, contract_batches(ctx.cfg))
    ctx.tables["dq_contract_failures"] = res
    total = int(res["failures"].sum()) if res.height else 0
    return [
        Check(
            "schema.contract",
            "schema",
            title,
            "error",
            judge(total == 0, "error"),
            observed=f"{total:,} failing values in {res.height} column checks",
            expected="0",
            affected=total,
            scope=ctx.n,
            details="; ".join(
                f"{r['column']} {r['check']}: {r['failures']:,}" for r in res.head(8).to_dicts()
            ),
            examples="; ".join(f"{r['column']}: {r['examples']}" for r in res.head(3).to_dicts()),
        )
    ]


# =========================================================================== completeness
def check_completeness(ctx: Ctx) -> list[Check]:
    dim, out, q = "completeness", [], ctx.q
    nulls = ctx.facts.get("null_counts") or {}
    for col, limit in q.max_null_share.items():
        cid = f"completeness.null_share.{col}"
        title = f"Null share of {col}"
        if col not in ctx.names:
            out.append(skipped(cid, dim, title, f"column {col} not in data"))
            continue
        n_null = nulls.get(col)
        if n_null is None:
            n_null = _c(ctx.lf.select(pl.col(col).null_count())).item()
        share = n_null / ctx.n if ctx.n else 0.0
        out.append(
            Check(
                cid,
                dim,
                title,
                "error" if limit == 0 else "warn",
                judge(share <= limit, "error" if limit == 0 else "warn"),
                observed=pct(share),
                expected=f"<= {pct(limit, 0)}",
                affected=n_null,
                scope=ctx.n,
            )
        )

    # null-share jumps between years (a coding change or a missing source field)
    cols = [c for c in q.max_null_share if c in ctx.names]
    if cols and "year" in ctx.names:
        by_year = _c(
            ctx.lf.group_by("year")
            .agg([pl.col(c).is_null().mean().alias(c) for c in cols] + [pl.len().alias("rows")])
            .sort("year")
        )
        ctx.tables["dq_null_share_by_year"] = by_year
        jumps = []
        for c in cols:
            med = by_year[c].median()
            for y, v in zip(by_year["year"], by_year[c], strict=True):
                if abs(v - med) > q.null_jump:
                    jumps.append(f"{c} {y}: {pct(v, 0)} (median {pct(med, 0)})")
        out.append(
            Check(
                "completeness.null_share_jumps",
                dim,
                "Years whose null share departs from the column's median",
                "warn",
                judge(not jumps, "warn"),
                observed=f"{len(jumps)} column-years",
                expected=f"|share - median| <= {pct(q.null_jump, 0)}",
                affected=len(jumps),
                scope=len(cols) * by_year.height,
                details="; ".join(jumps[:12]),
            )
        )

    # completeness by source system: the record is a merge of several systems
    src = q.source_column
    if src and src in ctx.names:
        keys = [c for c in ctx.names if c not in {ID_COL, src}]
        by_src = _c(
            ctx.lf.group_by(src)
            .agg([pl.len().alias("rows")] + [pl.col(c).is_null().mean().alias(c) for c in keys])
            .sort(["rows", src], descending=[True, False])
        )
        ctx.tables["dq_null_share_by_source"] = by_src
        # columns filled by one source only (a source-specific field, not a random gap)
        exclusive = [
            c for c in keys if (by_src[c] < 0.5).sum() == 1 and (by_src[c] > 0.99).sum() >= 1
        ]
        spread = {c: float(by_src[c].max() - by_src[c].min()) for c in keys}
        worst = sorted(spread.items(), key=lambda kv: -kv[1])[:6]
        out.append(
            Check(
                "completeness.by_source",
                dim,
                f"Completeness differs between source systems ({src})",
                "info",
                "info",
                observed=f"{by_src.height} sources; {len(exclusive)} columns filled by one source only",
                details="largest spread: "
                + "; ".join(f"{c} {pct(v, 0)}" for c, v in worst)
                + (f". One-source columns: {', '.join(exclusive[:10])}" if exclusive else ""),
            )
        )
        fig = fig_null_by_source(by_src, src, [c for c in q.max_null_share if c in keys], ctx)
        if fig:
            ctx.figures["null_by_source"] = fig
    return out


# =========================================================================== validity
def _hhmm(col: str) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    s = pl.col(col).str.strip_chars()
    fmt = s.str.contains(r"^\d{4}$")
    hh = s.str.slice(0, 2).cast(pl.Int32, strict=False)
    mm = s.str.slice(2, 2).cast(pl.Int32, strict=False)
    return fmt, hh, mm


def check_validity(ctx: Ctx) -> list[Check]:
    dim, out, q, ic = "validity", [], ctx.q, ctx.cfg.ingest
    date = ic.date_column

    # dates
    if date in ctx.names:
        lo, hi = q.date_range
        r = _c(
            ctx.lf.select(
                pl.col(date).min().alias("min"),
                pl.col(date).max().alias("max"),
                (~pl.col(date).is_between(lo, hi)).sum().alias("bad"),
            )
        ).row(0, named=True)
        out.append(
            Check(
                "validity.date_range",
                dim,
                "Mission dates inside the conflict window",
                "error",
                judge(r["bad"] == 0, "error"),
                observed=f"{r['min']} .. {r['max']}",
                expected=f"{lo} .. {hi}",
                affected=r["bad"],
                scope=ctx.n,
            )
        )
    qdir = ctx.cfg.paths.quarantine_dir
    quarantined = (
        _c(pl.scan_parquet(qdir / "*.parquet").select(pl.len())).item()
        if qdir.exists() and any(qdir.glob("*.parquet"))
        else 0
    )
    out.append(
        Check(
            "validity.quarantined_dates",
            dim,
            "Rows quarantined at ingest because the date could not be parsed",
            "info",
            "info",
            observed=f"{quarantined:,} rows",
            affected=quarantined,
            scope=ctx.n + quarantined,
            details=f"kept in {rel(qdir, ctx.cfg.paths.reports_dir)} with the raw date string",
        )
    )

    # coordinates
    lat, lon = ic.lat_column, ic.lon_column
    if not ctx.missing(lat, lon):
        r = _c(
            ctx.lf.select(
                (pl.col(lat).is_not_null() & pl.col(lon).is_not_null()).sum().alias("present"),
                (~pl.col(lat).is_between(-90, 90) | ~pl.col(lon).is_between(-180, 180))
                .sum()
                .alias("impossible"),
                ((pl.col(lat) == 0) & (pl.col(lon) == 0)).sum().alias("zero"),
                (pl.col(lat).is_not_null() & pl.col(lon).is_not_null() & ~pl.col("is_valid_coord"))
                .sum()
                .alias("outside"),
                (
                    pl.col("is_valid_coord")
                    & ((pl.col(lat) * 10).round(6) % 1 == 0)
                    & ((pl.col(lon) * 10).round(6) % 1 == 0)
                )
                .sum()
                .alias("coarse"),
                pl.col("is_valid_coord").sum().alias("valid"),
            )
        ).row(0, named=True)
        out.append(
            Check(
                "validity.coords_physical",
                dim,
                "Coordinates are physically possible (|lat| <= 90, |lon| <= 180)",
                "error",
                judge(r["impossible"] == 0, "error"),
                observed=f"{r['impossible']:,} impossible",
                expected="0",
                affected=r["impossible"],
                scope=r["present"],
                examples=ctx.examples(
                    ctx.lf.filter(
                        ~pl.col(lat).is_between(-90, 90) | ~pl.col(lon).is_between(-180, 180)
                    ),
                    [lat, lon],
                )
                if r["impossible"]
                else "",
            )
        )
        share = r["outside"] / r["present"] if r["present"] else 0.0
        out.append(
            Check(
                "validity.coords_in_bbox",
                dim,
                "Recorded coordinates fall inside the theatre box (and are not 0/0)",
                "warn",
                judge(share <= q.max_outside_bbox_share, "warn"),
                observed=f"{pct(share)} outside ({r['zero']:,} at 0/0)",
                expected=f"<= {pct(q.max_outside_bbox_share)}",
                affected=r["outside"],
                scope=r["present"],
                examples=ctx.examples(
                    ctx.lf.filter(pl.col(lat).is_not_null() & ~pl.col("is_valid_coord")),
                    [lat, lon, "TGTCOUNTRY"],
                ),
            )
        )
        coarse = r["coarse"] / r["valid"] if r["valid"] else 0.0
        out.append(
            Check(
                "validity.coord_precision",
                dim,
                "Valid coordinates given to at most one decimal (~11 km)",
                "warn",
                judge(coarse <= q.max_low_precision_share, "warn"),
                observed=pct(coarse),
                expected=f"<= {pct(q.max_low_precision_share, 0)}",
                affected=r["coarse"],
                scope=r["valid"],
            )
        )
        out.extend(check_coord_formats(ctx))

    # numeric plausibility ranges and placeholders
    for col, (lo, hi) in q.ranges.items():
        cid, title = f"validity.range.{col}", f"{col} within the plausible range"
        if col not in ctx.names:
            out.append(skipped(cid, dim, title, f"column {col} not in data"))
            continue
        bad_expr = _num(col).is_not_null() & ~_num(col).is_between(lo, hi)
        r = _c(
            ctx.lf.select(
                bad_expr.sum().alias("bad"),
                _num(col).is_not_null().sum().alias("present"),
                _num(col).max().alias("max"),
            )
        ).row(0, named=True)
        out.append(
            Check(
                cid,
                dim,
                title,
                "warn",
                judge(r["bad"] == 0, "warn"),
                observed=f"{r['bad']:,} outside (max {num(r['max'])})",
                expected=f"[{num(lo)}, {num(hi)}]",
                affected=r["bad"],
                scope=r["present"],
                examples=ctx.examples(ctx.lf.filter(bad_expr), [col, "WEAPONTYPE", "AIRCRAFT_ROOT"])
                if r["bad"]
                else "",
            )
        )
    for col, values in q.placeholders.items():
        cid, title = f"validity.placeholder.{col}", f"{col} free of placeholder values {values}"
        if col not in ctx.names:
            out.append(skipped(cid, dim, title, f"column {col} not in data"))
            continue
        bad_expr = _num(col).is_in([float(v) for v in values])
        bad = _c(ctx.lf.select(bad_expr.sum())).item()
        out.append(
            Check(
                cid,
                dim,
                title,
                "warn",
                judge(bad == 0, "warn"),
                observed=f"{bad:,} rows",
                expected="0",
                affected=bad,
                scope=ctx.n,
                details="these values almost certainly stand for 'unknown' and inflate sums",
                examples=ctx.examples(ctx.lf.filter(bad_expr), [col, "WEAPONTYPE"]) if bad else "",
            )
        )

    # clock times (HHMM strings)
    for col in q.time_columns:
        cid, title = f"validity.time_format.{col}", f"{col} is a valid HHMM clock time"
        if col not in ctx.names:
            out.append(skipped(cid, dim, title, f"column {col} not in data"))
            continue
        fmt, hh, mm = _hhmm(col)
        present = pl.col(col).is_not_null()
        r = _c(
            ctx.lf.select(
                present.sum().alias("present"),
                (present & ~fmt).sum().alias("not_hhmm"),
                (present & fmt & (hh == 24) & (mm == 0)).sum().alias("h2400"),
                (present & fmt & ((hh > 23) | (mm > 59)) & ~((hh == 24) & (mm == 0)))
                .sum()
                .alias("impossible"),
            )
        ).row(0, named=True)
        bad = r["not_hhmm"] + r["impossible"]
        share = bad / r["present"] if r["present"] else 0.0
        out.append(
            Check(
                cid,
                dim,
                title,
                "warn",
                judge(share <= q.max_invalid_time_share, "warn"),
                observed=f"{pct(share, 3)} invalid ({r['not_hhmm']:,} not HHMM, {r['impossible']:,} impossible); {r['h2400']:,} '2400'",
                expected=f"<= {pct(q.max_invalid_time_share, 1)}",
                affected=bad,
                scope=r["present"],
                examples=ctx.examples(
                    ctx.lf.filter(
                        present & (~fmt | (((hh > 23) | (mm > 59)) & ~((hh == 24) & (mm == 0))))
                    ),
                    [col],
                )
                if bad
                else "",
            )
        )
    if len(q.time_columns) >= 2 and not ctx.missing(*q.time_columns[:2]):
        on, off = q.time_columns[:2]
        f1, h1, m1 = _hhmm(on)
        f2, h2, m2 = _hhmm(off)
        ok = f1 & f2 & (h1 <= 23) & (h2 <= 23) & (m1 <= 59) & (m2 <= 59)
        dur = ((h2 * 60 + m2) - (h1 * 60 + m1)) % 1440
        r = _c(
            ctx.lf.filter(ok).select(
                pl.len().alias("pairs"),
                (dur > 720).sum().alias("long"),
                (dur == 0).sum().alias("zero"),
                dur.median().alias("median"),
            )
        ).row(0, named=True)
        out.append(
            Check(
                "validity.time_on_off_order",
                dim,
                f"{off} follows {on} (time over target < 12 h, midnight wrap allowed)",
                "info",
                "info",
                observed=f"{pct(r['long'] / r['pairs'] if r['pairs'] else 0)} over 12 h; {pct(r['zero'] / r['pairs'] if r['pairs'] else 0)} zero; median {num(r['median'])} min",
                affected=r["long"],
                scope=r["pairs"],
            )
        )

    # closed domains: enforced at ingest, verified here
    for col, allowed in ic.allowed_values.items():
        if col not in ctx.names:
            continue
        bad = _c(
            ctx.lf.select((pl.col(col).is_not_null() & ~pl.col(col).is_in(allowed)).sum())
        ).item()
        out.append(
            Check(
                f"validity.domain.{col}",
                dim,
                f"{col} only takes the allowed codes {allowed}",
                "error",
                judge(bad == 0, "error"),
                observed=f"{bad:,} other values",
                expected="0",
                affected=bad,
                scope=ctx.n,
            )
        )
    if "TGTCOUNTRY" in ctx.names and q.theater_countries:
        other = _c(
            ctx.lf.filter(
                pl.col("TGTCOUNTRY").is_not_null()
                & ~pl.col("TGTCOUNTRY").is_in(q.theater_countries)
            )
            .group_by("TGTCOUNTRY")
            .len()
            .sort(["len", "TGTCOUNTRY"], descending=[True, False])
        )
        n_other = int(other["len"].sum()) if other.height else 0
        out.append(
            Check(
                "validity.domain.TGTCOUNTRY",
                dim,
                "Target country is one of the theatre countries",
                "warn",
                judge(n_other == 0, "warn"),
                observed=f"{n_other:,} rows in {other.height} other values",
                expected=", ".join(q.theater_countries),
                affected=n_other,
                scope=ctx.n,
                details="; ".join(f"{r['TGTCOUNTRY']}: {r['len']:,}" for r in other.to_dicts()),
            )
        )
    if "campaign_phase" in ctx.names:
        n_oor = _c(ctx.lf.select((pl.col("campaign_phase") == OUT_OF_RANGE_PHASE).sum())).item()
        out.append(
            Check(
                "validity.phase_out_of_range",
                dim,
                "Records dated outside every configured campaign phase",
                "info",
                "info",
                observed=f"{n_oor:,} rows",
                affected=n_oor,
                scope=ctx.n,
            )
        )
    if not ctx.missing("WEAPONTYPE", "WEAPONTYPECLASS"):
        unk = ctx.cfg.weapon_classes.unknown_values
        expr = (
            pl.col("WEAPONTYPE").is_not_null()
            & ~pl.col("WEAPONTYPE").is_in(unk)
            & pl.col("WEAPONTYPECLASS").is_null()
        )
        r = _c(
            ctx.lf.select(
                expr.sum().alias("bad"),
                (pl.col("WEAPONTYPE").is_not_null() & ~pl.col("WEAPONTYPE").is_in(unk))
                .sum()
                .alias("n"),
            )
        ).row(0, named=True)
        share = r["bad"] / r["n"] if r["n"] else 0.0
        top = _c(
            ctx.lf.filter(expr)
            .group_by("WEAPONTYPE")
            .len()
            .sort(["len", "WEAPONTYPE"], descending=[True, False])
            .head(8)
        )
        out.append(
            Check(
                "validity.weapon_unclassified",
                dim,
                "Weapon types that the class rules do not recognise",
                "warn",
                judge(share <= q.max_unclassified_weapon_share, "warn"),
                observed=pct(share),
                expected=f"<= {pct(q.max_unclassified_weapon_share, 0)}",
                affected=r["bad"],
                scope=r["n"],
                details="; ".join(f"{t['WEAPONTYPE']}: {t['len']:,}" for t in top.to_dicts()),
            )
        )
    return out


def _metres(x: float) -> str:
    return f"{x:,.0f} m" if x >= 100 else f"{x:g} m"


def check_coord_formats(ctx: Ctx) -> list[Check]:
    """What each recorded coordinate format allows, and how many coordinates use it in full.

    The format gives the best accuracy a coordinate can have (THOR data dictionary, Table 1).
    A coordinate whose two parts both end in zeros was written one step coarser than that.
    """
    dim, ic = "validity", ctx.cfg.ingest
    cid, title = (
        "validity.coord_format_precision",
        "Coordinates are written as precisely as their format allows",
    )
    missing = ctx.missing(ORIG_COORDS_COL, ORIG_FORMAT_COL)
    if missing:
        return [skipped(cid, dim, title, f"not in this layout: {', '.join(missing)}")]
    fmt, coarser = pl.col(ORIG_FORMAT_COL), coord_coarser_expr(pl.col(ORIG_COORDS_COL), pl.col(ORIG_FORMAT_COL))  # fmt: skip
    df = _c(
        ctx.lf.filter(pl.col(ic.lat_column).is_not_null() & pl.col(ic.lon_column).is_not_null())
        .group_by(fmt.cast(pl.String).alias("format"))
        .agg(pl.len().alias("records"), coarser.sum().alias("written_coarser"))
    )
    spec = pl.DataFrame(
        {
            "format": [f.name for f in COORD_FORMATS],
            "precision_m": [f.precision_m for f in COORD_FORMATS],
            "coarser_precision_m": [f.coarser_m for f in COORD_FORMATS],
            "by_chance": [f.chance for f in COORD_FORMATS],
        }
    )
    total = int(df["records"].sum()) if df.height else 0
    df = df.join(spec, on="format", how="left").sort(
        ["records", "format"], descending=[True, False]
    )
    listed = df.filter(pl.col("precision_m").is_not_null())
    scope = int(listed["records"].sum()) if listed.height else 0
    if not scope:
        return [skipped(cid, dim, title, "no coordinate states a format of the data dictionary")]
    ctx.tables["dq_coord_precision"] = df.select(
        "format",
        "records",
        (pl.col("records") / total).alias("share"),
        "precision_m",
        (pl.col("written_coarser") / pl.col("records")).alias("coarser_share"),
        "by_chance",
        "coarser_precision_m",
    )
    n_coarser = int(listed["written_coarser"].sum())
    ctx.facts["coord_formats"] = {
        "with_format": scope,
        "without_format": total - scope,
        "written_coarser": n_coarser,
    }
    return [
        Check(
            cid,
            dim,
            title,
            "info",
            "info",
            observed=f"{pct(n_coarser / scope)} of {scope:,} coordinates end in zeros in both "
            "parts: written one step coarser than their format",
            affected=n_coarser,
            scope=scope,
            details="; ".join(
                f"{r['format']} (allows {_metres(r['precision_m'])}): "
                f"{pct(r['written_coarser'] / r['records'])} written to "
                f"{_metres(r['coarser_precision_m'])}, {pct(r['by_chance'])} expected by chance"
                for r in listed.to_dicts()
            )
            + f". {total - scope:,} coordinates have no format, or one the data dictionary "
            "does not list.",
        )
    ]


# =========================================================================== consistency
def check_consistency(ctx: Ctx) -> list[Check]:
    from thor_synth.ingest import phase_expr, valid_coord_expr

    dim, out, q, ic = "consistency", [], ctx.q, ctx.cfg.ingest
    date = ic.date_column

    # derived columns re-derived from their inputs
    if not ctx.missing(date, "year", "month"):
        bad = _c(
            ctx.lf.select(
                (
                    (pl.col(date).dt.year().cast(pl.Int16) != pl.col("year"))
                    | (pl.col(date).dt.month().cast(pl.Int8) != pl.col("month"))
                ).sum()
            )
        ).item()
        out.append(
            Check(
                "consistency.partition_keys",
                dim,
                "Partition keys (year, month) agree with the mission date",
                "error",
                judge(bad == 0, "error"),
                observed=f"{bad:,} rows",
                expected="0",
                affected=bad,
                scope=ctx.n,
            )
        )
    if not ctx.missing(date, "campaign_phase"):
        bad = _c(
            ctx.lf.select(
                (phase_expr(pl.col(date), ctx.cfg.phases) != pl.col("campaign_phase")).sum()
            )
        ).item()
        out.append(
            Check(
                "consistency.phase_vs_date",
                dim,
                "Campaign phase agrees with config/phases.yaml for the mission date",
                "error",
                judge(bad == 0, "error"),
                observed=f"{bad:,} rows",
                expected="0",
                affected=bad,
                scope=ctx.n,
            )
        )
    if not ctx.missing(ic.lat_column, ic.lon_column, "is_valid_coord"):
        bad = _c(
            ctx.lf.select((valid_coord_expr(ctx.cfg) != pl.col("is_valid_coord")).sum())
        ).item()
        out.append(
            Check(
                "consistency.valid_coord_flag",
                dim,
                "is_valid_coord agrees with the coordinates and the theatre box",
                "error",
                judge(bad == 0, "error"),
                observed=f"{bad:,} rows",
                expected="0",
                affected=bad,
                scope=ctx.n,
            )
        )

    # functional dependencies of the weapon glossary columns
    for dep, title in (
        ("WEAPONTYPEWEIGHT", "Each weapon type has one unit weight"),
        ("WEAPONTYPECLASS", "Each weapon type maps to one weapon class"),
    ):
        cid = f"consistency.fd.WEAPONTYPE->{dep}"
        if ctx.missing("WEAPONTYPE", dep):
            out.append(skipped(cid, dim, title, "columns missing"))
            continue
        fd = _c(
            ctx.lf.filter(pl.col("WEAPONTYPE").is_not_null())
            .group_by("WEAPONTYPE")
            .agg(pl.col(dep).drop_nulls().n_unique().alias("k"), pl.len().alias("rows"))
        )
        viol = fd.filter(pl.col("k") > 1)
        out.append(
            Check(
                cid,
                dim,
                title,
                "warn",
                judge(viol.height == 0, "warn"),
                observed=f"{viol.height} of {fd.height} weapon types",
                expected="0",
                affected=int(viol["rows"].sum()) if viol.height else 0,
                scope=int(fd["rows"].sum()),
                details="; ".join(
                    f"{r['WEAPONTYPE']} ({r['k']} values)" for r in viol.head(8).to_dicts()
                ),
            )
        )

    # source weapon code vs derived class
    code = q.weapon_code_column
    if code and not ctx.missing(code, "WEAPONTYPECLASS"):
        ct = _c(
            ctx.lf.group_by(code, "WEAPONTYPECLASS")
            .len()
            .sort([code, "len"], descending=[False, True])
        )
        ctx.tables["dq_weapon_code_vs_class"] = ct
        allowed = {int(k): v for k, v in q.weapon_code_classes.items()}
        scoped = ct.filter(
            pl.col(code).is_in(list(allowed)) & pl.col("WEAPONTYPECLASS").is_not_null()
        )
        bad_rows = [
            r
            for r in scoped.to_dicts()
            if r["WEAPONTYPECLASS"] not in allowed.get(int(r[code]), [])
        ]
        bad = sum(r["len"] for r in bad_rows)
        scope = int(scoped["len"].sum()) if scoped.height else 0
        share = bad / scope if scope else 0.0
        broad = ct.filter(
            ~pl.col(code).is_in(list(allowed)) & pl.col("WEAPONTYPECLASS").is_not_null()
        )
        broad_txt = "; ".join(
            f"code {k}: "
            + ", ".join(f"{r['WEAPONTYPECLASS']} {r['len']:,}" for r in g.head(4).to_dicts())
            for (k,), g in broad.group_by(code, maintain_order=True)
        )
        out.append(
            Check(
                "consistency.weapon_code_vs_class",
                dim,
                f"Derived weapon class agrees with the source code {code} (codes {sorted(allowed)})",
                "warn",
                judge(share <= q.max_weapon_code_mismatch_share, "warn"),
                observed=pct(share),
                expected=f"<= {pct(q.max_weapon_code_mismatch_share, 0)}",
                affected=bad,
                scope=scope,
                details=". ".join(
                    t
                    for t in (
                        "; ".join(
                            f"code {r[code]} -> {r['WEAPONTYPECLASS']}: {r['len']:,}"
                            for r in bad_rows
                        ),
                        f"Broad codes (not tested): {broad_txt}" if broad_txt else "",
                    )
                    if t
                ),
            )
        )

    # service vs flying country
    if q.service_country and not ctx.missing("MILSERVICE", "COUNTRYFLYINGMISSION"):
        m = pl.col("MILSERVICE").replace_strict(q.service_country, default=None)
        scoped = (
            pl.col("MILSERVICE").is_in(list(q.service_country))
            & pl.col("COUNTRYFLYINGMISSION").is_not_null()
        )
        bad_expr = scoped & (m != pl.col("COUNTRYFLYINGMISSION"))
        r = _c(ctx.lf.select(bad_expr.sum().alias("bad"), scoped.sum().alias("n"))).row(
            0, named=True
        )
        share = r["bad"] / r["n"] if r["n"] else 0.0
        out.append(
            Check(
                "consistency.service_vs_country",
                dim,
                "Military service agrees with the country flying the mission",
                "warn",
                judge(share <= q.max_service_mismatch_share, "warn"),
                observed=pct(share),
                expected=f"<= {pct(q.max_service_mismatch_share, 0)}",
                affected=r["bad"],
                scope=r["n"],
                examples=ctx.examples(
                    ctx.lf.filter(bad_expr), ["MILSERVICE", "COUNTRYFLYINGMISSION"]
                )
                if r["bad"]
                else "",
            )
        )

    # attributes that must be constant within a mission
    if q.mission_key and not ctx.missing(*q.mission_key):
        attrs = [a for a in q.mission_constant if a in ctx.names]
        missions = (
            ctx.lf.filter(pl.all_horizontal([pl.col(k).is_not_null() for k in q.mission_key]))
            .group_by(q.mission_key)
            .agg(
                [pl.len().alias("rows")]
                + [pl.col(a).drop_nulls().n_unique().alias(a) for a in attrs]
            )
            .filter(pl.col("rows") > 1)
        )
        r = _c(
            missions.select(
                [pl.len().alias("missions")] + [(pl.col(a) > 1).mean().alias(a) for a in attrs]
            )
        ).row(0, named=True)
        for a in attrs:
            share = r[a] or 0.0
            out.append(
                Check(
                    f"consistency.mission_constant.{a}",
                    dim,
                    f"{a} is constant within a mission ({' + '.join(q.mission_key)})",
                    "warn",
                    judge(share <= q.max_mission_inconsistency, "warn"),
                    observed=f"{pct(share)} of multi-row missions",
                    expected=f"<= {pct(q.max_mission_inconsistency, 0)}",
                    affected=round(share * r["missions"]),
                    scope=r["missions"],
                )
            )

    # redundant coordinate copies and derived grid columns
    for copy, orig in q.copy_columns.items():
        if ctx.missing(copy, orig):
            continue
        both = _num(copy).is_not_null() & _num(orig).is_not_null()
        r = _c(
            ctx.lf.select(
                (both & ((_num(copy) - _num(orig)).abs() > 1e-6)).sum().alias("bad"),
                both.sum().alias("n"),
                (_num(copy).is_null() != _num(orig).is_null()).sum().alias("null_mismatch"),
            )
        ).row(0, named=True)
        out.append(
            Check(
                f"consistency.copy.{copy}",
                dim,
                f"{copy} duplicates {orig}",
                "info",
                "info" if r["bad"] else "pass",
                observed=f"{r['bad']:,} differ; {r['null_mismatch']:,} null in one only",
                affected=r["bad"],
                scope=r["n"],
                details="redundant column: identical values carry no extra information"
                if not r["bad"]
                else "",
            )
        )
    for derived, (src, step) in q.floor_grid.items():
        if ctx.missing(derived, src):
            continue
        both = _num(derived).is_not_null() & _num(src).is_not_null()
        bad_expr = both & (((_num(src) / step).floor() * step - _num(derived)).abs() > 1e-6)
        r = _c(ctx.lf.select(bad_expr.sum().alias("bad"), both.sum().alias("n"))).row(0, named=True)
        out.append(
            Check(
                f"consistency.grid.{derived}",
                dim,
                f"{derived} = floor({src} / {step}) x {step}",
                "warn",
                judge(r["bad"] <= 0.001 * max(r["n"], 1), "warn"),
                observed=f"{r['bad']:,} mismatches",
                expected="<= 0.1%",
                affected=r["bad"],
                scope=r["n"],
            )
        )

    # datum copy (Indian 1960) vs WGS84: shifts are a few hundred metres
    dlat, dlon = q.datum_columns.get("lat"), q.datum_columns.get("lon")
    if dlat and dlon and not ctx.missing(dlat, dlon, ic.lat_column, ic.lon_column):
        km = haversine_km_expr(_num(dlat), _num(dlon), _num(ic.lat_column), _num(ic.lon_column))
        both = pl.all_horizontal(
            [_num(c).is_not_null() for c in (dlat, dlon, ic.lat_column, ic.lon_column)]
        )
        r = _c(
            ctx.lf.filter(both).select(
                pl.len().alias("n"),
                (km > q.max_datum_shift_km).sum().alias("bad"),
                (km < 0.001).sum().alias("identical"),
                km.median().alias("median"),
                km.quantile(0.99).alias("p99"),
            )
        ).row(0, named=True)
        share = r["bad"] / r["n"] if r["n"] else 0.0
        out.append(
            Check(
                "consistency.datum_shift",
                dim,
                f"Indian 1960 and WGS84 target coordinates are within {num(q.max_datum_shift_km)} km",
                "warn",
                judge(share <= q.max_datum_shift_share, "warn"),
                observed=f"{r['bad']:,} rows over the limit ({pct(share, 3)}); {pct(r['identical'] / r['n'] if r['n'] else 0, 1)} identical to WGS84; median {num(r['median'])} km, p99 {num(r['p99'])} km",
                expected=f"<= {pct(q.max_datum_shift_share, 1)}",
                affected=r["bad"],
                scope=r["n"],
                details="identical pairs mean the 'IND60' copy was never transformed; the column adds no information"
                if r["n"] and r["identical"] / r["n"] > 0.5
                else "",
                examples=ctx.examples(
                    ctx.lf.filter(both & (km > q.max_datum_shift_km)),
                    [dlat, dlon, ic.lat_column, ic.lon_column],
                )
                if r["bad"]
                else "",
            )
        )

    out.extend(check_period_vs_time(ctx))
    out.extend(check_country_vs_coords(ctx))
    return out


def check_period_vs_time(ctx: Ctx) -> list[Check]:
    """Does the period-of-day code agree with the clock time, read as local time or as UTC?"""
    q = ctx.q
    pcol, tcol = q.period_column, q.period_time_column
    title = f"{pcol} agrees with {tcol} (local time vs UTC)"
    if ctx.missing(pcol, tcol):
        return [skipped("consistency.period_vs_time", "consistency", title, "columns missing")]
    fmt, hh, _ = _hhmm(tcol)
    # the two dominant placeholder times would bias the test: exclude every heaped value
    heaped = ctx.facts.get("heaped_times", {}).get(tcol, [])
    lo, hi = q.daylight_hours
    base = ctx.lf.filter(
        pl.col(pcol).is_in(["D", "N"]) & fmt & (hh <= 23) & ~pl.col(tcol).is_in(heaped)
    ).select(pl.col(pcol), hh.alias("h"))
    local = pl.col("h").is_between(lo, hi - 1)
    shifted = ((pl.col("h") + q.utc_offset_hours) % 24).is_between(lo, hi - 1)
    df = _c(
        base.group_by(pcol).agg(
            pl.len().alias("rows"),
            local.mean().alias("daylight_if_local"),
            shifted.mean().alias("daylight_if_utc"),
        )
    ).sort(pcol)
    ctx.tables["dq_period_vs_time"] = df
    if df.height < 2:
        return [skipped("consistency.period_vs_time", "consistency", title, "too few D/N records")]
    d = df.filter(pl.col(pcol) == "D").row(0, named=True)
    n = df.filter(pl.col(pcol) == "N").row(0, named=True)
    sep_local = d["daylight_if_local"] - n["daylight_if_local"]
    sep_utc = d["daylight_if_utc"] - n["daylight_if_utc"]
    reading = "local time" if sep_local >= sep_utc else f"UTC (UTC+{q.utc_offset_hours} local)"
    return [
        Check(
            "consistency.period_vs_time",
            "consistency",
            title,
            "info",
            "info",
            observed=(
                f"D in daylight: {pct(d['daylight_if_local'], 0)} local / {pct(d['daylight_if_utc'], 0)} if UTC; "
                f"N in daylight: {pct(n['daylight_if_local'], 0)} / {pct(n['daylight_if_utc'], 0)}"
            ),
            details=f"the clock times separate day from night best when read as {reading} "
            f"(separation {pct(max(sep_local, sep_utc), 0)}); placeholder times excluded: {', '.join(heaped) or 'none'}",
        )
    ]


# --------------------------------------------------------------------------- boundaries
def check_country_vs_coords(ctx: Ctx) -> list[Check]:
    b, ic = ctx.q.boundaries, ctx.cfg.ingest
    cid = "consistency.country_vs_coordinates"
    title = (
        f"Target country agrees with the country the coordinates fall in (±{num(b.buffer_km)} km)"
    )
    if not b.enabled or not b.countries:
        return [skipped(cid, "consistency", title, "disabled in config")]
    if ctx.missing("TGTCOUNTRY", ic.lat_column, ic.lon_column):
        return [skipped(cid, "consistency", title, "columns missing")]
    path = boundary_file(ctx.cfg)
    if path is None:
        return [skipped(cid, "consistency", title, "boundary file unavailable (offline?)")]
    with timed("country boundaries: rasterise and locate"):
        masks = country_masks(ctx.cfg, path)
        df = _c(
            ctx.lf.filter(
                pl.col("is_valid_coord") & pl.col("TGTCOUNTRY").is_in(list(b.countries))
            ).select(ID_COL, "TGTCOUNTRY", ic.lat_column, ic.lon_column)
        )
        stated = df["TGTCOUNTRY"].to_numpy()
        expected, found, outcome = country_status(
            ctx.cfg, masks, df[ic.lat_column].to_numpy(), df[ic.lon_column].to_numpy(), stated
        )
    res = pl.DataFrame(
        {
            "TGTCOUNTRY": stated,
            "expected": expected,
            "located_in": found,
            "outcome": pl.Series(outcome, dtype=pl.String),
        }
    )
    table = (
        res.group_by("TGTCOUNTRY")
        .agg(
            pl.len().alias("rows"),
            *[
                (pl.col("outcome") == o).mean().alias(f"{o}_share")
                for o in ("consistent", "at_sea", "other_country", "wrong_side")
            ],
            pl.col("located_in")
            .filter(pl.col("outcome") == "other_country")
            .mode()
            .sort()
            .first()
            .alias("main_other_country"),
        )
        .sort(["rows", "TGTCOUNTRY"], descending=[True, False])
    )
    ctx.tables["dq_country_vs_coords"] = table
    n_other = int((res["outcome"] == "other_country").sum())
    n_side = int((res["outcome"] == "wrong_side").sum())
    n_sea = int((res["outcome"] == "at_sea").sum())
    bad = n_other + n_side
    share = bad / res.height if res.height else 0.0
    return [
        Check(
            cid,
            "consistency",
            title,
            "warn",
            judge(share <= b.max_mismatch_share, "warn"),
            observed=f"{pct(share)} in another country or on the wrong side of "
            f"{num(b.split_lat)}°N; {pct(n_sea / res.height if res.height else 0)} at sea",
            expected=f"<= {pct(b.max_mismatch_share, 0)} (sea points reported, not judged)",
            affected=bad,
            scope=res.height,
            details="; ".join(
                f"{r['TGTCOUNTRY']}: {pct(r['other_country_share'])} other country"
                + (f" (mostly {r['main_other_country']})" if r["main_other_country"] else "")
                + (f", {pct(r['wrong_side_share'])} wrong side" if r["wrong_side_share"] else "")
                + f", {pct(r['at_sea_share'])} at sea"
                for r in table.to_dicts()
            ),
            examples=", ".join(
                f"#{i}"
                for i in df.filter(
                    pl.Series(res["outcome"].is_in(["other_country", "wrong_side"]))
                )[ID_COL]
                .head(ctx.q.examples)
                .to_list()
            ),
        )
    ]


# =========================================================================== uniqueness
def duplicate_groups(
    lf: pl.LazyFrame, rule: str, cols: list[str], source: str | None
) -> pl.LazyFrame:
    """Records that share every rule column (all non-null) with at least one other record.

    One row per record in a duplicate group: ``rule, group_id`` (the smallest RECORD_ID of
    the group), ``group_size``, ``rank`` (1 = first record, kept as the original) and
    ``cross_source`` (the group spans more than one source system).
    """
    keep = [ID_COL, *cols] + ([source] if source else [])
    groups = (
        lf.select(keep)
        .drop_nulls(cols)
        .group_by(cols)
        .agg(
            pl.col(ID_COL).sort().alias("ids"),
            pl.len().alias("group_size"),
            (pl.col(source).n_unique() > 1 if source else pl.lit(False)).alias("cross_source"),
        )
        .filter(pl.col("group_size") > 1)
        .select("ids", "group_size", "cross_source")
    )
    return (
        groups.with_columns(pl.col("ids").list.first().alias("group_id"))
        .explode("ids")
        .rename({"ids": ID_COL})
        .with_columns(
            pl.col(ID_COL).rank("ordinal").over("group_id").cast(pl.Int32).alias("rank"),
            pl.lit(rule).alias("rule"),
        )
        .select("rule", ID_COL, "group_id", "group_size", "rank", "cross_source")
    )


def check_uniqueness(ctx: Ctx) -> list[Check]:
    dim, out, q = "uniqueness", [], ctx.q
    for col in q.unique_columns:
        cid, title = f"uniqueness.key.{col}", f"{col} is unique"
        if col not in ctx.names:
            out.append(skipped(cid, dim, title, f"column {col} not in data"))
            continue
        r = _c(
            ctx.lf.select(pl.col(col).n_unique().alias("u"), pl.col(col).null_count().alias("nn"))
        ).row(0, named=True)
        dup = ctx.n - r["u"]
        out.append(
            Check(
                cid,
                dim,
                title,
                "error",
                judge(dup == 0 and r["nn"] == 0, "error"),
                observed=f"{dup:,} repeated values, {r['nn']:,} nulls",
                expected="0",
                affected=dup,
                scope=ctx.n,
            )
        )

    # exact duplicates over every non-key column
    cols = [c for c in ctx.names if c not in set(q.unique_columns) | {ID_COL}]
    r = _c(
        ctx.lf.group_by(cols)
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") > 1)
        .select(pl.len().alias("groups"), (pl.col("n") - 1).sum().alias("extra"))
    ).row(0, named=True)
    out.append(
        Check(
            "uniqueness.exact_duplicates",
            dim,
            f"Records identical in every column except {', '.join(q.unique_columns or [ID_COL])}",
            "warn",
            judge((r["extra"] or 0) == 0, "warn"),
            observed=f"{r['extra'] or 0:,} extra copies in {r['groups']:,} groups",
            expected="0",
            affected=r["extra"] or 0,
            scope=ctx.n,
        )
    )

    # rule-based duplicates (flagged in a side table, never removed)
    src = q.source_column if q.source_column in ctx.names else None
    frames, summary = [], []
    for rule in q.duplicates:
        cid, title = f"uniqueness.rule.{rule.name}", f"Duplicates under the {rule.name} rule"
        miss = ctx.missing(*rule.columns)
        if miss:
            out.append(skipped(cid, dim, title, f"columns missing: {', '.join(miss)}"))
            continue
        applicable = _c(
            ctx.lf.select(pl.all_horizontal([pl.col(c).is_not_null() for c in rule.columns]).sum())
        ).item()
        dups = _c(duplicate_groups(ctx.lf, rule.name, rule.columns, src))
        frames.append(dups)
        extra = int((dups["rank"] > 1).sum()) if dups.height else 0
        groups = dups["group_id"].n_unique() if dups.height else 0
        cross = dups.filter(pl.col("cross_source"))["group_id"].n_unique() if dups.height else 0
        share = extra / applicable if applicable else 0.0
        summary.append(
            {
                "rule": rule.name,
                "columns": ", ".join(rule.columns),
                "applicable_records": applicable,
                "applicable_share": applicable / ctx.n if ctx.n else 0.0,
                "duplicate_groups": groups,
                "extra_copies": extra,
                "extra_share_of_applicable": share,
                "max_group_size": int(dups["group_size"].max()) if dups.height else 0,
                "cross_source_groups": cross,
                "source": rule.source,
            }
        )
        ex = dups.filter(pl.col("rank") == 2).sort("group_id", ID_COL).head(ctx.q.examples)
        out.append(
            Check(
                cid,
                dim,
                title,
                rule.severity,
                judge(share <= rule.max_share, rule.severity),
                observed=f"{extra:,} extra copies ({pct(share, 3)} of {applicable:,} applicable records; {pct(applicable / ctx.n if ctx.n else 0, 0)} of all)",
                expected=f"<= {pct(rule.max_share, 1)}",
                affected=extra,
                scope=applicable,
                details=f"{groups:,} groups, {cross:,} spanning several source systems. Rule: {rule.source}",
                examples=", ".join(
                    f"#{r[ID_COL]} = copy of #{r['group_id']}" for r in ex.to_dicts()
                ),
            )
        )
    if frames:
        side = pl.concat(frames, how="vertical")
        ctx.cfg.paths.quality_dir.mkdir(parents=True, exist_ok=True)
        side.write_parquet(ctx.cfg.paths.quality_dir / "duplicates.parquet")
        ctx.facts["duplicates_rows"] = side.height
    ctx.tables["dq_duplicate_rules"] = pl.DataFrame(summary) if summary else pl.DataFrame()
    return out


class _Collect(logging.Handler):
    """Keeps Splink's log warnings (printed raw otherwise) for the check's details."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = " ".join(record.getMessage().split())
        if msg:
            self.messages.append(msg)


TOT_MIN = "__TOT_MIN"  # time over target in minutes after midnight (for a tolerance level)
SPLINK_SPECIAL = ("time_over_target", "distance")  # m keys that are not column names


def _pair_count(df: pl.DataFrame, cols: list[str]) -> int:
    """Pairs of rows that share every column in ``cols`` (all of them non-null)."""
    if df.height == 0 or not cols:
        return 0
    n = df.drop_nulls(cols).group_by(cols).len()["len"].cast(pl.Int64)
    return int((n * (n - 1) // 2).sum())


def _comparison_levels(ctx: Ctx, cols: list[str]) -> dict[str, pl.Expr]:
    """Level of every ``splink.m`` comparison on a pair frame (columns ``x`` and ``x_r``).

    0 is the closest level and the last one ``else``; null when either side is missing.
    The levels mirror the Splink comparisons built by ``_splink_comparisons``.
    """
    sp, ic = ctx.q.splink, ctx.cfg.ingest
    lat, lon = ic.lat_column, ic.lon_column
    out: dict[str, pl.Expr] = {}
    for name in sp.m:
        if name == "time_over_target":
            if TOT_MIN not in cols:
                continue
            a, b = pl.col(TOT_MIN), pl.col(f"{TOT_MIN}_r")
            d = (a - b).abs()
            level = pl.when(d == 0).then(0).when(d <= sp.time_tolerance_minutes).then(1)
            level = level.otherwise(2)
            null = a.is_null() | b.is_null()
        elif name == "distance":
            km = haversine_km_expr(pl.col(lat), pl.col(lon), pl.col(f"{lat}_r"), pl.col(f"{lon}_r"))
            level = pl.lit(len(sp.distance_km))
            for i, t in reversed(list(enumerate(sp.distance_km))):
                level = pl.when(km <= t).then(i).otherwise(level)
            null = pl.any_horizontal(
                pl.col(c).is_null() for c in (lat, lon, f"{lat}_r", f"{lon}_r")
            )
        elif name in cols and name not in sp.block:
            a, b = pl.col(name), pl.col(f"{name}_r")
            level = pl.when(a == b).then(0).otherwise(1)
            null = a.is_null() | b.is_null()
        else:
            continue
        out[name] = pl.when(null).then(None).otherwise(level).cast(pl.Int8).alias(name)
    return out


def _em_u(
    levels: pl.DataFrame,
    m: dict[str, list[float]],
    prior: float,
    alpha: float = 0.5,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """u of every comparison level by EM over the block pairs, with m and the prior fixed.

    E-step: the match probability of each pair; M-step: u = the level shares among the
    pairs weighted by (1 - p), plus ``alpha`` per level so that a level seen only among
    duplicates keeps a small positive u (Splink's own EM sets it to 0 and stops).
    """
    g = {k: levels[k].fill_null(-1).to_numpy().astype(np.int64) for k in levels.columns}
    logm = {k: np.log(np.asarray(m[k], dtype=float)) for k in g}
    u = {k: np.full(len(m[k]), 1 / len(m[k])) for k in g}
    base = math.log(prior / (1 - prior))
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007
        w = np.full(levels.height, base)
        for k, gk in g.items():
            ok = gk >= 0
            w[ok] += logm[k][gk[ok]] - np.log(u[k][gk[ok]])
        q = 1 / (1 + np.exp(np.clip(w, -700, 700)))  # 1 - match probability
        new = {}
        for k, gk in g.items():
            ok = gk >= 0
            c = np.bincount(gk[ok], weights=q[ok], minlength=len(m[k])) + alpha
            new[k] = c / c.sum()
        delta = max(float(np.abs(new[k] - u[k]).max()) for k in g)
        u = new
        if delta < tol:
            break
    seen = {k: np.bincount(gk[gk >= 0], minlength=len(m[k])).tolist() for k, gk in g.items()}
    return {k: v.tolist() for k, v in u.items()}, {"iterations": it, "pairs_per_level": seen}


def _splink_comparisons(ctx: Ctx, u: dict[str, list[float]]) -> list[Any]:
    """Splink comparisons with m from the config and the given u (same order as ``u``)."""
    import splink.comparison_level_library as cll
    import splink.comparison_library as cl

    sp, ic = ctx.q.splink, ctx.cfg.ingest
    out: list[Any] = []
    for name, us in u.items():
        if name == "time_over_target":
            comp: Any = cl.CustomComparison(
                comparison_levels=[
                    cll.NullLevel(TOT_MIN),
                    cll.ExactMatchLevel(TOT_MIN),
                    cll.AbsoluteDifferenceLevel(TOT_MIN, sp.time_tolerance_minutes),
                    cll.ElseLevel(),
                ],
                output_column_name=name,
            )
        elif name == "distance":
            comp = cl.DistanceInKMAtThresholds(ic.lat_column, ic.lon_column, sp.distance_km)
        else:
            comp = cl.ExactMatch(name)
        out.append(comp.configure(m_probabilities=sp.m[name], u_probabilities=us))
    return out


def _splink_pairs(
    ctx: Ctx, sample: pl.DataFrame, prior: float
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score every pair of a block: m from the config, u by EM over the block pairs.

    The model is conditional on the block (its columns are not compared), so the prior is
    the share of *block* pairs that are duplicates and u describes block pairs that are not:
    two rows of one flight, which often share a time and a target. EM only updates u (m and
    the prior stay fixed), so it cannot drift to a "same flight" class. Splink then scores
    the pairs; its model file can be loaded into Splink's own charts for a review.
    """
    from splink import Linker, SettingsCreator, block_on
    from splink.backends.duckdb import DuckDBAPI

    sp, ic = ctx.q.splink, ctx.cfg.ingest
    exprs = _comparison_levels(ctx, sample.columns)
    if not exprs:
        raise RuntimeError("no column of splink.m is in the data")
    used = [ic.lat_column, ic.lon_column, TOT_MIN, *exprs]
    side = sample.select(
        ID_COL, *sp.block, *[c for c in dict.fromkeys(used) if c in sample.columns]
    )
    with timed(f"splink near-duplicates on {sample.height:,} records"):
        levels = (
            side.join(side, on=sp.block, suffix="_r")
            .filter(pl.col(ID_COL) < pl.col(f"{ID_COL}_r"))
            .select(list(exprs.values()))
        )
        u, em = _em_u(levels, {k: sp.m[k] for k in exprs}, prior)
        pdf = sample.with_columns(
            pl.col(c).cast(pl.String)
            for c in ("MSNDATE", "NUMWEAPONSDELIVERED")
            if c in sample.columns
        ).to_pandas()
        settings = SettingsCreator(
            link_type="dedupe_only",
            unique_id_column_name=ID_COL,
            comparisons=_splink_comparisons(ctx, u),
            blocking_rules_to_generate_predictions=[block_on(*sp.block)],
            probability_two_random_records_match=prior,
            retain_intermediate_calculation_columns=True,
            retain_matching_columns=False,
        )
        handler = _Collect()
        log = logging.getLogger("splink")
        log.addHandler(handler)
        prev = log.propagate
        log.propagate = False  # our handler is present, so Splink adds no stderr handler
        try:
            linker = Linker(DuckDBAPI().register(pdf), settings, log_level=logging.WARNING)
            scored = pl.from_pandas(
                linker.inference.predict(warning_mode="never").as_pandas_dataframe()
            )
            model = linker.misc.save_model_to_json()
        finally:
            log.removeHandler(handler)
            log.propagate = prev
    dist = f"mw_{ic.lat_column}_{ic.lon_column}"
    scored = scored.rename({dist: "mw_distance"} if dist in scored.columns else {})
    names = {c["output_column_name"]: name for c, name in zip(model["comparisons"], u, strict=True)}
    report = {
        names[c["output_column_name"]]: [
            {
                "level": lv.get("label_for_charts"),
                "m": lv.get("m_probability"),
                "u": float(lv.get("u_probability")),
                "pairs": n,
            }
            for lv, n in zip(
                [x for x in c["comparison_levels"] if not x.get("is_null_level")],
                em["pairs_per_level"][names[c["output_column_name"]]],
                strict=True,
            )
        ]
        for c in model["comparisons"]
    }
    notes = {
        "levels": report,
        "unobserved_levels": sum(n == 0 for v in em["pairs_per_level"].values() for n in v),
        "em_iterations": em["iterations"],
        "splink_messages": handler.messages,
        "model": model,
    }
    return scored, notes


def _level_label(ctx: Ctx, name: str, levels: list[dict[str, Any]]) -> pl.Expr:
    """Readable comparison level of a scored pair (from its match weight); null at the closest."""
    sp = ctx.q.splink
    col = "mw_distance" if name == "distance" else f"mw_{name}"
    if name == "time_over_target":
        tol = sp.time_tolerance_minutes
        names = ["same minute", f"within {tol} min", f"over {tol} min apart"]
    elif name == "distance":
        km = sp.distance_km
        names = [f"under {km[0]:g} km"]
        names += [f"{a:g}-{b:g} km apart" for a, b in itertools.pairwise(km)]
        names += [f"over {km[-1]:g} km apart"]
    else:
        names = ["same", "differs"]
    label = f"{name} missing"
    expr: pl.Expr = pl.lit(label)
    for i, lv in reversed(list(enumerate(levels))):
        if i == 0:
            continue
        mw = math.log2(lv["m"] / lv["u"])
        expr = (
            pl.when((pl.col(col) - mw).abs() < 1e-6)
            .then(pl.lit(f"{name} {names[i]}"))
            .otherwise(expr)
        )
    top = math.log2(levels[0]["m"] / levels[0]["u"])
    return pl.when((pl.col(col) - top).abs() < 1e-6).then(pl.lit(None, pl.String)).otherwise(expr)


def check_near_duplicates(ctx: Ctx) -> list[Check]:
    """Fuzzy duplicates: pairs of one flight that almost satisfy the exact rule (Splink).

    Rows of one flight share the flight callsign, date and aircraft, and often the time and
    the target, so the record cannot always tell a duplicate entry from two aircraft of the
    same flight reported separately. A Fellegi-Sunter model scores every pair of a block
    (``splink.block``) on the remaining columns; the report says which of its pairs the
    exact rules already catch and which they miss (a few minutes or a few hundred metres
    apart): the candidates worth a second look.
    """
    sp, ic = ctx.q.splink, ctx.cfg.ingest
    cid, dim = "uniqueness.near_duplicates", "uniqueness"
    title = f"Near-duplicates of the {sp.prior_rule} rule (Splink) within flights"
    if not sp.enabled:
        return [skipped(cid, dim, title, "disabled in config")]
    try:
        import splink  # noqa: F401
    except ImportError:
        return [skipped(cid, dim, title, "splink not installed")]
    lat, lon = ic.lat_column, ic.lon_column
    rule = next((r for r in ctx.q.duplicates if r.name == sp.prior_rule), None)
    rule_cols = list(rule.columns) if rule else []
    need = [*sp.block, lat, lon, *sp.require] + (["year", "month"] if sp.months else [])
    if ctx.missing(*need):
        return [skipped(cid, dim, title, f"columns missing: {', '.join(ctx.missing(*need))}")]
    compared = [c for c in sp.m if c not in SPLINK_SPECIAL]
    cols = [
        c
        for c in dict.fromkeys([*sp.block, *compared, "TIMEONTARGET", lat, lon, *rule_cols])
        if c in ctx.names
    ]
    src = ctx.q.source_column if ctx.q.source_column in ctx.names else None
    where = pl.all_horizontal(pl.col(c).is_not_null() for c in [*sp.require, lat, lon])
    if sp.months:
        keys = [int(m[:4]) * 12 + int(m[5:]) for m in sp.months]
        month_key = pl.col("year").cast(pl.Int32) * 12 + pl.col("month").cast(pl.Int32)
        where = where & month_key.is_in(keys)
    sample = _c(
        ctx.lf.filter(where)
        .select([ID_COL, *cols] + ([src] if src and src not in cols else []))
        .head(sp.max_records)
    )
    scope = f"records with {', '.join(sp.require)}" + (
        f" in {', '.join(sp.months)}" if sp.months else ""
    )
    block_pairs = _pair_count(sample, sp.block)
    if block_pairs < 10:
        return [
            skipped(
                cid,
                dim,
                title,
                f"only {block_pairs} pair{'' if block_pairs == 1 else 's'} within {'+'.join(sp.block)} ({scope})",
            )
        ]
    usable = rule is not None and not ctx.missing(*rule_cols) and set(sp.block) <= set(rule_cols)
    exact = _pair_count(sample, rule_cols) if usable else 0
    if exact:
        prior = min(0.5, exact / sp.prior_recall / block_pairs)
        prior_note = f"{exact:,} {sp.prior_rule} pairs / recall {sp.prior_recall} / {block_pairs:,} block pairs"
    else:
        prior, prior_note = sp.default_prior, "default (the exact rule has no pair here)"
    if "TIMEONTARGET" in sample.columns:
        fmt, hh, mm = _hhmm("TIMEONTARGET")
        sample = sample.with_columns(
            pl.when(fmt & (hh <= 23) & (mm <= 59)).then(hh * 60 + mm).alias(TOT_MIN)
        )
    try:
        scored, notes = _splink_pairs(ctx, sample, prior)
    except Exception as e:  # e.g. no candidate pairs to train on in a tiny sample
        logger.warning(f"splink could not be trained: {e}")
        return [skipped(cid, dim, title, f"splink could not be trained here: {e}")]
    id_l, id_r = f"{ID_COL}_l", f"{ID_COL}_r"
    mw = [c for c in scored.columns if c.startswith("mw_")]
    keep = {
        id_l: pl.Int64,
        id_r: pl.Int64,
        "match_probability": pl.Float64,
        "match_weight": pl.Float64,
    }
    scored = scored.select([*keep, *mw]).cast(keep)  # type: ignore[arg-type]
    # which pairs do the exact rules already put in one group?
    dup_path = ctx.cfg.paths.quality_dir / "duplicates.parquet"
    rd = (
        pl.read_parquet(dup_path).select("rule", ID_COL, "group_id")
        if dup_path.exists()
        else pl.DataFrame(schema={"rule": pl.String, ID_COL: pl.Int64, "group_id": pl.Int64})
    )
    same = (
        scored.select(id_l, id_r)
        .join(rd.rename({ID_COL: id_l, "group_id": "g"}), on=id_l)
        .join(rd.rename({ID_COL: id_r, "group_id": "g"}), on=[id_r, "rule", "g"])
    )
    caught = (
        same.select(id_l, id_r).unique().with_columns(pl.lit(True).alias("caught_by_exact_rule"))
    )
    of_prior = (
        same.filter(pl.col("rule") == sp.prior_rule)
        .select(id_l, id_r)
        .unique()
        .join(scored, on=[id_l, id_r])["match_probability"]
    )
    scored = scored.join(caught, on=[id_l, id_r], how="left").with_columns(
        pl.col("caught_by_exact_rule").fill_null(False)
    )
    pairs = scored.filter(pl.col("match_probability") >= sp.threshold).sort(
        ["match_probability", id_l, id_r], descending=[True, False, False]
    )
    cross = 0
    if pairs.height and src:
        s = sample.select(ID_COL, src)
        cross = (
            pairs.join(s.rename({ID_COL: id_l, src: "s_l"}), on=id_l)
            .join(s.rename({ID_COL: id_r, src: "s_r"}), on=id_r)
            .filter(pl.col("s_l") != pl.col("s_r"))
            .height
        )
    qdir = ctx.cfg.paths.quality_dir
    qdir.mkdir(parents=True, exist_ok=True)
    pairs.write_parquet(qdir / "splink_pairs.parquet")
    (qdir / "splink_model.json").write_text(json.dumps(notes["model"], indent=2), encoding="utf-8")
    n_caught = int(pairs["caught_by_exact_rule"].sum())
    beyond = pairs.filter(~pl.col("caught_by_exact_rule"))
    # what keeps each pair from the exact rule: the comparisons below their closest level
    differs = pl.concat_list(
        _level_label(ctx, k, v) for k, v in notes["levels"].items()
    ).list.drop_nulls()
    ctx.tables["dq_splink_beyond"] = (
        beyond.with_columns(
            pl.when(differs.list.len() > 0)
            .then(differs.list.join(" + "))
            .otherwise(pl.lit("nothing (rounding of the raw values)"))
            .alias("differs_or_missing")
        )
        .group_by("differs_or_missing")
        .agg(
            pl.len().alias("pairs"),
            pl.col("match_probability").mean().alias("mean_probability"),
        )
        .sort(["pairs", "differs_or_missing"], descending=[True, False])
    )
    records = pl.concat([pairs[id_l], pairs[id_r]]).n_unique() if pairs.height else 0
    exact_p = {
        "pairs": of_prior.len(),
        "median": round(float(of_prior.median()), 3) if of_prior.len() else None,
        "max": round(float(of_prior.max()), 3) if of_prior.len() else None,  # type: ignore[arg-type]
        "share_above_threshold": round(float((of_prior >= sp.threshold).mean()), 3)
        if of_prior.len()
        else None,
    }
    ctx.facts["splink"] = {
        "months": sp.months,
        "require": sp.require,
        "block": sp.block,
        "records": sample.height,
        "truncated": sample.height >= sp.max_records,
        "block_pairs": block_pairs,
        "exact_pairs": exact,
        "prior": round(prior, 6),
        "prior_from": prior_note,
        "pairs": pairs.height,
        "records_in_pairs": records,
        "pairs_caught_by_exact_rules": n_caught,
        "pairs_beyond_exact_rules": beyond.height,
        "cross_source_pairs": cross,
        "threshold": sp.threshold,
        "exact_rule_pairs_scored": exact_p,
        "levels": {
            k: [{**lv, "u": round(lv["u"], 6)} for lv in v] for k, v in notes["levels"].items()
        },
        "unobserved_levels": notes["unobserved_levels"],
        "em_iterations": notes["em_iterations"],
    }
    ex = "; ".join(
        f"#{a}~#{b} (p={p:.2f})"
        for a, b, p in beyond.head(ctx.q.examples)
        .select(id_l, id_r, "match_probability")
        .iter_rows()
    )
    details = (
        f"{scope}, compared within {'+'.join(sp.block)} ({block_pairs:,} pairs); m from the "
        f"config, u by EM over those pairs ({notes['em_iterations']} iterations), prior {prior:.4f} from {prior_note}. "
        f"{n_caught:,} of the pairs are already caught by the exact rules; {cross:,} span two "
        "source systems. Candidates for review, not confirmed duplicates."
    )
    if exact_p["pairs"]:
        details += (
            f" The {exact_p['pairs']:,} pairs of the {sp.prior_rule} rule itself score a median "
            f"{exact_p['median']} (max {exact_p['max']})."
        )
    return [
        Check(
            cid,
            dim,
            title,
            "info",
            "info",
            observed=f"{pairs.height:,} pairs (p >= {sp.threshold}); {beyond.height:,} not caught "
            f"by the exact rules; {records:,} of {sample.height:,} records involved",
            affected=records,
            scope=sample.height,
            details=details,
            examples=ex,
        )
    ]


# =========================================================================== coverage
def check_coverage(ctx: Ctx) -> list[Check]:
    dim, out = "coverage", []
    gaps_path = ctx.cfg.paths.tables_dir / "temporal_gaps.csv"
    if gaps_path.exists():
        gaps = pl.read_csv(gaps_path, infer_schema_length=None)
        flagged = gaps.filter(pl.col("flagged")) if "flagged" in gaps.columns else gaps
        month_level = (
            flagged.filter(pl.col("level") == "month") if "level" in flagged.columns else flagged
        )
        ctx.facts["flagged_months"] = [
            (int(r["year"]), int(r["month"])) for r in month_level.to_dicts()
        ]
        out.append(
            Check(
                "coverage.monthly_gaps",
                dim,
                "Months recorded far below the rolling median (flagged by `thor ingest`)",
                "warn",
                judge(month_level.height == 0, "warn"),
                observed=f"{month_level.height} months, {flagged.height - month_level.height} month x country cells",
                expected="0 (known declines are excluded in ingest.gaps.ignore)",
                affected=month_level.height,
                details=", ".join(
                    f"{r['year']}-{int(r['month']):02d}" for r in month_level.to_dicts()
                ),
            )
        )
    else:
        out.append(
            skipped(
                "coverage.monthly_gaps", dim, "Monthly coverage gaps", "temporal_gaps.csv not found"
            )
        )

    out.extend(check_source_coverage(ctx))
    out.extend(check_heaping(ctx))

    if ctx.cfg.ingest.date_column in ctx.names:
        d = pl.col(ctx.cfg.ingest.date_column)
        dom = _c(ctx.lf.group_by(d.dt.day().alias("day")).len().sort("day"))
        days = dict(zip(dom["day"].to_list(), dom["len"].to_list(), strict=True))
        typical = float(np.median([days.get(k, 0) for k in range(2, 29)]))
        ratio = days.get(1, 0) / typical if typical else 0.0
        out.append(
            Check(
                "coverage.day_of_month_heaping",
                dim,
                "No default-date heaping on the 1st of the month",
                "warn",
                judge(ratio <= 1.5, "warn"),
                observed=f"day 1 = {ratio:.2f} x median day",
                expected="<= 1.5 x",
                affected=days.get(1, 0),
                scope=ctx.n,
            )
        )
        wd = _c(ctx.lf.group_by(d.dt.weekday().alias("weekday")).len().sort("weekday"))
        ctx.tables["dq_weekday"] = wd
        spread = wd["len"].min() / wd["len"].max() if wd.height else 0
        out.append(
            Check(
                "coverage.weekday_balance",
                dim,
                "Records are spread evenly over the weekdays",
                "info",
                "info",
                observed=f"least / most busy weekday = {spread:.2f}",
                details=", ".join(
                    f"{['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][r['weekday'] - 1]} {r['len']:,}"
                    for r in wd.to_dicts()
                ),
            )
        )
    return out


def _ym(k: int) -> str:
    return f"{k // 12}-{k % 12 + 1:02d}"


def active_span(monthly: pl.DataFrame, trim: float) -> tuple[int, int]:
    """First and last month index ``k`` after trimming ``trim`` of the records at each end.

    A source system that stopped reporting but left a few late (or early) stragglers would
    otherwise get an "active period" full of empty months.
    """
    m = monthly.sort("k").with_columns((pl.col("rows").cum_sum() / pl.col("rows").sum()).alias("c"))
    k0 = int(m.filter(pl.col("c") > trim)["k"].min())
    k1 = int(m.filter(pl.col("c") >= 1 - trim)["k"].min())
    return k0, max(k0, k1)


def split_periods(
    ks: list[int], is_low: list[bool], break_months: int
) -> tuple[list[int], list[tuple[int, int]]]:
    """Split a source's months into active periods; return (gap months, periods).

    A run of at least ``break_months`` low months is a break between two reporting periods
    (e.g. CACTA6570 reports in 1965 and 1970 while CACTA6669 covers the years in between);
    a shorter run inside a period is a gap.
    """
    gaps: list[int] = []
    periods: list[tuple[int, int]] = []
    start: int | None = None
    run: list[int] = []
    for k, low in zip(ks, is_low, strict=True):
        if low:
            run.append(k)
            continue
        if start is None:
            start = k
        elif len(run) >= break_months:
            periods.append((start, run[0] - 1))
            start = k
        else:
            gaps.extend(run)
        run = []
        end = k
    if start is not None:
        periods.append((start, end))
    return gaps, periods


def check_source_coverage(ctx: Ctx) -> list[Check]:
    """Months inside a source system's active period where that source is (nearly) silent."""
    q, dim = ctx.q, "coverage"
    src = q.source_column
    title = (
        f"Every source system ({src}) reports in every month of its active periods "
        f"(stragglers trimmed: {pct(q.source_trim, 1)} of its records at each end; "
        f">= {q.source_break_months} silent months end a period)"
    )
    if not src or ctx.missing(src, "year", "month"):
        return [skipped("coverage.source_gaps", dim, title, "no source column")]
    counts = _c(ctx.lf.group_by(src, "year", "month").len().rename({"len": "rows"}))
    counts = counts.sort(src, "year", "month", nulls_last=True)  # stable report order
    ctx.tables["dq_source_monthly"] = counts
    rows, gaps = [], []
    for (s,), g in counts.group_by(src, maintain_order=True):
        if s is None:
            continue
        idx = g.with_columns(
            (pl.col("year").cast(pl.Int32) * 12 + pl.col("month").cast(pl.Int32) - 1).alias("k")
        )
        k0, k1 = active_span(idx.select("k", "rows"), q.source_trim)
        full = (
            pl.DataFrame({"k": list(range(k0, k1 + 1))})
            .join(idx.select("k", "rows"), on="k", how="left")
            .fill_null(0)
        )
        med = float(full.filter(pl.col("rows") > 0)["rows"].median() or 0.0)
        is_low = (full["rows"] < q.source_gap_ratio * med).to_list()
        low_k, periods = split_periods(full["k"].to_list(), is_low, q.source_break_months)
        ctx.facts.setdefault("source_periods", {})[s] = periods
        for k in low_k:
            y, m = divmod(k, 12)
            n = int(full.filter(pl.col("k") == k)["rows"][0])
            gaps.append({src: s, "year": y, "month": m + 1, "rows": n, "source_median": med})
        rows.append(
            {
                src: s,
                "records": int(idx["rows"].sum()),
                "first_record": _ym(int(idx["k"].min())),
                "last_record": _ym(int(idx["k"].max())),
                "active_periods": ", ".join(f"{_ym(a)}..{_ym(b)}" for a, b in periods),
                "active_months": sum(b - a + 1 for a, b in periods),
                "median_rows": med,
                "gap_months": len(low_k),
            }
        )
    ctx.tables["dq_source_coverage"] = pl.DataFrame(rows)
    gaps_df = (
        pl.DataFrame(gaps)
        if gaps
        else pl.DataFrame(
            schema={
                src: pl.String,
                "year": pl.Int64,
                "month": pl.Int64,
                "rows": pl.Int64,
                "source_median": pl.Float64,
            }
        )
    )
    ctx.tables["dq_source_gaps"] = gaps_df
    ctx.facts["source_gaps"] = [(int(r["year"]), int(r["month"])) for r in gaps_df.to_dicts()]
    ctx.figures["source_coverage"] = fig_source_coverage(counts, src, gaps_df, ctx)
    out = [
        Check(
            "coverage.source_gaps",
            dim,
            title,
            "warn",
            judge(gaps_df.height == 0, "warn"),
            observed=f"{gaps_df.height} source-months below {pct(q.source_gap_ratio, 0)} of the source's median",
            expected="0",
            affected=gaps_df.height,
            details="; ".join(
                f"{r[src]} {r['year']}-{r['month']:02d}: {r['rows']:,} rows (median {num(r['source_median'])})"
                for r in gaps_df.head(10).to_dicts()
            ),
        )
    ]
    # periods in which several systems report: the classic source of cross-source duplicates
    by_month = counts.group_by("year", "month").agg(
        (pl.col("rows") / pl.col("rows").sum() >= 0.05).sum().alias("sources")
    )
    overlap = by_month.filter(pl.col("sources") >= 2).sort("year", "month")
    years = sorted({int(y) for y in overlap["year"]})
    out.append(
        Check(
            "coverage.source_overlap",
            dim,
            "Months where two or more source systems each hold >= 5% of the records",
            "info",
            "info",
            observed=f"{overlap.height} months",
            affected=overlap.height,
            scope=by_month.height,
            details=f"years: {', '.join(map(str, years))}" if years else "",
        )
    )
    return out


def check_heaping(ctx: Ctx) -> list[Check]:
    """Clock times far more frequent than a uniform day predicts (placeholders such as 0800)."""
    q, dim, out = ctx.q, "coverage", []
    heaped_all: dict[str, list[str]] = {}
    for col in q.time_columns:
        cid, title = (
            f"coverage.time_heaping.{col}",
            f"No single {col} value holds > {pct(q.time_heaping_max_share, 0)}",
        )
        if col not in ctx.names:
            out.append(skipped(cid, dim, title, f"column {col} not in data"))
            continue
        top = _c(
            ctx.lf.filter(pl.col(col).is_not_null())
            .group_by(col)
            .len()
            .with_columns((pl.col("len") / pl.col("len").sum()).alias("share"))
            .sort(["len", col], descending=[True, False])
            .head(12)
        )
        heaped = top.filter(pl.col("share") > q.time_heaping_max_share)
        heaped_all[col] = heaped[col].to_list()
        extra = int(heaped["len"].sum()) if heaped.height else 0
        ctx.tables[f"dq_time_top_{col}"] = top
        details = ""
        src = q.source_column
        if heaped.height and src and src in ctx.names:
            by_src = _c(
                ctx.lf.group_by(src).agg(
                    [(pl.col(col) == v).mean().alias(v) for v in heaped[col].to_list()]
                    + [pl.len().alias("rows")]
                )
            ).sort(["rows", src], descending=[True, False])
            ctx.tables[f"dq_time_heaping_by_source_{col}"] = by_src
            details = "by source: " + "; ".join(
                f"{r[src]} " + ", ".join(f"{v} {pct(r[v], 0)}" for v in heaped[col].to_list())
                for r in by_src.to_dicts()
            )
        out.append(
            Check(
                cid,
                dim,
                title,
                "warn",
                judge(heaped.height == 0, "warn"),
                observed=", ".join(f"{r[col]} {pct(r['share'], 1)}" for r in heaped.to_dicts())
                or f"top value {pct(top['share'][0] if top.height else 0, 1)}",
                expected=f"<= {pct(q.time_heaping_max_share, 0)} (uniform day: {pct(1 / 1440, 2)} per minute)",
                affected=extra,
                scope=ctx.n,
                details=details,
            )
        )
        if col == q.period_time_column and top.height:
            ctx.figures["time_heaping"] = fig_time_heaping(top, col, q.time_heaping_max_share, ctx)
    ctx.facts["heaped_times"] = heaped_all
    return out


# =========================================================================== accuracy
def check_accuracy(ctx: Ctx) -> list[Check]:
    from thor_synth.describe import tonnage_expr

    dim, out = "accuracy", []
    refs = load_references(ctx.cfg.paths.references_file)
    need = ["TGTCOUNTRY", "WEAPONTYPECLASS", "NUMWEAPONSDELIVERED", "WEAPONTYPEWEIGHT"]
    if refs.tonnage and not ctx.missing(*need, "year"):
        tons = _c(
            ctx.lf.group_by("TGTCOUNTRY", "year").agg(
                tonnage_expr(ctx.cfg).sum().alias("proxy_tons")
            )
        )
        rows = []
        for ref in refs.tonnage:
            # a figure published for a period is compared with the same years of the record
            y0, y1 = ref.years or (-(10**6), 10**6)
            p = float(
                tons.filter(
                    (pl.col("TGTCOUNTRY") == ref.country) & pl.col("year").is_between(y0, y1)
                )["proxy_tons"].sum()
            )
            published = ref.value * ctx.q.data_fraction
            ratio = p / published if published else float("nan")
            lo, hi = ref.expected_ratio
            rows.append(
                {
                    "country": ref.country,
                    "proxy_tons": p,
                    "published": ref.value,
                    "published_scaled": published,
                    "ratio": ratio,
                    "period": ref.period,
                    "years_compared": f"{ref.years[0]}-{ref.years[1]}" if ref.years else "all",
                    "source": ref.source,
                    "verified": ref.verified,
                }
            )
            out.append(
                Check(
                    f"accuracy.tonnage.{ref.country}",
                    dim,
                    f"Tonnage proxy for {ref.country} vs the published figure",
                    "warn",
                    judge(lo <= ratio <= hi, "warn"),
                    observed=f"{num(round(p))} vs {num(round(published))} {ref.unit} (ratio {ratio:.2f})"
                    + (
                        f"; published total x {ctx.q.data_fraction}"
                        if ctx.q.data_fraction != 1
                        else ""
                    ),
                    expected=f"ratio in [{lo}, {hi}] (proxy is a lower bound)",
                    details=f"{ref.claim} Source: {ref.source}{'' if ref.verified else ' (secondary, not verified here)'}",
                )
            )
        ctx.tables["dq_tonnage_vs_references"] = pl.DataFrame(rows)
    elif refs.tonnage:
        out.append(
            skipped("accuracy.tonnage", dim, "Tonnage vs published figures", "columns missing")
        )

    out.extend(check_counts(ctx, refs))

    flagged = set(ctx.facts.get("flagged_months", [])) | set(ctx.facts.get("source_gaps", []))
    if refs.reported_gaps and not ctx.missing("year", "month"):
        mc = _c(ctx.lf.group_by("year", "month").len())
        monthly = {(int(y), int(m)): n for y, m, n in mc.iter_rows()}
        typical = float(np.median(list(monthly.values()))) if monthly else 0.0
        sparse = {
            ym
            for g in refs.reported_gaps
            for ym in _months(g.start, g.end)
            if monthly.get(ym, 0) < ctx.q.source_gap_ratio * typical
        }
        flagged |= sparse
    for g in refs.reported_gaps:
        months = _months(g.start, g.end)
        hit = [m for m in months if m in flagged]
        cov = len(hit) / len(months)
        out.append(
            Check(
                f"accuracy.reported_gap.{g.start}",
                dim,
                f"Reported gap {g.start}..{g.end} is visible in the data",
                "warn",
                "pass" if cov == 1 else "warn",
                observed=f"{len(hit)}/{len(months)} months flagged",
                expected=f"all months flagged (ingest gap, source-system gap or < {pct(ctx.q.source_gap_ratio, 0)} of a median month)",
                details=f"{g.claim} Source: {g.source}{'' if g.verified else ' (secondary, not verified here)'}",
            )
        )
    out.extend(check_glossaries(ctx))
    out.extend(check_cambodia_sites(ctx))
    return out


def check_counts(ctx: Ctx, refs: References) -> list[Check]:
    """Record counts other people report for the file, next to the same count here.

    These never fail or warn: a count that differs says that the two files, or the two ways
    of counting, differ, and that is worth knowing before comparing results.
    """
    dim, out, rows = "accuracy", [], []
    for ref in refs.counts:
        cid = f"accuracy.count.{ref.name}"
        title = f"Record count `{ref.name}` vs the published count"
        cond = pl.sql_expr(ref.where) if ref.where else pl.lit(True)
        missing = ctx.missing(*cond.meta.root_names())
        if missing:
            out.append(
                skipped(cid, dim, title, f"not in this layout: {', '.join(sorted(missing))}")
            )
            continue
        got = int(_c(ctx.lf.filter(cond).select(pl.len())).item())
        published = ref.value * ctx.q.data_fraction
        diff = (got - published) / published if published else float("nan")
        ok = abs(diff) <= ref.tolerance
        rows.append(
            {
                "name": ref.name,
                "records": got,
                "published": ref.value,
                "difference": diff,
                "agrees": ok,
                "where": ref.where or "(every record)",
                "source": ref.source,
                "verified": ref.verified,
            }
        )
        out.append(
            Check(
                cid,
                dim,
                title,
                "info",
                judge(ok, "info"),
                observed=f"{got:,} vs {num(round(published))} ({got - published:+,.0f}; {diff:+.2%})"
                + (f"; published x {ctx.q.data_fraction}" if ctx.q.data_fraction != 1 else ""),
                expected=f"within {pct(ref.tolerance)}",
                details=f"{ref.claim} Counted as: {ref.where or 'every record'}. Source: {ref.source}"
                f"{'' if ref.verified else ' (secondary, not verified here)'}",
            )
        )
    if rows:
        ctx.tables["dq_counts_vs_references"] = pl.DataFrame(rows)
    return out


# =========================================================================== load weights
def check_weights(ctx: Ctx) -> list[Check]:
    """Recorded load weights against count x unit weight, per source system.

    Three patterns that a weight recorded ten times too large leaves behind: every figure of
    one source system ends in zero, the load weight is about ten times the number of weapons
    times their unit weight, and heavy bombers carry more than the aircraft can lift. The
    Cambodia tonnage was revised for this reason (``config/references.yaml``).
    """
    wc, dim, out = ctx.q.weights, "consistency", []
    if not wc.enabled:
        return out
    missing = ctx.missing(wc.loaded_column, wc.count_column, wc.unit_column)
    if missing:
        reason = f"columns missing: {', '.join(missing)}"
        return [
            skipped("consistency.load_weight", dim, "Load weight vs count x unit weight", reason)
        ]
    src = ctx.q.source_column
    by_source = bool(src) and src in ctx.names
    key = pl.col(src).cast(pl.String).fill_null("(none)") if by_source else pl.lit("all records")
    load, n, w = _num(wc.loaded_column), _num(wc.count_column), _num(wc.unit_column)
    has = load > 0
    both = has & (n > 0) & (w > 0)
    ratio = load / (n * w)
    lo, hi = wc.ratio_range
    t = _c(
        ctx.lf.group_by(key.alias("source")).agg(
            pl.len().alias("records"),
            has.sum().alias("with_load_weight"),
            (has & (load % 10 == 0)).sum().alias("ending_in_zero"),
            both.sum().alias("with_count_and_unit_weight"),
            ratio.filter(both).quantile(0.1).alias("ratio_p10"),
            ratio.filter(both).median().alias("ratio_median"),
            ratio.filter(both).quantile(0.9).alias("ratio_p90"),
        )
    ).sort("records", "source", descending=[True, False])
    t = t.with_columns(
        pl.when(pl.col("with_load_weight") > 0)
        .then(pl.col("ending_in_zero") / pl.col("with_load_weight"))
        .alias("share_ending_in_zero")
    )
    ctx.tables["dq_weight_reconciliation"] = t
    rows = t.to_dicts()
    unit = "source system" if by_source else "store"
    why = (
        "A weight recorded ten times too large leaves this pattern; it is the error reported "
        "for the Cambodia tonnage (`config/references.yaml`). The tonnage proxy of "
        "`thor describe` uses count x unit weight and never this column."
    )

    judged = [r for r in rows if r["with_load_weight"] >= wc.min_rows]
    title = f"Load weights of a {unit} do not all end in zero"
    if not judged:
        reason = f"no {unit} with {wc.min_rows:,} load weights"
        out.append(skipped("consistency.load_weight_trailing_zero", dim, title, reason))
    else:
        bad = [r for r in judged if r["share_ending_in_zero"] > wc.max_trailing_zero_share]
        out.append(
            Check(
                "consistency.load_weight_trailing_zero",
                dim,
                title,
                "warn",
                judge(not bad, "warn"),
                observed="; ".join(
                    f"{r['source']}: {pct(r['share_ending_in_zero'])} of {r['with_load_weight']:,}"
                    for r in judged
                ),
                expected=f"<= {pct(wc.max_trailing_zero_share, 0)} per {unit}",
                affected=sum(r["with_load_weight"] for r in bad),
                scope=sum(r["with_load_weight"] for r in judged),
                details=why,
            )
        )

    judged = [r for r in rows if r["with_count_and_unit_weight"] >= wc.min_rows]
    title = "Load weight agrees with count x unit weight"
    if not judged:
        reason = f"no {unit} with {wc.min_rows:,} records holding all three figures"
        out.append(skipped("consistency.load_weight_vs_count", dim, title, reason))
    else:
        bad = [r for r in judged if not lo <= r["ratio_median"] <= hi]
        out.append(
            Check(
                "consistency.load_weight_vs_count",
                dim,
                title,
                "warn",
                judge(not bad, "warn"),
                observed="; ".join(
                    f"{r['source']}: median ratio {r['ratio_median']:.2f} "
                    f"(P10 {r['ratio_p10']:.2f}, P90 {r['ratio_p90']:.2f}, "
                    f"n={r['with_count_and_unit_weight']:,})"
                    for r in judged
                ),
                expected=f"median ratio in [{lo:g}, {hi:g}] per {unit}",
                affected=sum(r["with_count_and_unit_weight"] for r in bad),
                scope=sum(r["with_count_and_unit_weight"] for r in judged),
                details=why,
            )
        )

    if not wc.heavy_bombers or ctx.missing(wc.aircraft_column, "AIRCRAFT_ROOT"):
        return out
    ac = _num(wc.aircraft_column)
    bomber = pl.col("AIRCRAFT_ROOT").is_in(wc.heavy_bombers) & (ac > 0)
    limit = wc.max_tons_per_aircraft * 2000.0
    bases = {
        "recorded": ("the recorded load weight", bomber & has, load / ac),
        "count_x_unit": ("count x unit weight", bomber & (n > 0) & (w > 0), n * w / ac),
    }
    r = _c(
        ctx.lf.select(
            *[ok.sum().alias(f"n_{k}") for k, (_, ok, _) in bases.items()],
            *[(ok & (v > limit)).sum().alias(f"bad_{k}") for k, (_, ok, v) in bases.items()],
            *[v.filter(ok).median().alias(f"median_{k}") for k, (_, ok, v) in bases.items()],
        )
    ).row(0, named=True)
    names = ", ".join(wc.heavy_bombers)
    for k, (label, ok, v) in bases.items():
        cid = f"consistency.bomber_load.{k}"
        title = f"Load per aircraft ({names}) from {label}"
        scope = int(r[f"n_{k}"] or 0)
        if scope == 0:
            out.append(skipped(cid, dim, title, f"no {names} record with the figures needed"))
            continue
        bad_n = int(r[f"bad_{k}"] or 0)
        share = bad_n / scope
        out.append(
            Check(
                cid,
                dim,
                title,
                "warn",
                judge(share <= wc.max_overload_share, "warn"),
                observed=f"{pct(share)} above {wc.max_tons_per_aircraft:g} tons "
                f"(median {r[f'median_{k}'] / 2000:.1f} tons per aircraft)",
                expected=f"<= {pct(wc.max_overload_share, 0)} above {wc.max_tons_per_aircraft:g} tons of 2,000 lb",
                affected=bad_n,
                scope=scope,
                examples=ctx.examples(
                    ctx.lf.filter(ok & (v > limit)),
                    [
                        "AIRCRAFT_ROOT",
                        wc.aircraft_column,
                        wc.loaded_column,
                        wc.count_column,
                        wc.unit_column,
                    ],
                )
                if bad_n
                else "",
            )
        )
    return out


def _find_col(columns: list[str], *keywords: str) -> str | None:
    """First column whose normalised name contains every keyword (glossary headers vary)."""
    for c in columns:
        n = c.upper().replace(" ", "").replace("_", "")
        if all(k in n for k in keywords):
            return c
    return None


def read_glossary(path: Path) -> pl.DataFrame:
    """A glossary CSV with every column as text.

    The public files end their lines with a bare carriage return and hold a few Windows-1252
    bytes: a plain CSV reader takes the first for one endless line and stops at the second.
    """
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return pl.read_csv(io.BytesIO(text.encode("utf-8")), infer_schema_length=0)


def code_key(e: pl.Expr) -> pl.Expr:
    """A code reduced to its letters and digits: F-4, F 4 and F4/ are one aircraft."""
    return e.str.to_uppercase().str.replace_all(r"[^A-Z0-9]", "")


def _upper(e: pl.Expr) -> pl.Expr:
    return e.str.strip_chars().str.to_uppercase()


def check_glossaries(ctx: Ctx) -> list[Check]:
    """Weapon/aircraft codes in the data vs the official THOR glossaries (if downloaded).

    Codes are compared on their letters and digits only: the aircraft glossary writes F-4
    where the records write F4. Where a glossary carries record counts or weapon classes,
    those are compared too.
    """
    out, dim, p = [], "accuracy", ctx.cfg.paths
    count_rows: list[pl.DataFrame] = []
    # an internal glossary is always written: one row per weapon type, for reviewing the rules
    if "WEAPONTYPE" in ctx.names:
        aggs = [pl.len().alias("rows")]
        for c in ("WEAPONTYPEWEIGHT", "WEAPONTYPECLASS", ctx.q.weapon_code_column):
            if c and c in ctx.names:
                aggs.append(pl.col(c).drop_nulls().mode().sort().first().alias(c))  # ties: smallest
        ctx.tables["dq_weapon_glossary_derived"] = _c(
            ctx.lf.filter(pl.col("WEAPONTYPE").is_not_null())
            .group_by("WEAPONTYPE")
            .agg(aggs)
            .sort(["rows", "WEAPONTYPE"], descending=[True, False])
        )
    for kind, path, col in (
        ("weapons", p.weapons_glossary, "WEAPONTYPE"),
        ("aircraft", p.aircraft_glossary, "AIRCRAFT_ROOT"),
    ):
        cid, title = (
            f"accuracy.glossary.{kind}",
            f"Every {col} value is listed in the THOR {kind} glossary",
        )
        if col not in ctx.names:
            out.append(skipped(cid, dim, title, f"column {col} not in data"))
            continue
        if not Path(path).exists():
            out.append(
                skipped(
                    cid,
                    dim,
                    title,
                    f"{Path(path).name} not found; get it with `scripts/fetch_data.py` "
                    "or from the Kaggle release (see README)",
                )
            )
            continue
        try:
            gl = read_glossary(path)
        except (OSError, pl.exceptions.PolarsError) as e:
            out.append(skipped(cid, dim, title, f"{Path(path).name} could not be read: {e}"))
            continue
        key = (
            _find_col(gl.columns, "WEAPON", "TYPE")
            if kind == "weapons"
            else _find_col(gl.columns, "ROOT") or _find_col(gl.columns, "AIRCRAFT", "NAME")
        ) or _find_col(gl.columns, "WEAPON" if kind == "weapons" else "AIRCRAFT")
        if key is None:
            out.append(skipped(cid, dim, title, f"no key column recognised in {list(gl.columns)}"))
            continue
        gl = gl.with_columns(code_key(pl.col(key)).alias("_k")).filter(
            pl.col("_k").str.len_chars() > 0
        )
        known, written = set(gl["_k"].to_list()), set(gl.select(_upper(pl.col(key)))[key].to_list())
        counts = _c(ctx.lf.filter(pl.col(col).is_not_null()).group_by(col).len()).with_columns(
            code_key(pl.col(col)).alias("_k"),
            _upper(pl.col(col)).is_in(list(written)).alias("_as_written"),
        )
        unknown = counts.filter(~pl.col("_k").is_in(list(known))).sort(
            ["len", col], descending=[True, False]
        )
        bad = int(unknown["len"].sum()) if unknown.height else 0
        scope = int(counts["len"].sum())
        as_written = int(counts.filter(pl.col("_as_written"))["len"].sum())
        out.append(
            Check(
                cid,
                dim,
                title,
                "warn",
                judge(bad / max(scope, 1) <= 0.01, "warn"),
                observed=f"{pct(bad / max(scope, 1))} of records ({unknown.height} values) not in the glossary",
                expected="<= 1%",
                affected=bad,
                scope=scope,
                details=f"glossary key column {key!r}, compared on letters and digits only "
                f"({pct(as_written / max(scope, 1))} of records are spelled as in the glossary); "
                + "; ".join(f"{r[col]}: {r['len']:,}" for r in unknown.head(8).to_dicts()),
            )
        )
        wcol = _find_col(gl.columns, "WEIGHT") if kind == "weapons" else None
        if wcol and "WEAPONTYPEWEIGHT" in ctx.names:
            ref = (
                gl.select("_k", pl.col(wcol).cast(pl.Float64, strict=False).alias("_w"))
                .drop_nulls()
                .unique("_k")
            )
            data = _c(
                ctx.lf.filter(pl.col(col).is_not_null())
                .group_by(code_key(pl.col(col)).alias("_k"))
                .agg(
                    pl.col("WEAPONTYPEWEIGHT").drop_nulls().mode().first().alias("w"),
                    pl.len(),
                    pl.col(col).mode().first().alias("name"),
                )
            )
            j = data.join(ref, on="_k")
            diff = j.filter((pl.col("w") - pl.col("_w")).abs() > 0.5)
            out.append(
                Check(
                    "accuracy.glossary.weapon_weight",
                    dim,
                    "Unit weights in the data match the weapons glossary",
                    "warn",
                    judge(diff.height == 0, "warn"),
                    observed=f"{diff.height} of {j.height} weapon types differ",
                    expected="0",
                    affected=int(diff["len"].sum()) if diff.height else 0,
                    scope=int(j["len"].sum()) if j.height else 0,
                    details="; ".join(
                        f"{r['name']}: data {num(r['w'])} vs glossary {num(r['_w'])}"
                        for r in diff.head(6).to_dicts()
                    ),
                )
            )
        ccol = _find_col(gl.columns, "COUNT")
        if ccol:
            c, rows = _glossary_counts(ctx, kind, col, gl, key, ccol, counts)
            out.append(c)
            if rows is not None:
                count_rows.append(rows)
        kcol = _find_col(gl.columns, "CLASS") if kind == "weapons" else None
        if kcol and "WEAPONTYPECLASS" in ctx.names:
            out.append(_glossary_classes(ctx, gl, kcol))
    if count_rows:
        ctx.tables["dq_glossary_counts"] = pl.concat(count_rows).sort(
            pl.col("difference").abs(), "glossary", "glossary_key", descending=[True, False, False]
        )
    return out


def _glossary_counts(
    ctx: Ctx,
    kind: str,
    col: str,
    gl: pl.DataFrame,
    key: str,
    ccol: str,
    counts: pl.DataFrame,
) -> tuple[Check, pl.DataFrame | None]:
    """Records per code here against the count the glossary states for it."""
    cid, title = (
        f"accuracy.glossary.{kind}_counts",
        f"Records per {col} value match the counts in the {kind} glossary",
    )
    if ctx.q.data_fraction != 1:
        return skipped(cid, "accuracy", title, "counts are compared on the full file only"), None
    dropped = {t.upper() for t in ctx.cfg.ingest.null_tokens}  # ingest reads these as missing
    spelled = _upper(pl.col(key))
    ref = (
        gl.filter(~spelled.is_in(list(dropped)))
        .with_columns(pl.len().over(spelled).alias("listed"))
        .unique(spelled, keep="first", maintain_order=True)  # an entry listed twice counts once
        .group_by("_k", maintain_order=True)  # two spellings of one code add up
        .agg(
            pl.col(key).first().alias("glossary_key"),
            pl.col(ccol).cast(pl.Int64, strict=False).sum().alias("glossary_count"),
            pl.col("listed").max(),
        )
    )
    j = (
        ref.join(counts.group_by("_k").agg(pl.col("len").sum().alias("records")), on="_k", how="left")
        .with_columns(pl.col("records").fill_null(0).cast(pl.Int64))
        .with_columns((pl.col("records") - pl.col("glossary_count")).alias("difference"))
        .sort(pl.col("difference").abs(), "glossary_key", descending=[True, False])
    )  # fmt: skip
    tol = ctx.q.glossary_count_tolerance
    off = j.filter(pl.col("difference").abs() > tol * pl.col("glossary_count"))
    same = int((j["difference"] == 0).sum())
    table = j.select(pl.lit(kind).alias("glossary"), "glossary_key", "records", "glossary_count", "difference", "listed")  # fmt: skip
    return (
        Check(
            cid,
            "accuracy",
            title,
            "info",
            judge(off.height <= 0.05 * j.height, "info"),
            observed=f"{j.height - off.height} of {j.height} values within {pct(tol, 0)} of the "
            f"glossary's count ({same} identical); {int(j['records'].sum()):,} records here, "
            f"{int(j['glossary_count'].sum()):,} there",
            expected=">= 95% of the values",
            affected=off.height,
            scope=j.height,
            details=f"count column {ccol!r}. "
            + "; ".join(
                f"{r['glossary_key']}: {r['records']:,} here, {r['glossary_count']:,} in the glossary"
                + (f" (listed {r['listed']} times there)" if r["listed"] > 1 else "")
                for r in off.head(6).to_dicts()
            ),
        ),
        table,
    )


def _glossary_classes(ctx: Ctx, gl: pl.DataFrame, kcol: str) -> Check:
    """The derived weapon class against the class the glossary files each weapon under."""
    mapping = ctx.q.glossary_classes
    data = _c(
        ctx.lf.filter(pl.col("WEAPONTYPE").is_not_null() & pl.col("WEAPONTYPECLASS").is_not_null())
        .group_by("WEAPONTYPE")
        .agg(pl.col("WEAPONTYPECLASS").mode().sort().first().alias("class"), pl.len().alias("records"))
    ).with_columns(code_key(pl.col("WEAPONTYPE")).alias("_k"))  # fmt: skip
    ref = gl.select("_k", _upper(pl.col(kcol)).alias("glossary_class")).drop_nulls().unique("_k")
    j = data.join(ref, on="_k").with_columns(
        (pl.col("class").replace(mapping) == pl.col("glossary_class")).alias("agrees")
    )
    ctx.tables["dq_glossary_weapon_class"] = (
        j.group_by("class", "glossary_class", "agrees")
        .agg(pl.len().alias("weapon_types"), pl.col("records").sum())
        .sort(["records", "class", "glossary_class"], descending=[True, False, False])
    )
    off = j.filter(~pl.col("agrees")).sort(["records", "WEAPONTYPE"], descending=[True, False])
    bad, scope = int(off["records"].sum()), int(j["records"].sum())
    return Check(
        "accuracy.glossary.weapon_class",
        "accuracy",
        "Derived weapon classes agree with the classes of the weapons glossary",
        "info",
        "info",
        observed=f"{pct(bad / max(scope, 1))} of records ({off.height} of {j.height} weapon types) "
        "are in another class in the glossary",
        affected=bad,
        scope=scope,
        details=f"glossary class column {kcol!r}; derived classes are mapped by "
        "`quality.glossary_classes`. "
        + "; ".join(
            f"{r['WEAPONTYPE']}: {r['class']} here, {r['glossary_class']} there ({r['records']:,})"
            for r in off.head(6).to_dicts()
        ),
    )


# =========================================================================== Cambodia sites
DAY_APART_KM = 1e5  # two days are further apart than any two points of the theatre


def nearest_same_day(
    a: tuple[np.ndarray, np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """For each point of ``a`` the nearest point of ``b`` with the same day.

    Points are (day number, latitude, longitude). Returns the great-circle distance in km
    (inf where ``b`` has nothing that day) and the position of that point in ``b``.
    """
    from scipy.spatial import cKDTree

    if not len(b[0]) or not len(a[0]):
        return np.full(len(a[0]), np.inf), np.zeros(len(a[0]), dtype=np.int64)
    shrink = math.cos(math.radians(float(np.mean(b[1]))))

    def flat(p: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        day, lat, lon = (np.asarray(v, dtype=float) for v in p)
        return np.c_[day * DAY_APART_KM, lat * KM_PER_DEGREE, lon * KM_PER_DEGREE * shrink]

    _, i = cKDTree(flat(b)).query(flat(a))
    km = haversine_km(a[1], a[2], np.asarray(b[1])[i], np.asarray(b[2])[i])
    return np.where(np.asarray(a[0]) == np.asarray(b[0])[i], km, np.inf), i


def read_sites(path: Path, date: str, lat: str, lon: str) -> pl.DataFrame:
    """Day, latitude and longitude of each row of a sites file (rows lacking one are dropped)."""
    raw = pl.read_csv(path, infer_schema_length=0, encoding="utf8-lossy")
    missing = [c for c in (date, lat, lon) if c not in raw.columns]
    if missing:
        raise KeyError(f"no column {', '.join(missing)}")
    return raw.select(
        pl.col(date).str.slice(0, 10).str.replace_all("/", "-").str.to_date("%Y-%m-%d", strict=False).alias("day"),
        pl.col(lat).cast(pl.Float64, strict=False).alias("lat"),
        pl.col(lon).cast(pl.Float64, strict=False).alias("lon"),
    ).drop_nulls()  # fmt: skip


def _points(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return df["day"].cast(pl.Int32).to_numpy(), df["lat"].to_numpy(), df["lon"].to_numpy()


def check_cambodia_sites(ctx: Ctx) -> list[Check]:
    """The record against another copy of the Cambodia strikes, site by site.

    The file lists the sites struck in Cambodia, one row per site, day and load. It descends
    from the same wartime databases but was prepared by other people, so it tests the dates,
    coordinates and target countries of this copy: is each site here on the same day, and
    does the record say it was in Cambodia?
    """
    dim, c, ic = "accuracy", ctx.q.cambodia_sites, ctx.cfg.ingest
    path = Path(ctx.cfg.paths.cambodia_sites)
    cid, title = (
        "accuracy.cambodia_sites.found",
        f"Sites of the Cambodia file have a record here on the same day within {c.max_km:g} km",
    )
    if not c.enabled:
        return []
    if not path.exists():
        return [skipped(cid, dim, title, f"{path.name} not found; get it with `scripts/fetch_data.py`")]  # fmt: skip
    missing = ctx.missing(ic.date_column, ic.lat_column, ic.lon_column, "TGTCOUNTRY")
    if missing:
        return [skipped(cid, dim, title, f"not in this layout: {', '.join(missing)}")]
    if ctx.q.data_fraction != 1:
        return [skipped(cid, dim, title, "needs the full file: a sample holds a share of the records")]  # fmt: skip
    try:
        sites = read_sites(path, c.date_column, c.lat_column, c.lon_column)
    except (OSError, KeyError, pl.exceptions.PolarsError) as e:
        return [skipped(cid, dim, title, f"{path.name} could not be read: {e}")]
    if not sites.height:
        return [skipped(cid, dim, title, f"no usable row in {path.name}")]
    pad = 2 * c.max_km / KM_PER_DEGREE
    near = pl.col(ic.lat_column).is_between(
        sites["lat"].min() - pad, sites["lat"].max() + pad
    ) & pl.col(ic.lon_column).is_between(sites["lon"].min() - pad, sites["lon"].max() + pad)
    rec = _c(
        ctx.lf.filter(
            pl.col(ic.date_column).is_not_null()
            & pl.col(ic.lat_column).is_not_null()
            & pl.col(ic.lon_column).is_not_null()
            & (near | (pl.col("TGTCOUNTRY") == c.country))
        ).select(
            pl.col(ic.date_column).alias("day"),
            pl.col(ic.lat_column).cast(pl.Float64).alias("lat"),
            pl.col(ic.lon_column).cast(pl.Float64).alias("lon"),
            pl.col("TGTCOUNTRY").alias("country"),
            pl.col(ORIG_FORMAT_COL).alias("format")
            if ORIG_FORMAT_COL in ctx.names
            else pl.lit(None, pl.String).alias("format"),
        )
    )
    rec = rec.sort("day", "lat", "lon", "format", "country", nulls_last=True)
    stated = rec.filter(pl.col("country") == c.country)
    km, i = nearest_same_day(_points(sites), _points(rec))
    km_stated, _ = nearest_same_day(_points(sites), _points(stated))
    km_back, _ = nearest_same_day(_points(stated), _points(sites))
    sites = sites.with_columns(
        pl.Series("km", km),
        pl.Series("found", km <= c.max_km),
        pl.Series("stated", km_stated <= c.max_km),
        (rec["format"][i] if rec.height else pl.Series([None] * sites.height, dtype=pl.String)).alias("format"),
    )  # fmt: skip
    stated = stated.with_columns(pl.Series("found", km_back <= c.max_km))
    n, found = sites.height, int(sites["found"].sum())
    hit = sites.filter(pl.col("found"))
    by_year = (
        sites.group_by(pl.col("day").dt.year().alias("year"))
        .agg(
            pl.len().alias("sites"),
            pl.col("found").mean().alias("found_share"),
            (pl.col("km").filter(pl.col("found")).median() * 1000).alias("median_m"),
            pl.col("stated").mean().alias("stated_share"),
        )
        .join(
            stated.group_by(pl.col("day").dt.year().alias("year")).agg(
                pl.len().alias("records"), pl.col("found").mean().alias("records_in_file")
            ),
            on="year",
            how="full",
            coalesce=True,
        )
        .sort("year")
    )
    ctx.tables["dq_cambodia_sites"] = by_year
    by_format = (
        hit.group_by("format")
        .agg(pl.len().alias("sites"), (pl.col("km").median() * 1000).alias("median_m"))
        .sort(["sites", "format"], descending=[True, False])
    )
    ctx.facts["cambodia_sites"] = {
        "sites": n,
        "found": found,
        "stated": int(sites["stated"].sum()),
        "median_m": float(hit["km"].median() * 1000) if found else None,
        "records": stated.height,
        "records_in_file": int(stated["found"].sum()),
    }
    out = [
        Check(
            cid,
            dim,
            title,
            "warn",
            judge(found / n >= c.min_found_share, "warn"),
            observed=f"{pct(found / n)} of {n:,} sites"
            + (f" (median distance {hit['km'].median() * 1000:,.0f} m)" if found else ""),
            expected=f">= {pct(c.min_found_share, 0)}",
            affected=n - found,
            scope=n,
            details=f"File {path.name}. {c.source}. Median distance by the format of the "
            "record's coordinate: "
            + "; ".join(
                f"{r['format'] or 'no format'} {r['median_m']:,.0f} m ({r['sites']:,} sites)"
                for r in by_format.head(4).to_dicts()
            ),
        )
    ]
    if found:
        n_stated = int(hit["stated"].sum())
        others = hit.filter(~pl.col("stated"))
        reach = []  # what the records within reach of those sites state instead
        for (name,), part in rec.partition_by("country", as_dict=True).items():
            if name != c.country and others.height:
                km_c, _ = nearest_same_day(_points(others), _points(part))
                reach.append((int((km_c <= c.max_km).sum()), name or "no country"))
        reach.sort(key=lambda t: (-t[0], t[1]))
        out.append(
            Check(
                "accuracy.cambodia_sites.country",
                dim,
                f"Records at the sites of the Cambodia file state {c.country} as target country",
                "info",
                "info",
                observed=f"{pct(n_stated / found)} of the {found:,} sites found have such a record "
                f"within {c.max_km:g} km on the day",
                affected=found - n_stated,
                scope=found,
                details=f"The records within {c.max_km:g} km of the other sites state: "
                + "; ".join(f"{name} at {n:,} sites" for n, name in reach if n)
                + " (a site can have records of several countries).",
            )
        )
    if stated.height:
        back = int(stated["found"].sum())
        out.append(
            Check(
                "accuracy.cambodia_sites.records",
                dim,
                f"Records with {c.country} as target country are in the Cambodia file",
                "info",
                "info",
                observed=f"{pct(back / stated.height)} of {stated.height:,} records with "
                f"coordinates have a site of the same day within {c.max_km:g} km",
                affected=stated.height - back,
                scope=stated.height,
                details="By year: "
                + "; ".join(
                    f"{r['year']} {pct(r['records_in_file'], 0)}"
                    for r in by_year.filter(pl.col("records") >= 1000).to_dicts()
                ),
            )
        )
    return out


# =========================================================================== drift
def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Population stability index between two distributions over the same categories."""
    e = np.clip(expected / max(expected.sum(), 1), eps, None)
    a = np.clip(actual / max(actual.sum(), 1), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def check_drift(ctx: Ctx) -> list[Check]:
    q, out = ctx.q, []
    if "year" not in ctx.names:
        return [skipped("drift", "drift", "Year-over-year drift", "no year column")]
    rows = []
    for col in q.drift_columns:
        cid, title = f"drift.psi.{col}", f"Year-over-year stability of {col} (PSI)"
        if col not in ctx.names:
            out.append(skipped(cid, "drift", title, f"column {col} not in data"))
            continue
        top = _c(
            ctx.lf.group_by(col)
            .len()
            .sort(["len", col], descending=[True, False])
            .head(q.drift_top_k)
        )[col].to_list()
        cat = (
            pl.when(pl.col(col).is_in([t for t in top if t is not None]))
            .then(pl.col(col))
            .otherwise(pl.lit("__OTHER__"))
        )
        ct = (
            _c(ctx.lf.group_by("year", cat.alias("cat")).len())
            .pivot(on="cat", index="year", values="len")
            .fill_null(0)
            .sort("year")
        )
        cats = [c for c in ct.columns if c != "year"]
        mat = ct.select(cats).to_numpy().astype(float)
        years = ct["year"].to_list()
        pairs = [(years[i - 1], years[i], psi(mat[i - 1], mat[i])) for i in range(1, len(years))]
        for y0, y1, v in pairs:
            rows.append({"column": col, "from_year": y0, "to_year": y1, "psi": v})
        high = [(y0, y1, v) for y0, y1, v in pairs if v > q.psi_warn]
        worst = max(pairs, key=lambda t: t[2]) if pairs else None
        out.append(
            Check(
                cid,
                "drift",
                title,
                "info",
                "info",
                observed=f"max PSI {worst[2]:.2f} ({worst[0]}->{worst[1]})" if worst else "n/a",
                expected=f"PSI > {q.psi_warn} marks a major shift",
                affected=len(high),
                scope=len(pairs),
                details=", ".join(f"{a}->{b}: {v:.2f}" for a, b, v in high),
            )
        )
    if rows:
        ctx.tables["dq_drift_psi"] = pl.DataFrame(rows)
    return out


# =========================================================================== figures
def fig_source_coverage(counts: pl.DataFrame, src: str, gaps: pl.DataFrame, ctx: Ctx) -> Path:
    order = (
        counts.group_by(src)
        .agg(pl.col("rows").sum())
        .sort(["rows", src], descending=[True, False])[src]
        .to_list()
    )
    order = [s for s in order if s is not None]
    colors = plotting.category_colors(order)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    plotting.shade_phases(ax, ctx.cfg.phases)
    periods = ctx.facts.get("source_periods", {})
    for s in order:
        g = counts.filter(pl.col(src) == s)
        have = {
            int(y) * 12 + int(m) - 1: n
            for y, m, n in zip(g["year"], g["month"], g["rows"], strict=True)
        }
        ks = range(min(have), max(have) + 1)
        inside = {k for a, b in periods.get(s, []) for k in range(a, b + 1)}
        # silent months inside an active period drop to zero; outside they break the line
        ys = [have.get(k, 0 if k in inside else np.nan) for k in ks]
        dates = [dt.date(k // 12, k % 12 + 1, 15) for k in ks]
        ax.plot(
            dates,
            ys,
            color=colors[s],
            lw=1.6,
            label=f"{s} ({int(g['rows'].sum()):,})",
            zorder=3,
        )
    if gaps.height:
        gd = [dt.date(int(r["year"]), int(r["month"]), 15) for r in gaps.to_dicts()]
        ax.scatter(
            gd,
            [0] * len(gd),
            marker="v",
            s=46,
            color=plotting.INK,
            zorder=4,
            label="source-month gap",
        )
    ax.yaxis.set_major_formatter(plotting.human_fmt)
    ax.set_ylabel("records per month")
    ax.set_title("Records per month by source system", pad=22)
    plotting.subtitle(
        ax,
        "THOR merges several 1960s-70s reporting systems; a gap marker is a month in which a system that was active went (nearly) silent",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=len(order) + 1, frameon=False)
    plotting.date_axis(ax)
    return plotting.finish(fig, ctx.cfg.paths.figures_dir / "dq_source_coverage.png")


def fig_time_heaping(top: pl.DataFrame, col: str, limit: float, ctx: Ctx) -> Path:
    top = top.head(10)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [str(v) for v in top[col].to_list()]
    shares = [v * 100 for v in top["share"].to_list()]
    plotting.barh(ax, labels, shares, value_fmt="{:.1f}%")
    ax.axvline(limit * 100, color=plotting.INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(
        limit * 100,
        len(labels) - 0.3,
        f"  threshold {limit:.0%}",
        fontsize=7.5,
        color=plotting.INK2,
        va="bottom",
    )
    ax.set_xlabel("% of records")
    ax.set_title(f"Most frequent {col} values", pad=20)
    plotting.subtitle(
        ax, f"A uniform day would give each minute {1 / 1440:.2%}; tall bars are placeholder times"
    )
    ax.xaxis.set_major_formatter(plotting.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    return plotting.finish(fig, ctx.cfg.paths.figures_dir / "dq_time_heaping.png")


def fig_null_by_source(by_src: pl.DataFrame, src: str, cols: list[str], ctx: Ctx) -> Path | None:
    if not cols or by_src.height == 0:
        return None
    df = by_src.filter(pl.col(src).is_not_null())
    mat = df.select(cols).to_numpy().astype(float).T * 100  # rows: columns, cols: sources
    fig, ax = plt.subplots(figsize=(1.5 * df.height + 3.2, 0.42 * len(cols) + 1.6))
    im = ax.imshow(mat, cmap=plotting.SEQ_CMAP, vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(cols)), cols)
    ax.set_xticks(
        range(df.height), [f"{s}\n{r:,} rows" for s, r in zip(df[src], df["rows"], strict=True)]
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(
                j,
                i,
                f"{v:.0f}%",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if v > 60 else plotting.INK,
            )
    ax.set_title("Null share of key columns by source system", pad=34)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("% null")
    cb.outline.set_visible(False)
    return plotting.finish(fig, ctx.cfg.paths.figures_dir / "dq_null_by_source.png")


# =========================================================================== report
SUITE: list[Callable[[Ctx], list[Check]]] = [
    check_schema,
    check_contract,  # reads the store partition by partition
    check_completeness,
    check_coverage,  # before validity/consistency: finds placeholder times they exclude
    check_validity,
    check_consistency,
    check_weights,
    check_uniqueness,
    check_near_duplicates,  # after the rule-based duplicates it is compared with
    check_accuracy,
    check_drift,
]


def run_suite(cfg: Settings, lf: pl.LazyFrame | None = None) -> Suite:
    lf = lf if lf is not None else scan_thor(cfg)
    names = lf.collect_schema().names()
    n = _c(lf.select(pl.len())).item()
    ctx = Ctx(cfg=cfg, lf=lf, names=names, n=n)
    checks: list[Check] = []
    for fn in SUITE:
        with timed(f"quality: {fn.__name__}"):
            try:
                checks.extend(fn(ctx))
            except Exception as e:  # one broken check must not hide the others
                logger.exception(f"{fn.__name__} raised")
                checks.append(
                    Check(
                        fn.__name__,
                        fn.__name__.removeprefix("check_"),
                        fn.__name__,
                        "error",
                        "fail",
                        details=f"check raised: {type(e).__name__}: {str(e).splitlines()[0]}",
                    )
                )
    checks.sort(key=lambda c: DIMENSIONS.index(c.dimension) if c.dimension in DIMENSIONS else 99)
    ctx.facts["rows"] = n
    return Suite(checks, ctx.tables, ctx.figures, ctx.facts)


CALENDAR_COLS = {"year", "month", "from_year", "to_year", "weekday"}


def _esc(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")


def write_report(cfg: Settings, suite: Suite) -> Path:
    p = cfg.paths
    rep = p.reports_dir
    counts = suite.counts()
    lines = [
        "# Data quality",
        "",
        "> Generated by `thor quality`. Checks never modify the data: duplicates are flagged in "
        "`data/processed/quality/duplicates.parquet`, every other finding is reported here. "
        "Thresholds live in `config/default.yaml` (`quality`); external figures in `config/references.yaml`.",
        "",
        f"**{suite.facts.get('rows', 0):,} records**, {len(suite.checks)} checks: "
        + ", ".join(
            f"{counts[s]} {s}" for s in ("fail", "warn", "info", "skipped", "pass") if counts[s]
        ),
        "",
        "Status: **pass** rule holds · **warn** rule violated (warning severity) · **fail** rule violated "
        "(error severity: an impossible value, or an invariant the pipeline relies on) · **info** "
        "descriptive, no threshold · **skipped** "
        "column, file or library not available.",
        "",
        "## Scorecard",
        "",
        "| dimension | pass | warn | fail | info | skipped |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for d in DIMENSIONS:
        cs = [c for c in suite.checks if c.dimension == d]
        if cs:
            lines.append(
                f"| {d} | "
                + " | ".join(
                    str(sum(c.status == s for c in cs))
                    for s in ("pass", "warn", "fail", "info", "skipped")
                )
                + " |"
            )
    findings = sorted(
        (c for c in suite.checks if c.status in ("fail", "warn")),
        key=lambda c: (STATUS_ORDER[c.status], -(c.affected or 0)),
    )
    lines += ["", "## Findings", ""]
    if not findings:
        lines.append("No rule is violated.")
    for c in findings:
        lines.append(
            f"* **{c.status.upper()}** `{c.id}`: {c.title}. Observed {_esc(c.observed)} "
            f"(expected {_esc(c.expected)}). {_esc(c.details)}"
            + (f" Examples: {_esc(c.examples)}." if c.examples else "")
        )
    lines += [
        "",
        "## All checks",
        "",
        "| status | check | observed | expected | affected / scope |",
        "|---|---|---|---|---:|",
    ]
    for c in suite.checks:
        aff = (
            f"{c.affected:,} / {c.scope:,}"
            if c.affected is not None and c.scope
            else (f"{c.affected:,}" if c.affected is not None else "")
        )
        lines.append(
            f"| {c.status} | `{c.id}`<br>{_esc(c.title)} | {_esc(c.observed)} | {_esc(c.expected)} | {aff} |"
        )

    def table(key: str, title: str, cols: list[str] | None = None, n: int = 20) -> None:
        df = suite.tables.get(key)
        if df is None or df.height == 0:
            return
        df = df.select(cols) if cols else df
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| " + " | ".join(df.columns) + " |",
                "|" + "---|" * len(df.columns),
            ]
        )
        for r in df.head(n).iter_rows():
            cells = []
            for name, v in zip(df.columns, r, strict=True):
                if isinstance(v, float) and v.is_integer() and abs(v) >= 1:
                    cells.append(f"{v:,.0f}")
                elif isinstance(v, float):
                    digits = 3 if abs(v) < 10 else 2 if abs(v) < 100 else 0
                    cells.append(f"{v:,.{digits}f}")
                elif v is None:
                    cells.append("")
                elif isinstance(v, int) and not isinstance(v, bool):
                    cells.append(str(v) if name in CALENDAR_COLS else f"{v:,}")
                else:
                    cells.append(_esc(str(v)))
            lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Details"]
    if "source_coverage" in suite.figures:
        lines += [
            "",
            f"![Records per month by source system]({rel(suite.figures['source_coverage'], rep)})",
        ]
    table("dq_source_coverage", "Source systems")
    table("dq_source_gaps", "Source-month gaps")
    table(
        "dq_duplicate_rules",
        "Duplicate rules",
        [
            "rule",
            "applicable_records",
            "applicable_share",
            "duplicate_groups",
            "extra_copies",
            "extra_share_of_applicable",
            "max_group_size",
            "cross_source_groups",
        ],
    )
    lines += [
        "",
        "**What a duplicate flag means here.** Rows of one flight share the flight callsign, "
        "date, aircraft, time over target and target. THOR's own FAQ treats rows that agree on "
        "all of these as possible duplicates, but the record cannot tell a duplicate entry from "
        "two aircraft of the same flight reported separately. The flags are therefore "
        "*candidates*: an analysis can drop them with `with_duplicate_flags` and compare.",
    ]
    sp = suite.facts.get("splink")
    if sp:
        ep = sp["exact_rule_pairs_scored"]
        lines += [
            "",
            f"**Near-duplicates (Splink).** A Fellegi–Sunter model compares the rows of one "
            f"flight ({' + '.join(sp['block'])}) on the remaining columns: {sp['block_pairs']:,} "
            f"pairs among {sp['records']:,} records with {', '.join(sp['require'])}. "
            "How a record entered twice looks (m) is set in the config; how two different rows of "
            "one flight look (u) is estimated by EM over the pairs; the prior "
            f"({sp['prior']:.4f}) comes from {sp['prior_from']}. "
            f"{sp['pairs']:,} pairs reach a match probability of {sp['threshold']}: "
            f"{sp['pairs_caught_by_exact_rules']:,} are already caught by the exact rules and "
            f"**{sp['pairs_beyond_exact_rules']:,} are not** (the table below says what keeps "
            f"them from the exact rules); {sp['cross_source_pairs']:,} span two source systems.",
        ]
        if ep["pairs"]:
            lines[-1] += (
                f" The {ep['pairs']:,} pairs of the exact rule itself score a median of "
                f"{ep['median']}; {ep['share_above_threshold']:.0%} of them reach the cut."
            )
        lines[-1] += (
            " Pairs (with `caught_by_exact_rule` and per-comparison match weights): "
            "`data/processed/quality/splink_pairs.parquet`; model: `splink_model.json`."
        )
        table("dq_splink_beyond", "Splink pairs beyond the exact rules: what differs")
    if "time_heaping" in suite.figures:
        lines += ["", f"![Most frequent clock times]({rel(suite.figures['time_heaping'], rep)})"]
    table("dq_period_vs_time", "Period-of-day code vs clock time")
    table("dq_weapon_code_vs_class", "Source weapon code vs derived class", n=25)
    table("dq_country_vs_coords", "Target country vs coordinates")
    table(
        "dq_tonnage_vs_references",
        "Tonnage proxy vs published figures",
        ["country", "proxy_tons", "published", "ratio", "period", "years_compared", "verified"],
    )
    table(
        "dq_counts_vs_references",
        "Record counts vs published counts",
        ["name", "records", "published", "difference", "agrees", "verified"],
    )
    table("dq_weight_reconciliation", "Load weight vs count x unit weight, by source system")
    table("dq_coord_precision", "Original coordinate formats and what they allow")
    table(
        "dq_glossary_counts",
        "Records per code vs the glossaries' counts (largest differences)",
        n=10,
    )
    table("dq_glossary_weapon_class", "Derived weapon class vs the glossary's class")
    table("dq_cambodia_sites", "Cambodia sites file vs the record, by year")
    if "null_by_source" in suite.figures:
        lines += [
            "",
            f"![Null share by source system]({rel(suite.figures['null_by_source'], rep)})",
        ]
    table("dq_contract_failures", "Contract failures")
    lines += [
        "",
        "## How to use the flags",
        "",
        "```python",
        "import polars as pl",
        "from thor_synth.config import load_config",
        "from thor_synth.io import scan_thor, with_duplicate_flags",
        "",
        "cfg = load_config()",
        "lf = with_duplicate_flags(scan_thor(cfg), cfg)  # adds dup_<rule> booleans",
        'lf.filter(~pl.col("dup_relaxed_no_callsign"))  # drop later copies under one rule',
        "```",
        "",
        "## Limitations",
        "",
        "* Duplicate rules only apply where every rule column is present; the share of records each rule can test is reported.",
        "* Splink scores rest on m values set in the config (how a record entered twice looks) and on the assumption that the comparisons are independent within a block; its pairs are candidates for review, not confirmed duplicates.",
        "* Published figures in `config/references.yaml` are secondary accounts unless marked verified; disagreement is a prompt to investigate, not proof of an error.",
        "* Country boundaries are today's (Natural Earth); North/South Vietnam are split at the 17th parallel.",
    ]
    out = rep / "data_quality.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def outputs(cfg: Settings) -> list[Path]:
    return [cfg.paths.reports_dir / "data_quality.md", cfg.paths.tables_dir / "dq_checks.csv"]


def run(cfg: Settings, force: bool = False) -> Suite | None:
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return None
    suite = run_suite(cfg)
    t = cfg.paths.tables_dir
    write_table(suite.frame(), t / "dq_checks.csv")
    for key, df in suite.tables.items():
        if df.height:
            write_table(df, t / f"{key}.csv")
    write_json(
        {
            "counts": suite.counts(),
            "facts": {k: v for k, v in suite.facts.items() if k != "null_counts"},
        },
        t / "dq_summary.json",
    )
    path = write_report(cfg, suite)
    c = suite.counts()
    logger.info(
        f"quality done: {c['fail']} fail, {c['warn']} warn, {c['info']} info, {c['pass']} pass, {c['skipped']} skipped -> {path}"
    )
    mark_stage(cfg, STAGE, outputs(cfg))
    return suite


def exit_code(cfg: Settings, suite: Suite | None) -> int:
    """Non-zero when the configured ``quality.fail_on`` level is reached.

    When the stage was skipped (outputs up to date) the saved ``dq_checks.csv`` is read.
    """
    if cfg.quality.fail_on == "never":
        return 0
    worst = {"fail"} if cfg.quality.fail_on == "error" else {"fail", "warn"}
    if suite is not None:
        statuses = [c.status for c in suite.checks]
    else:
        path = cfg.paths.tables_dir / "dq_checks.csv"
        statuses = pl.read_csv(path)["status"].to_list() if path.exists() else []
    return 1 if any(s in worst for s in statuses) else 0
