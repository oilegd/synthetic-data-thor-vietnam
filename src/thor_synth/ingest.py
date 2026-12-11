"""Stage 1 - ingest: sanitise, type, clean and partition the raw THOR CSV.

Pipeline (the full CSV is never loaded into memory):

1. **Sanitise** (streaming, line by line): strip the UTF-8 BOM, normalise header names to
   upper case, repair the handful of lines with embedded or stray quotes, log rejects.
2. **Infer column types** at runtime from a strided sample (numeric vs string; columns
   with leading zeros or listed in the config stay strings).
3. **Clean** with a Polars lazy plan (``scan_csv`` -> ``sink_parquet``): normalise strings,
   null tokens and sentinels, parse dates, flag coordinates, assign campaign phases and
   derive WEAPONTYPECLASS when the export lacks it.
4. **Partition** to Hive layout ``year=YYYY/month=MM`` with zstd, using Polars or DuckDB
   (both are benchmarked briefly; ``ingest.engine: auto`` picks the faster).
5. Write the partition manifest, temporal coverage gaps, weapon-class audit and
   ``docs/schema.md``.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import polars as pl
from loguru import logger

from thor_synth import plotting
from thor_synth.config import OUT_OF_RANGE_PHASE, PhaseTable, Settings, WeaponClassTable
from thor_synth.io import (
    ID_COL,
    dir_size_mb,
    mark_stage,
    progress,
    scan_thor,
    stage_done,
    timed,
    write_json,
    write_table,
)

STAGE = "ingest"
# Columns the project brief expects; verified (not assumed) at runtime and reported in schema.md.
EXPECTED_COLUMNS = [
    "MSNDATE",
    "TGTLATDD_DDD_WGS84",
    "TGTLONDDD_DDD_WGS84",
    "TGTCOUNTRY",
    "TGTTYPE",
    "MILSERVICE",
    "COUNTRYFLYINGMISSION",
    "AIRCRAFT_ROOT",
    "WEAPONTYPE",
    "WEAPONTYPECLASS",
    "WEAPONTYPEWEIGHT",
    "NUMWEAPONSDELIVERED",
    "MFUNC_DESC",
    "PERIODOFDAY",
    "OPERATIONSUPPORTED",
    "TAKEOFFLOCATION",
]
DERIVED_COLUMNS = {
    ID_COL: "0-based line number in the sanitised CSV; stable record key",
    "year": "Hive partition key, from MSNDATE",
    "month": "Hive partition key, from MSNDATE",
    "is_valid_coord": "target lat/lon present, non-zero and inside the SE-Asia bounding box",
    "campaign_phase": "campaign phase id from config/phases.yaml",
}


# --------------------------------------------------------------------------- names
def normalise_name(name: str) -> str:
    """``'TgtLatDD_DDD_WGS84'`` -> ``'TGTLATDD_DDD_WGS84'``; strips BOM and odd characters."""
    name = name.replace("﻿", "").strip().upper()
    name = re.sub(r"[^0-9A-Z]+", "_", name).strip("_")
    return name or "UNNAMED"


def _dedupe(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


# --------------------------------------------------------------------------- 1. sanitise
@dataclass
class SanitizeStats:
    raw_path: str
    raw_bytes: int
    raw_mtime: float
    n_columns: int = 0
    original_header: list[str] = field(default_factory=list)
    header: list[str] = field(default_factory=list)
    lines: int = 0
    passthrough: int = 0
    repaired_quoted: int = 0
    repaired_stray_quotes: int = 0
    empty: int = 0
    rejected: int = 0
    seconds: float = 0.0


def sanitize_csv(raw: Path, out: Path, rejects: Path) -> SanitizeStats:
    """Stream ``raw`` to ``out`` line by line, repairing quoting problems.

    THOR contains (a) properly quoted fields with embedded commas (``"FACTORY,ANY"``) and
    (b) stray, unterminated quotes (``"OB   33``). Neither "quotes on" nor "quotes off"
    parses every line, so each line containing a quote is handled individually:

    * correct field count when split on commas -> stray quotes, remove them;
    * otherwise parse with the csv module; if that yields the right count, re-quote it;
    * otherwise reject the line (written to ``rejects``).

    Lines without quotes are copied byte for byte (only line endings are normalised).
    """
    t0 = time.perf_counter()
    st = raw.stat()
    stats = SanitizeStats(raw_path=str(raw), raw_bytes=st.st_size, raw_mtime=st.st_mtime)
    out.parent.mkdir(parents=True, exist_ok=True)
    rejects.parent.mkdir(parents=True, exist_ok=True)
    with (
        open(raw, "rb") as fin,
        open(out, "wb", buffering=16 << 20) as fout,
        open(rejects, "w", encoding="utf-8") as frej,
        progress() as prog,
    ):
        header_txt = fin.readline().decode("utf-8-sig", errors="replace").rstrip("\r\n")
        original = next(csv.reader([header_txt]))
        names = _dedupe([normalise_name(n) for n in original])
        ncol = len(names)
        stats.original_header, stats.header, stats.n_columns = original, names, ncol
        fout.write((",".join(names) + "\n").encode())
        task = prog.add_task("sanitising CSV (MB)", total=round(st.st_size / 1e6))
        read = 0
        for lineno, line in enumerate(fin, start=2):
            read += len(line)
            if lineno % 250_000 == 0:
                prog.update(task, completed=round(read / 1e6))
            body = line.rstrip(b"\r\n")
            stats.lines += 1
            if not body.strip():
                stats.empty += 1
                continue
            n_commas = body.count(b",")
            if b'"' not in body:
                if n_commas == ncol - 1:
                    fout.write(body + b"\n")
                    stats.passthrough += 1
                else:
                    stats.rejected += 1
                    frej.write(
                        f"{lineno}\tfield_count={n_commas + 1}\t{body.decode('utf-8', 'replace')}\n"
                    )
                continue
            text = body.decode("utf-8", errors="replace")
            if n_commas == ncol - 1:
                fields = [f.replace('"', "") for f in text.split(",")]
                stats.repaired_stray_quotes += 1
            else:
                fields = next(csv.reader([text]))
                if len(fields) != ncol:
                    stats.rejected += 1
                    frej.write(f"{lineno}\tfield_count={len(fields)}\t{text}\n")
                    continue
                stats.repaired_quoted += 1
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerow(fields)
            fout.write(buf.getvalue().encode())
        prog.update(task, completed=round(st.st_size / 1e6))
    stats.seconds = time.perf_counter() - t0
    logger.info(
        f"sanitised {stats.lines:,} lines in {stats.seconds:.1f}s: "
        f"{stats.passthrough:,} unchanged, {stats.repaired_quoted} quoted-field repairs, "
        f"{stats.repaired_stray_quotes} stray-quote repairs, {stats.empty} empty, "
        f"{stats.rejected} rejected"
    )
    return stats


# --------------------------------------------------------------------------- 2. types
@dataclass
class ColumnInfo:
    name: str
    original_name: str
    kind: str  # string | int | float | date
    reason: str
    parse_rate: float | None = None
    examples: list[str] = field(default_factory=list)


def _scan_raw(csv_path: Path, n_rows: int | None = None) -> pl.LazyFrame:
    return pl.scan_csv(
        csv_path,
        infer_schema=False,  # every column as String; types are decided below
        encoding="utf8-lossy",
        quote_char='"',
        n_rows=n_rows,
        row_index_name=ID_COL,
    )


def _norm_str(col: str, null_tokens: list[str]) -> pl.Expr:
    e = pl.col(col).str.strip_chars().str.to_uppercase()
    return pl.when(e.is_in(null_tokens) | (e.str.len_chars() == 0)).then(None).otherwise(e)


def infer_column_types(
    csv_path: Path, cfg: Settings, stats: SanitizeStats
) -> dict[str, ColumnInfo]:
    """Decide, per column, whether it is numeric (int/float), a date, or a string.

    Uses a strided sample over the whole file (not just the head, because the export is
    ordered by source system). A column is numeric when >= ``numeric_parse_threshold`` of
    its non-null values parse as numbers and none carry leading zeros (e.g. "0530").
    """
    ic = cfg.ingest
    n_target = ic.infer_schema_rows
    step = max(1, stats.lines // max(1, n_target))
    sample = (
        _scan_raw(csv_path)
        .filter(pl.col(ID_COL) % step == 0)
        .head(n_target)
        .collect(engine="streaming")
    )
    patterns = [re.compile(p) for p in ic.string_column_patterns]
    original = dict(zip(stats.header, stats.original_header, strict=True))
    info: dict[str, ColumnInfo] = {}
    for col in stats.header:
        s = sample.select(_norm_str(col, ic.null_tokens).alias(col)).to_series()
        nonnull = s.drop_nulls()
        examples = [str(v) for v in nonnull.value_counts(sort=True).head(3)[col].to_list()]
        base = {"name": col, "original_name": original[col], "examples": examples}
        if col == ic.date_column:
            info[col] = ColumnInfo(kind="date", reason="configured date column", **base)
            continue
        if col in ic.string_columns or any(p.search(col) for p in patterns):
            info[col] = ColumnInfo(kind="string", reason="configured as string", **base)
            continue
        if nonnull.len() == 0:
            info[col] = ColumnInfo(kind="string", reason="all null in sample", **base)
            continue
        parsed = nonnull.str.strip_chars().cast(pl.Float64, strict=False)
        rate = float(parsed.is_not_null().mean())
        if rate < ic.numeric_parse_threshold:
            info[col] = ColumnInfo(
                kind="string", reason=f"{rate:.1%} numeric", parse_rate=rate, **base
            )
            continue
        if nonnull.str.contains(r"^-?0\d").any():
            info[col] = ColumnInfo(
                kind="string", reason="leading zeros (code)", parse_rate=rate, **base
            )
            continue
        p = parsed.drop_nulls()
        integral = bool((p == p.round(0)).all()) and not bool(nonnull.str.contains(r"\.").any())
        kind = "int" if integral else "float"
        info[col] = ColumnInfo(kind=kind, reason=f"{rate:.1%} numeric", parse_rate=rate, **base)
    kinds = {
        k: sum(1 for v in info.values() if v.kind == k) for k in ("string", "int", "float", "date")
    }
    logger.info(f"inferred column types from {sample.height:,} sampled rows: {kinds}")
    return info


# --------------------------------------------------------------------------- 3. clean
def valid_coord_expr(cfg: Settings) -> pl.Expr:
    """True when both coordinates are present, non-zero and inside the configured bbox."""
    ic = cfg.ingest
    lat, lon, bb = pl.col(ic.lat_column), pl.col(ic.lon_column), ic.bbox
    return (
        lat.is_not_null()
        & lon.is_not_null()
        & (lat != 0)
        & (lon != 0)
        & lat.is_between(bb.lat_min, bb.lat_max)
        & lon.is_between(bb.lon_min, bb.lon_max)
    ).fill_null(False)


def phase_expr(date: pl.Expr, phases: PhaseTable) -> pl.Expr:
    """Map a Date expression to the campaign phase id (``out_of_range`` outside all phases)."""
    expr = pl.when(date.is_null()).then(pl.lit(None, pl.String))
    for p in phases.phases:
        expr = expr.when(date.is_between(pl.lit(p.start), pl.lit(p.end), closed="both")).then(
            pl.lit(p.id)
        )
    return expr.otherwise(pl.lit(OUT_OF_RANGE_PHASE))


def classify_weapon(
    value: str | None, code: object, table: WeaponClassTable
) -> tuple[str | None, str]:
    """Pure-Python twin of :func:`weapon_class_expr` (used for the audit table and tests)."""
    if value is None or value in table.unknown_values:
        return None, "missing/unknown"
    for i, r in enumerate(table.rules):
        if re.search(r.pattern, value):
            return r.class_, f"rule {i + 1} ({r.class_})"
    if code is not None:
        key = str(int(code)) if isinstance(code, float) else str(code)
        if key in table.code_fallback:
            return table.code_fallback[key], f"code fallback ({table.code_fallback_column}={key})"
    return None, "no match"


def weapon_class_expr(table: WeaponClassTable, columns: list[str]) -> pl.Expr:
    wt = pl.col("WEAPONTYPE")
    expr = pl.when(wt.is_null() | wt.is_in(table.unknown_values)).then(pl.lit(None, pl.String))
    for r in table.rules:
        expr = expr.when(wt.str.contains(r.pattern)).then(pl.lit(r.class_))
    code_col = table.code_fallback_column
    if code_col and code_col in columns and table.code_fallback:
        code = pl.col(code_col).cast(pl.Int64, strict=False).cast(pl.String)
        expr = expr.when(code.is_in(list(table.code_fallback))).then(
            code.replace_strict(table.code_fallback, default=None)
        )
    return expr.otherwise(pl.lit(None, pl.String))


def build_clean_lazyframe(
    csv_path: Path, types: dict[str, ColumnInfo], cfg: Settings, n_rows: int | None = None
) -> pl.LazyFrame:
    ic = cfg.ingest
    lf = _scan_raw(csv_path, n_rows=n_rows).with_columns(pl.col(ID_COL).cast(pl.Int64))
    exprs: list[pl.Expr] = []
    for col, ci in types.items():
        if ci.kind == "string":
            e = _norm_str(col, ic.null_tokens)
            if col in ic.allowed_values:
                e = pl.when(e.is_in(ic.allowed_values[col])).then(e).otherwise(None)
            exprs.append(e.alias(col))
        elif ci.kind in ("int", "float"):
            e = pl.col(col).str.strip_chars().cast(pl.Float64, strict=False)
            if ic.numeric_null_sentinels:
                e = pl.when(e.is_in(ic.numeric_null_sentinels)).then(None).otherwise(e)
            if ci.kind == "int":
                e = e.cast(pl.Int64, strict=False)
            exprs.append(e.alias(col))
        elif ci.kind == "date":
            raw = pl.col(col).str.strip_chars()
            parsed = pl.coalesce(
                [raw.str.strptime(pl.Date, f, strict=False) for f in ic.date_formats]
            )
            exprs.extend([parsed.alias(col), raw.alias(f"{col}_RAW")])
    lf = lf.with_columns(exprs)

    date = pl.col(ic.date_column)
    derived = [
        date.dt.year().cast(pl.Int16).alias("year"),
        date.dt.month().cast(pl.Int8).alias("month"),
        valid_coord_expr(cfg).alias("is_valid_coord"),
        phase_expr(date, cfg.phases).alias("campaign_phase"),
    ]
    if "WEAPONTYPECLASS" not in types and "WEAPONTYPE" in types:
        derived.append(weapon_class_expr(cfg.weapon_classes, list(types)).alias("WEAPONTYPECLASS"))
    return lf.with_columns(derived)


# --------------------------------------------------------------------------- 4. partition
def _partition_key() -> dict[str, pl.Expr]:
    return {"year": pl.col("year"), "month": pl.col("month").cast(pl.String).str.zfill(2)}


def write_partitions_polars(
    clean_parquet: Path, out_dir: Path, cfg: Settings, n_rows: int | None = None
) -> None:
    lf = pl.scan_parquet(clean_parquet, n_rows=n_rows).filter(pl.col("year").is_not_null())
    if cfg.ingest.drop_invalid_coords:
        lf = lf.filter(pl.col("is_valid_coord"))
    lf = lf.drop(f"{cfg.ingest.date_column}_RAW")
    lf.sink_parquet(
        pl.PartitionBy(out_dir, key=_partition_key(), include_key=False),
        compression=cfg.ingest.compression,
        compression_level=cfg.ingest.compression_level,
        mkdir=True,
    )


def _duckdb(cfg: Settings) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{cfg.runtime.duckdb_memory_limit}'")
    if cfg.runtime.duckdb_threads:
        con.execute(f"SET threads={int(cfg.runtime.duckdb_threads)}")
    con.execute(f"SET temp_directory='{(cfg.paths.interim_dir / 'duckdb_tmp').as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def write_partitions_duckdb(
    clean_parquet: Path, out_dir: Path, cfg: Settings, n_rows: int | None = None
) -> None:
    con = _duckdb(cfg)
    limit = f"LIMIT {int(n_rows)}" if n_rows else ""
    src = clean_parquet.as_posix()
    raw_col = f"{cfg.ingest.date_column}_RAW"
    con.execute(
        f"""
        COPY (
            SELECT * EXCLUDE ("{raw_col}", month), lpad(CAST(month AS VARCHAR), 2, '0') AS month
            FROM (SELECT * FROM read_parquet('{src}') {limit})
            WHERE year IS NOT NULL {"AND is_valid_coord" if cfg.ingest.drop_invalid_coords else ""}
        ) TO '{out_dir.as_posix()}'
        (FORMAT parquet, PARTITION_BY (year, month), COMPRESSION {cfg.ingest.compression},
         COMPRESSION_LEVEL {cfg.ingest.compression_level}, OVERWRITE_OR_IGNORE true)
        """
    )
    con.close()


WRITERS = {"polars": write_partitions_polars, "duckdb": write_partitions_duckdb}


def benchmark_engines(clean_parquet: Path, cfg: Settings) -> tuple[str, pl.DataFrame]:
    """Time both partition writers on the first ``benchmark_rows`` rows."""
    n = cfg.ingest.benchmark_rows
    rows = []
    for name, fn in WRITERS.items():
        out = cfg.paths.interim_dir / f"bench_{name}"
        shutil.rmtree(out, ignore_errors=True)
        t0 = time.perf_counter()
        fn(clean_parquet, out, cfg, n_rows=n)
        secs = time.perf_counter() - t0
        files = list(out.rglob("*.parquet"))
        rows.append(
            {
                "engine": name,
                "rows": n,
                "seconds": round(secs, 3),
                "files": len(files),
                "size_mb": round(dir_size_mb(out), 2),
            }
        )
        shutil.rmtree(out, ignore_errors=True)
    df = pl.DataFrame(rows)
    best = df.sort("seconds")["engine"][0]
    logger.info(
        "partition-writer benchmark: "
        + ", ".join(f"{r['engine']} {r['seconds']:.2f}s ({r['files']} files)" for r in rows)
        + f" -> fastest: {best}"
    )
    return best, df


# --------------------------------------------------------------------------- 5. reports
def build_manifest(cfg: Settings) -> pl.DataFrame:
    date = cfg.ingest.date_column
    agg = (
        scan_thor(cfg)
        .group_by("year", "month")
        .agg(
            pl.len().alias("rows"),
            pl.col(date).min().alias("date_min"),
            pl.col(date).max().alias("date_max"),
            (pl.col("is_valid_coord").mean() * 100).round(2).alias("pct_valid_coords"),
        )
        .collect(engine="streaming")
    )
    sizes = []
    for r in agg.iter_rows(named=True):
        p = cfg.paths.thor_dir / f"year={r['year']}" / f"month={r['month']:02d}"
        sizes.append(round(dir_size_mb(p), 3))
    return (
        agg.with_columns(pl.Series("size_mb", sizes))
        .with_columns(
            pl.format(
                "year={}/month={}", pl.col("year"), pl.col("month").cast(pl.String).str.zfill(2)
            ).alias("partition")
        )
        .sort("year", "month")
        .select(
            "partition",
            "year",
            "month",
            "rows",
            "size_mb",
            "date_min",
            "date_max",
            "pct_valid_coords",
        )
    )


def _complete_months(df: pl.DataFrame, group_cols: list[str]) -> pl.DataFrame:
    """Add missing (year, month[, group]) rows with ``observed = 0``."""
    ym = df.select(
        (pl.col("year").cast(pl.Int32) * 12 + pl.col("month").cast(pl.Int32) - 1).alias("ym")
    )["ym"]
    lo, hi = int(ym.min()), int(ym.max())
    months = (
        pl.DataFrame({"ym": list(range(lo, hi + 1))})
        .with_columns(
            (pl.col("ym") // 12).cast(pl.Int16).alias("year"),
            (pl.col("ym") % 12 + 1).cast(pl.Int8).alias("month"),
        )
        .drop("ym")
    )
    grid = months
    for g in group_cols:
        grid = grid.join(df.select(g).unique(), how="cross")
    return grid.join(df, on=["year", "month", *group_cols], how="left").with_columns(
        pl.col("observed").fill_null(0)
    )


def _rolling_median(col: str, group_cols: list[str], cfg: Settings) -> pl.Expr:
    g = cfg.ingest.gaps
    roll = (
        pl.col(col)
        .cast(pl.Float64)
        .rolling_median(
            window_size=g.window_months, center=True, min_samples=max(3, g.window_months // 2)
        )
    )
    return roll.over(group_cols) if group_cols else roll


def _flag(df: pl.DataFrame, group_cols: list[str], cfg: Settings) -> pl.DataFrame:
    g = cfg.ingest.gaps
    df = df.sort([*group_cols, "year", "month"])
    first = pl.date(pl.col("year"), pl.col("month"), 1)
    last = first.dt.month_end()
    before = (
        last < pl.lit(g.coverage_start) if g.coverage_start is not None else pl.lit(False)
    )  # the whole month predates the source database
    min_exp = g.min_expected if group_cols else 1

    def short(expected: str) -> pl.Expr:
        ratio = pl.col("observed") / pl.col(expected)
        return (pl.col(expected) >= min_exp) & ((pl.col("observed") == 0) | (ratio < g.low_ratio))

    # Two passes. The months the first pass flags, and those before the record starts, would
    # pull the median of their neighbours down, so the expected volume is computed again
    # without them (the first value is kept where too few months are left in the window).
    df = df.with_columns(_rolling_median("observed", group_cols, cfg).alias("__first"))
    df = df.with_columns(
        pl.when(short("__first").fill_null(False) | before)
        .then(None)
        .otherwise(pl.col("observed"))
        .alias("__recorded")
    )
    df = df.with_columns(
        pl.coalesce(_rolling_median("__recorded", group_cols, cfg), pl.col("__first")).alias(
            "expected"
        )
    ).drop("__first", "__recorded")
    df = df.with_columns(
        (pl.col("observed") / pl.col("expected")).alias("ratio"),
        (pl.col("expected") - pl.col("observed"))
        .clip(lower_bound=0)
        .round(0)
        .cast(pl.Int64)
        .alias("deficit"),
    )
    flagged = short("expected")
    reason = (
        pl.when(pl.col("observed") == 0)
        .then(pl.lit("zero records"))
        .otherwise(pl.format("observed below {} x rolling median", pl.lit(g.low_ratio)))
    )
    df = df.with_columns(
        flagged.fill_null(False).alias("flagged"), pl.when(flagged).then(reason).alias("reason")
    )
    # known real declines (bombing pauses, end of the war) are reported but never flagged
    mid = pl.date(pl.col("year"), pl.col("month"), 1)
    month_end = mid.dt.month_end()
    for ig in g.ignore:
        hit = (month_end >= pl.lit(ig.start)) & (mid <= pl.lit(ig.end))
        if ig.group_value is not None:
            hit = hit & (pl.col(group_cols[0]) == ig.group_value) if group_cols else pl.lit(False)
        df = df.with_columns(
            pl.when(hit & pl.col("flagged"))
            .then(pl.lit(f"ignored: {ig.reason}"))
            .otherwise(pl.col("reason"))
            .alias("reason"),
            (pl.col("flagged") & ~hit).alias("flagged"),
        )
    documented = pl.lit(False)
    for doc in g.documented:
        documented = documented | ((last >= pl.lit(doc.start)) & (first <= pl.lit(doc.end)))
    cause = (
        pl.when(before)
        .then(pl.lit("out_of_coverage"))
        .when(documented)
        .then(pl.lit("documented_loss"))
        .otherwise(pl.lit("statistical"))
    )
    return df.with_columns(pl.when(pl.col("flagged")).then(cause).alias("cause"))


def detect_gaps(
    cfg: Settings, blank: Sequence[tuple[int, int]] = ()
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Monthly coverage table and the flagged temporal gaps (month and month x group).

    ``blank``: (year, month) pairs counted as if they held no record. This is what the
    detector would report had those months been lost (the gap backtest of `thor evaluate`).
    """
    lf = scan_thor(cfg)
    ym = pl.col("year").cast(pl.Int32) * 100 + pl.col("month").cast(pl.Int32)
    lost = ym.is_in([y * 100 + m for y, m in blank])

    def emptied(df: pl.DataFrame) -> pl.DataFrame:
        if not blank:
            return df
        return df.with_columns(
            pl.when(lost).then(0).otherwise(pl.col("observed")).alias("observed")
        )

    monthly = (
        lf.group_by("year", "month")
        .agg(pl.len().cast(pl.Int64).alias("observed"))
        .collect(engine="streaming")
    )
    monthly = _flag(emptied(_complete_months(monthly, [])), [], cfg).with_columns(
        pl.lit("month").alias("level"),
        pl.lit(None, pl.String).alias("group_col"),
        pl.lit(None, pl.String).alias("group_value"),
    )
    frames = [monthly]
    for gcol in cfg.ingest.gaps.by:
        if gcol not in lf.collect_schema().names():
            logger.warning(f"gap detection: column {gcol} not found, skipped")
            continue
        g = (
            lf.filter(pl.col(gcol).is_not_null())
            .group_by("year", "month", gcol)
            .agg(pl.len().cast(pl.Int64).alias("observed"))
            .collect(engine="streaming")
        )
        g = _flag(emptied(_complete_months(g, [gcol])), [gcol], cfg)
        frames.append(
            g.rename({gcol: "group_value"}).with_columns(
                pl.lit("month_country" if gcol == "TGTCOUNTRY" else f"month_{gcol.lower()}").alias(
                    "level"
                ),
                pl.lit(gcol).alias("group_col"),
            )
        )
    cols = [
        "level",
        "group_col",
        "group_value",
        "year",
        "month",
        "observed",
        "expected",
        "ratio",
        "deficit",
        "flagged",
        "reason",
        "cause",
    ]
    coverage = pl.concat([f.select(cols) for f in frames], how="vertical_relaxed").sort(
        "level", "group_value", "year", "month", nulls_last=False
    )
    gaps = coverage.filter(pl.col("flagged"))
    n_month = gaps.filter(pl.col("level") == "month").height
    if not blank:
        logger.info(
            f"temporal gaps: {n_month} flagged months, {gaps.height - n_month} flagged month x group cells"
        )
    return coverage, gaps


def plot_coverage(coverage: pl.DataFrame, cfg: Settings) -> Path:
    import datetime as dt

    import matplotlib.pyplot as plt

    m = (
        coverage.filter(pl.col("level") == "month")
        .with_columns(pl.date(pl.col("year"), pl.col("month"), 15).alias("d"))
        .sort("d")
    )
    fig, ax = plt.subplots(figsize=(11, 4.2))
    d = m["d"].to_list()
    plotting.shade_phases(
        ax, cfg.phases, xmin=min(d) - dt.timedelta(days=20), xmax=max(d) + dt.timedelta(days=20)
    )
    ax.plot(
        d,
        m["observed"].to_list(),
        color=plotting.REAL_COLOR,
        lw=1.6,
        label="records per month",
        zorder=3,
    )
    ax.plot(
        d,
        m["expected"].to_list(),
        color=plotting.INK2,
        lw=1.0,
        ls=(0, (4, 3)),
        label=f"expected ({cfg.ingest.gaps.window_months}-month rolling median)",
        zorder=3,
    )
    f = m.filter(pl.col("flagged"))
    if f.height:
        ax.scatter(
            f["d"].to_list(),
            f["observed"].to_list(),
            s=40,
            facecolor=plotting.PALETTE[1],
            edgecolor="white",
            linewidth=1.2,
            zorder=4,
            label="flagged gap",
        )
    ax.yaxis.set_major_formatter(plotting.human_fmt)
    plotting.date_axis(ax)
    ax.set_ylabel("records")
    ax.set_title("Temporal coverage of the THOR record", pad=22)
    plotting.subtitle(
        ax,
        "Monthly record counts; flagged months fall well below the rolling median (used for gap filling)",
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1, -0.08), ncol=3)
    ax.set_xlim(min(d) - dt.timedelta(days=20), max(d) + dt.timedelta(days=20))
    return plotting.finish(fig, cfg.paths.figures_dir / "temporal_coverage.png")


def weapon_class_audit(cfg: Settings) -> pl.DataFrame | None:
    lf = scan_thor(cfg)
    names = lf.collect_schema().names()
    if "WEAPONTYPE" not in names:
        return None
    code_col = cfg.weapon_classes.code_fallback_column
    keys = ["WEAPONTYPE"] + ([code_col] if code_col in names else [])
    df = (
        lf.group_by([*keys, "WEAPONTYPECLASS"])
        .agg(pl.len().alias("rows"))
        .collect(engine="streaming")
        .sort("rows", *keys, descending=[True, *[False] * len(keys)], nulls_last=True)
    )
    rules, mismatches = [], 0
    for r in df.iter_rows(named=True):
        cls, rule = classify_weapon(r["WEAPONTYPE"], r.get(code_col), cfg.weapon_classes)
        rules.append(rule)
        if cls != r["WEAPONTYPECLASS"]:
            mismatches += 1
    if mismatches:
        logger.warning(
            f"weapon-class audit: {mismatches} Polars/Python rule mismatches (regex dialect?)"
        )
    return df.with_columns(pl.Series("rule", rules))


def _fmt_examples(ex: list[str]) -> str:
    out = ", ".join(f"`{e[:28]}`" for e in ex)
    return out.replace("|", "\\|")


def write_schema_doc(
    cfg: Settings, types: dict[str, ColumnInfo], stats: SanitizeStats, engine: str
) -> Path:
    lf = scan_thor(cfg)
    schema = lf.collect_schema()
    cols = list(schema.names())
    aggs = [pl.len().alias("__n")]
    for c in cols:
        aggs += [
            pl.col(c).null_count().alias(f"{c}__null"),
            pl.col(c).approx_n_unique().alias(f"{c}__nu"),
        ]
    row = lf.select(aggs).collect(engine="streaming").row(0, named=True)
    n = row["__n"]
    present = set(cols)
    lines = [
        "# THOR schema (generated)",
        "",
        "Generated by `thor ingest` from the raw file at runtime. Do not edit by hand.",
        "",
        f"* Source file: `{Path(stats.raw_path).name}` ({stats.raw_bytes / 1e9:.2f} GB, {stats.lines:,} data lines, {stats.n_columns} columns)",
        f"* Rows in the partitioned store: **{n:,}** (invalid dates are quarantined in `thor_quarantine/`)",
        f"* Sanitiser: {stats.passthrough:,} lines unchanged, {stats.repaired_quoted} quoted-field repairs, "
        f"{stats.repaired_stray_quotes} stray-quote repairs, {stats.rejected} rejected, {stats.empty} empty",
        f"* Partition writer: `{engine}`; layout `year=YYYY/month=MM`, {cfg.ingest.compression} compression",
        "* `n_unique` is approximate (HyperLogLog); null % is exact and measured *after* cleaning "
        f"(null tokens {cfg.ingest.null_tokens}, numeric sentinels {cfg.ingest.numeric_null_sentinels}).",
        "",
        "## Expected columns",
        "",
        "| column | status |",
        "|---|---|",
    ]
    for c in EXPECTED_COLUMNS:
        if c in types:
            status = "present in source"
        elif c in present:
            status = "**derived** (not in this export; see `config/weapon_classes.yaml`)"
        else:
            status = "**missing**"
        lines.append(f"| `{c}` | {status} |")
    lines += [
        "",
        "## Columns",
        "",
        "| column | original header | dtype | inferred as | null % | n_unique (≈) | example values |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for c in cols:
        ci = types.get(c)
        orig = f"`{ci.original_name}`" if ci else "*(derived)*"
        why = (
            f"{ci.kind} ({ci.reason})"
            if ci
            else DERIVED_COLUMNS.get(
                c, "derived (see weapon_classes.yaml)" if c == "WEAPONTYPECLASS" else "derived"
            )
        )
        ex = _fmt_examples(ci.examples) if ci else ""
        nullp = 100 * row[f"{c}__null"] / n if n else 0
        lines.append(
            f"| `{c}` | {orig} | {schema[c]} | {why} | {nullp:.1f} | {row[f'{c}__nu']:,} | {ex} |"
        )
    path = cfg.paths.docs_dir / "schema.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")
    return path


# --------------------------------------------------------------------------- driver
def outputs(cfg: Settings) -> list[Path]:
    t = cfg.paths.tables_dir
    return [
        cfg.paths.thor_dir,
        t / "partition_manifest.csv",
        t / "temporal_gaps.csv",
        t / "monthly_coverage.csv",
        cfg.paths.docs_dir / "schema.md",
    ]


def run(cfg: Settings, force: bool = False) -> None:
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return
    p = cfg.paths
    if not p.raw_csv.exists():
        raise FileNotFoundError(f"raw CSV not found: {p.raw_csv} (see README: Download the data)")
    interim = p.interim_dir
    interim.mkdir(parents=True, exist_ok=True)
    sanitized = interim / "thor_sanitized.csv"
    stats_path = interim / "thor_sanitized.json"
    clean_parquet = interim / "thor_clean.parquet"
    timings: dict[str, float] = {}

    # 1. sanitise (reused when the raw file is unchanged)
    st = p.raw_csv.stat()
    stats = None
    if sanitized.exists() and stats_path.exists() and not force:
        cached = SanitizeStats(**json.loads(stats_path.read_text()))
        if (
            cached.raw_bytes == st.st_size
            and cached.raw_mtime == st.st_mtime
            and cached.raw_path == str(p.raw_csv)
        ):
            stats = cached
            logger.info("reusing sanitised CSV from a previous run")
    if stats is None:
        stats = sanitize_csv(p.raw_csv, sanitized, p.quarantine_dir / "rejected_lines.tsv")
        stats_path.write_text(json.dumps(asdict(stats)))
    timings["sanitize"] = stats.seconds

    # 2. types
    with timed("type inference") as t:
        types = infer_column_types(sanitized, cfg, stats)
    timings["infer_types"] = t["seconds"]

    # 3. clean -> single interim parquet (one streaming pass over the CSV)
    with timed("clean (scan_csv -> sink_parquet)") as t:
        lf = build_clean_lazyframe(sanitized, types, cfg)
        lf.sink_parquet(clean_parquet, compression="zstd", compression_level=1)
    timings["clean"] = t["seconds"]

    # 4. partition (benchmark, then write)
    engine = cfg.ingest.engine
    bench = None
    if cfg.ingest.benchmark_rows > 0:
        best, bench = benchmark_engines(clean_parquet, cfg)
        write_table(bench, p.tables_dir / "ingest_benchmark.csv")
        if engine == "auto":
            engine = best
    elif engine == "auto":
        engine = "polars"
    shutil.rmtree(p.thor_dir, ignore_errors=True)
    with timed(f"partition write ({engine})") as t:
        WRITERS[engine](clean_parquet, p.thor_dir, cfg)
    timings["partition"] = t["seconds"]

    # quarantine rows whose date did not parse
    date_col = cfg.ingest.date_column
    bad = pl.scan_parquet(clean_parquet).filter(pl.col("year").is_null())
    n_bad = bad.select(pl.len()).collect().item()
    p.quarantine_dir.mkdir(parents=True, exist_ok=True)
    bad.sink_parquet(p.quarantine_dir / "invalid_dates.parquet")
    if n_bad:
        examples = (
            bad.select(f"{date_col}_RAW").unique().head(5).collect()[f"{date_col}_RAW"].to_list()
        )
        logger.warning(f"{n_bad:,} rows with unparseable {date_col} quarantined (e.g. {examples})")
    if cfg.ingest.drop_invalid_coords:
        dropped = pl.scan_parquet(clean_parquet).filter(
            pl.col("year").is_not_null() & ~pl.col("is_valid_coord")
        )
        dropped.sink_parquet(p.quarantine_dir / "invalid_coords.parquet")
        logger.warning(
            "drop_invalid_coords=true: rows with invalid coordinates moved to thor_quarantine/"
        )

    # 5. reports
    manifest = build_manifest(cfg)
    write_table(manifest, p.tables_dir / "partition_manifest.csv")
    coverage, gaps = detect_gaps(cfg)
    write_table(coverage, p.tables_dir / "monthly_coverage.csv")
    write_table(gaps, p.tables_dir / "temporal_gaps.csv")
    plot_coverage(coverage, cfg)
    audit = weapon_class_audit(cfg)
    if audit is not None:
        write_table(audit, p.tables_dir / "weapon_class_mapping.csv")
    write_schema_doc(cfg, types, stats, engine)
    summary = {
        "rows_partitioned": int(manifest["rows"].sum()),
        "rows_quarantined_invalid_date": int(n_bad),
        "partitions": manifest.height,
        "store_size_mb": round(dir_size_mb(p.thor_dir), 1),
        "pct_valid_coords": round(
            float((manifest["rows"] * manifest["pct_valid_coords"]).sum() / manifest["rows"].sum()),
            2,
        ),
        "engine": engine,
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "sanitizer": {
            k: v for k, v in asdict(stats).items() if k not in ("original_header", "header")
        },
        "column_types": {k: v.kind for k, v in types.items()},
        "flagged_gap_months": gaps.filter(pl.col("level") == "month")
        .select("year", "month")
        .to_dicts(),
    }
    write_json(summary, p.tables_dir / "ingest_summary.json")
    logger.info(
        f"ingest done: {summary['rows_partitioned']:,} rows in {summary['partitions']} partitions "
        f"({summary['store_size_mb']} MB), {summary['pct_valid_coords']}% valid coordinates"
    )

    if not cfg.ingest.keep_sanitized_csv:
        sanitized.unlink(missing_ok=True)
        stats_path.unlink(missing_ok=True)
    clean_parquet.unlink(missing_ok=True)
    mark_stage(cfg, STAGE, outputs(cfg), rows=summary["rows_partitioned"], engine=engine)
