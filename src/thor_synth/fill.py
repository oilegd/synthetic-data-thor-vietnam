"""Phase 6b - ``thor fill``: flagged, auditable gap filling with the trained generator.

Three modes, each switchable in the config (``fill.<mode>.enabled``) or on the command line
(``thor fill --mode impute``):

``impute``
    Seeded imputation. Records that match a SQL filter (missing weapon class, invalid
    coordinates, ...) go to the generator with every known value. Only the *null* values
    of the target columns are generated. The result is a synthetic **copy** of the record:
    the original row is never modified and is marked ``has_imputed_version``.
``temporal_gap``
    Conditional generation for the months (and month x country cells) that ``thor ingest``
    flagged as under-recorded. The deficit against the rolling median is generated with
    year, month and day seeded (days spread evenly over the month). The target country is
    also seeded, using the country mix expected for that month.
``rebalance``
    Extra records for rare classes of ``fill.rebalance.column``. This is a training-data
    augmentation demo and is excluded from the ``augmented`` view.

The output ``data/processed/thor_filled/`` (Hive ``year=/month=``, zstd) holds every original
row unchanged, plus the synthetic rows. Both carry the flag columns
``is_synthetic, fill_mode, filled_columns, source_record_id, has_imputed_version``.
Use :func:`thor_synth.io.view` (or ``thor describe --view ...``) to select ``real``,
``augmented`` or ``synthetic`` rows.
"""

from __future__ import annotations

import calendar
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from loguru import logger

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.ingest import valid_coord_expr
from thor_synth.io import (
    ID_COL,
    list_partitions,
    mark_stage,
    rel,
    scan_filled,
    scan_thor,
    stage_done,
    stratified_sample,
    timed,
    view,
    write_json,
    write_table,
)
from thor_synth.synth import (
    DATE_PARTS,
    LATLON,
    SOURCE_ID,
    SynthGenerator,
    from_model_frame,
    load_generator,
    model_columns,
    share_outside_real_months,
    share_with_count,
    split_latlon,
    to_model_frame,
)

STAGE = "fill"
MODES = ("impute", "temporal_gap", "rebalance")
FLAG_DTYPES: dict[str, pl.DataType] = {
    "is_synthetic": pl.Boolean(),
    "fill_mode": pl.String(),
    "filled_columns": pl.String(),
    "source_record_id": pl.Int64(),
    "has_imputed_version": pl.Boolean(),
}
GAP_KEY = "__GAP"
DERIVED = {"campaign_phase", "is_valid_coord", "year", "month"}  # recomputed, never generated


def generated_columns(cfg: Settings, seeded: set[str]) -> str:
    """Comma-separated processed-schema columns whose values came from the generator."""
    ic = cfg.ingest
    cols: list[str] = []
    for c in model_columns(cfg):
        if c in seeded or c in DERIVED:
            continue
        if c in DATE_PARTS:
            cols.append(ic.date_column)
        elif c == LATLON:
            cols += [ic.lat_column, ic.lon_column]
        else:
            cols.append(c)
    return ",".join(dict.fromkeys(cols))


def _flags(mode: str, filled: pl.Expr | str, source: pl.Expr | None = None) -> list[pl.Expr]:
    return [
        pl.lit(True).alias("is_synthetic"),
        pl.lit(mode).alias("fill_mode"),
        (filled if isinstance(filled, pl.Expr) else pl.lit(filled)).alias("filled_columns"),
        (source if source is not None else pl.lit(None, pl.Int64)).alias("source_record_id"),
        pl.lit(False).alias("has_imputed_version"),
    ]


def _trained_values(cfg: Settings, col: str) -> set[str]:
    path = cfg.paths.synth_dir / "train.parquet"
    if not path.exists():
        return set()
    return set(pl.read_parquet(path, columns=[col])[col].drop_nulls().cast(pl.String).to_list())


# --------------------------------------------------------------------------- (a) imputation
def impute(cfg: Settings, gen: SynthGenerator) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    ic, fc = cfg.ingest, cfg.fill.impute
    allowed = set(model_columns(cfg)) - set(DATE_PARTS)
    schema = scan_thor(cfg).collect_schema()
    picks, stats = [], []
    for i, t in enumerate(fc.targets):
        bad = [c for c in t.columns if c not in allowed]
        if bad:
            raise ValueError(
                f"fill.impute target '{t.name}': {bad} cannot be imputed; choose from {sorted(allowed)}"
            )
        where = pl.sql_expr(t.where)
        n_match = scan_thor(cfg).filter(where).select(pl.len()).collect().item()
        cap = fc.max_rows_per_target
        if n_match == 0:
            ids = pl.Series(ID_COL, [], pl.Int64)
        elif cap is not None and n_match > cap:
            ids = stratified_sample(
                cfg, cap, columns=[ID_COL], where=where, seed=cfg.seed + 31 + i
            )[ID_COL]
        else:
            ids = scan_thor(cfg).filter(where).select(ID_COL).collect()[ID_COL]
        picks.append(pl.DataFrame({ID_COL: ids, "target": [t.name] * len(ids)}))
        stats.append(
            {
                "target": t.name,
                "where": t.where,
                "columns": t.columns,
                "matching_records": n_match,
                "selected": len(ids),
            }
        )
        logger.info(f"impute '{t.name}': {n_match:,} matching records, {len(ids):,} selected")
    allp = pl.concat(picks)
    if allp.height == 0:
        return pl.DataFrame(), stats
    # A record that matches several targets gets ONE copy with all their columns imputed.
    by_rec = allp.group_by(ID_COL).agg(pl.col("target").unique().sort().str.join("+"))
    src = (scan_thor(cfg).filter(pl.col(ID_COL).is_in(by_rec[ID_COL].implode())).collect()).join(
        by_rec, on=ID_COL
    )
    cols_of = {t.name: t.columns for t in fc.targets}
    out = []
    for (combo,), grp in src.group_by("target", maintain_order=True):
        cols = list(dict.fromkeys(c for n in str(combo).split("+") for c in cols_of[n]))
        seed = to_model_frame(grp, cfg, keep=[pl.col(ID_COL).alias(SOURCE_ID)])
        mask = seed.select(SOURCE_ID, *[pl.col(c).is_null().alias(f"__null_{c}") for c in cols])
        with timed(f"imputing {cols} for {grp.height:,} records"):
            res = gen.conditional(seed, impute=cols)
        res = res.select(SOURCE_ID, *[pl.col(c).alias(f"__gen_{c}") for c in cols])
        rows = grp.drop("target").join(res, left_on=ID_COL, right_on=SOURCE_ID)
        rows = rows.join(mask, left_on=ID_COL, right_on=SOURCE_ID)
        repl, filled = [], []
        for c in cols:
            isnull = pl.col(f"__null_{c}")
            if c == LATLON:
                glat, glon = split_latlon(f"__gen_{c}")
                repl += [
                    pl.when(isnull)
                    .then(glat)
                    .otherwise(pl.col(ic.lat_column))
                    .alias(ic.lat_column),
                    pl.when(isnull)
                    .then(glon)
                    .otherwise(pl.col(ic.lon_column))
                    .alias(ic.lon_column),
                ]
                filled.append(pl.when(isnull).then(pl.lit(f"{ic.lat_column},{ic.lon_column}")))
            else:
                g = pl.col(f"__gen_{c}").cast(schema[c], strict=False)
                repl.append(pl.when(isnull).then(g).otherwise(pl.col(c)).alias(c))
                filled.append(pl.when(isnull).then(pl.lit(c)))
        rows = (
            rows.with_columns(repl)
            .with_columns(
                valid_coord_expr(cfg).alias("is_valid_coord"),
                pl.concat_str(filled, separator=",", ignore_nulls=True).alias("__filled"),
            )
            .filter(pl.col("__filled") != "")  # nothing was missing: no copy needed
            .with_columns(_flags("impute", pl.col("__filled"), pl.col(ID_COL)))
            .drop([c for c in rows.columns if c.startswith(("__gen_", "__null_"))] + ["__filled"])
        )
        out.append(rows)
    rows = pl.concat(out, how="diagonal_relaxed")
    for st in stats:  # per-target outcome
        ids = allp.filter(pl.col("target") == st["target"])[ID_COL]
        sub = rows.filter(pl.col("source_record_id").is_in(ids.implode()))
        st["imputed_copies"] = sub.height
        cols = []
        for c in st["columns"]:
            cols += [ic.lat_column, ic.lon_column] if c == LATLON else [c]
        st["non_null_after_pct"] = {
            c: round(float(sub[c].is_not_null().mean() or 0) * 100, 2) for c in cols
        }
        if LATLON in st["columns"]:
            st["valid_coord_after_pct"] = round(float(sub["is_valid_coord"].mean() or 0) * 100, 2)
    return rows, stats


# --------------------------------------------------------------------------- (b) temporal gaps
def gap_plan(cfg: Settings) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Seed allocation per (year, month, country) and the month-level gap summary."""
    from thor_synth.ingest import detect_gaps

    levels = cfg.fill.temporal.levels
    coverage, _ = detect_gaps(cfg)
    month = coverage.filter(pl.col("level") == "month")
    cells = coverage.filter(pl.col("level") == "month_country")
    plan: list[dict[str, Any]] = []
    flagged_months: set[tuple[int, int]] = set()
    if "month" in levels:
        for r in month.filter(pl.col("flagged")).iter_rows(named=True):
            y, m = int(r["year"]), int(r["month"])
            flagged_months.add((y, m))
            c = cells.filter((pl.col("year") == y) & (pl.col("month") == m)).with_columns(
                (pl.col("expected").fill_null(0) - pl.col("observed"))
                .clip(lower_bound=0)
                .alias("d")
            )
            tot = float(c["d"].sum() or 0)
            gap = f"{y}-{m:02d} (all countries)"
            if tot > 0:  # allocate the month deficit by each country's own shortfall
                for cr in c.filter(pl.col("d") > 0).iter_rows(named=True):
                    plan.append(
                        {
                            "gap": gap,
                            "level": "month",
                            "year": y,
                            "month": m,
                            "TGTCOUNTRY": cr["group_value"],
                            "deficit": r["deficit"] * cr["d"] / tot,
                        }
                    )
            else:
                plan.append(
                    {
                        "gap": gap,
                        "level": "month",
                        "year": y,
                        "month": m,
                        "TGTCOUNTRY": None,
                        "deficit": float(r["deficit"]),
                    }
                )
    if "month_country" in levels:
        for r in cells.filter(pl.col("flagged")).iter_rows(named=True):
            y, m = int(r["year"]), int(r["month"])
            if (y, m) in flagged_months:  # already covered by the month-level allocation
                continue
            plan.append(
                {
                    "gap": f"{y}-{m:02d} {r['group_value']}",
                    "level": "month_country",
                    "year": y,
                    "month": m,
                    "TGTCOUNTRY": r["group_value"],
                    "deficit": float(r["deficit"]),
                }
            )
    schema = {
        "gap": pl.String,
        "level": pl.String,
        "year": pl.Int64,
        "month": pl.Int64,
        "TGTCOUNTRY": pl.String,
        "deficit": pl.Float64,
    }
    plan_df = pl.DataFrame(plan, schema=schema)
    # month-level summary for the "expected vs generated" table
    keys = plan_df.select(
        "gap",
        "level",
        "year",
        "month",
        pl.when(pl.col("level") == "month_country").then(pl.col("TGTCOUNTRY")).alias("TGTCOUNTRY"),
    ).unique("gap", maintain_order=True)
    m_obs = month.select("year", "month", "observed", "expected")
    c_obs = cells.select(
        "year", "month", pl.col("group_value").alias("TGTCOUNTRY"), "observed", "expected"
    )
    summary = pl.concat(
        [
            keys.filter(pl.col("level") == "month").join(m_obs, on=["year", "month"], how="left"),
            keys.filter(pl.col("level") == "month_country").join(
                c_obs, on=["year", "month", "TGTCOUNTRY"], how="left"
            ),
        ],
        how="diagonal_relaxed",
    ).sort("year", "month", "gap")
    return plan_df, summary


def temporal(cfg: Settings, gen: SynthGenerator) -> tuple[pl.DataFrame, dict[str, Any]]:
    plan, summary = gap_plan(cfg)
    if plan.height == 0:
        logger.info("temporal_gap: no flagged gaps")
        return pl.DataFrame(), {"gaps": [], "scale": 1.0}
    known = _trained_values(cfg, "TGTCOUNTRY")
    if known:  # never seed a category the generator has not seen
        unseen = plan.filter(
            pl.col("TGTCOUNTRY").is_not_null() & ~pl.col("TGTCOUNTRY").is_in(known)
        )
        if unseen.height:
            logger.warning(
                f"temporal_gap: countries unseen in training, seeded without country: {unseen['TGTCOUNTRY'].unique().to_list()}"
            )
            plan = plan.with_columns(
                pl.when(pl.col("TGTCOUNTRY").is_in(known))
                .then(pl.col("TGTCOUNTRY"))
                .alias("TGTCOUNTRY")
            )
    total = float(plan["deficit"].sum())
    scale = min(1.0, cfg.fill.temporal.max_rows / total) if total > 0 else 1.0
    if scale < 1:
        logger.warning(
            f"temporal_gap: deficit {total:,.0f} > fill.temporal.max_rows; scaling by {scale:.3f}"
        )
    plan = plan.with_columns((pl.col("deficit") * scale).round(0).cast(pl.Int64).alias("n"))
    rng = np.random.default_rng(cfg.seed + 41)
    seeds: dict[bool, list[pl.DataFrame]] = {True: [], False: []}
    for r in plan.filter(pl.col("n") > 0).iter_rows(named=True):
        n, y, m = int(r["n"]), int(r["year"]), int(r["month"])
        days = np.arange(n) % calendar.monthrange(y, m)[1] + 1  # spread evenly over the month
        rng.shuffle(days)
        d: dict[str, Any] = {
            "year": [str(y)] * n,
            "month": [f"{m:02d}"] * n,
            "day": [f"{x:02d}" for x in days],
        }
        has_country = r["TGTCOUNTRY"] is not None
        if has_country:
            d["TGTCOUNTRY"] = [r["TGTCOUNTRY"]] * n
        d[GAP_KEY] = [r["gap"]] * n
        seeds[has_country].append(pl.DataFrame(d))
    out = []
    for has_country, frames in seeds.items():
        if not frames:
            continue
        seed = pl.concat(frames)
        seeded = {*DATE_PARTS, *(["TGTCOUNTRY"] if has_country else [])}
        with timed(f"temporal_gap: generating {seed.height:,} records"):
            res = gen.conditional(seed)
        res = from_model_frame(res, cfg).with_columns(
            _flags("temporal_gap", generated_columns(cfg, seeded))
        )
        out.append(res)
    rows = pl.concat(out, how="diagonal_relaxed")
    gen_counts = rows.group_by(GAP_KEY).len().rename({GAP_KEY: "gap", "len": "generated"})
    planned = plan.group_by("gap").agg(
        pl.col("deficit").sum().round(0).cast(pl.Int64), pl.col("n").sum().alias("planned")
    )
    summary = (
        summary.join(planned, on="gap", how="left")
        .join(gen_counts, on="gap", how="left")
        .with_columns(pl.col("generated").fill_null(0))
        .with_columns(
            (pl.col("observed") + pl.col("generated")).alias("observed_plus_generated"),
            ((pl.col("observed") + pl.col("generated")) / pl.col("expected"))
            .round(3)
            .alias("ratio_after"),
        )
    )
    write_table(plan, cfg.paths.tables_dir / "fill_gap_plan.csv")
    write_table(summary, cfg.paths.tables_dir / "fill_gap_summary.csv")
    return rows.drop(GAP_KEY), {
        "scale": scale,
        "planned": int(plan["n"].sum()),
        "generated": rows.height,
    }


# --------------------------------------------------------------------------- (c) rebalancing
def rebalance(cfg: Settings, gen: SynthGenerator) -> tuple[pl.DataFrame, dict[str, Any]]:
    rb = cfg.fill.rebalance
    col = rb.column
    if col not in model_columns(cfg):
        raise ValueError(f"fill.rebalance.column '{col}' is not a generator column")
    counts = (
        scan_thor(cfg).filter(pl.col(col).is_not_null()).group_by(col).len().collect().sort("len")
    )
    total = int(counts["len"].sum())
    rare = counts.filter(pl.col("len") / total < rb.min_share).with_columns(
        (rb.min_share * total - pl.col("len")).alias("deficit")
    )
    known = _trained_values(cfg, col)
    skipped = rare.filter(~pl.col(col).is_in(known))[col].to_list() if known else []
    if skipped:
        logger.warning(f"rebalance: {skipped} absent from the generator's training data, skipped")
    rare = rare.filter(~pl.col(col).is_in(skipped))
    if rare.height == 0:
        return pl.DataFrame(), {"classes": [], "skipped": skipped}
    scale = min(1.0, rb.max_rows / float(rare["deficit"].sum()))
    rare = rare.with_columns((pl.col("deficit") * scale).round(0).cast(pl.Int64).alias("n"))
    seed = pl.DataFrame(
        {col: [c for c, n in zip(rare[col], rare["n"], strict=True) for _ in range(n)]}
    )
    with timed(f"rebalance: generating {seed.height:,} records"):
        res = gen.conditional(seed)
    rows = from_model_frame(res, cfg).with_columns(
        _flags("rebalance", generated_columns(cfg, {col}))
    )
    stats = {
        "column": col,
        "share_in_months_without_real_records": share_outside_real_months(cfg, rows),
        "min_share": rb.min_share,
        "scale": scale,
        "classes": rare.rename({"len": "real_records"}).to_dicts(),
        "skipped": skipped,
    }
    return rows, stats


def rebalance_effect(cfg: Settings, extra: pl.DataFrame) -> dict[str, Any] | None:
    """Does adding rebalancing rows to the real training split help rare classes?"""
    from thor_synth import ml

    d = cfg.paths.synth_dir
    if extra.height == 0 or not (d / "train.parquet").exists():
        return None
    target = pl.col(cfg.ml.target).is_not_null()
    train = pl.read_parquet(d / "train.parquet").filter(target)
    holdout = pl.read_parquet(d / "holdout.parquet").filter(target)
    spec = ml.make_spec(cfg)
    extra = extra.select([c for c in train.columns if c in extra.columns]).filter(target)
    both = pl.concat([train, extra], how="diagonal_relaxed")
    spec = ml.fit_spec(spec, both, cfg)  # same class list for both models
    params = ml.base_params(cfg, len(spec.classes))
    X_ho, y_ho = ml.build_xy(holdout, spec)
    res: dict[str, Any] = {"classes": spec.classes}
    for name, df in (("real", train), ("real+rebalance", both)):
        df = df.sample(fraction=1.0, shuffle=True, seed=cfg.seed)
        n_va = max(1, df.height // 10)
        X_tr, y_tr = ml.build_xy(df.slice(n_va), spec)
        X_va, y_va = ml.build_xy(df.head(n_va), spec)
        model = ml.fit(X_tr, y_tr, X_va, y_va, params, 2000, cfg.ml.early_stopping_rounds)
        res[name] = ml.evaluate(model, X_ho, y_ho, spec.classes)
    return res


# --------------------------------------------------------------------------- store writer
def _conform(df: pl.DataFrame, schema: pl.Schema) -> pl.DataFrame:
    exprs = [
        (pl.col(c).cast(t, strict=False) if c in df.columns else pl.lit(None, t)).alias(c)
        for c, t in schema.items()
    ]
    return df.select(*exprs)


def write_filled(cfg: Settings, syn: pl.DataFrame) -> dict[str, Any]:
    """Write the filled store partition by partition (one partition in memory at a time)."""
    p, ic = cfg.paths, cfg.ingest
    parts = list_partitions(p.thor_dir)
    file_schema = pl.scan_parquet(parts[0][2] / "*.parquet").collect_schema()
    full_schema = pl.Schema({**dict(file_schema), **FLAG_DTYPES})
    imputed_ids = (
        syn.filter(pl.col("fill_mode") == "impute")["source_record_id"]
        if syn.height
        else pl.Series([], dtype=pl.Int64)
    )
    if syn.height:
        max_id = scan_thor(cfg).select(pl.col(ID_COL).max()).collect().item()
        syn = syn.with_columns(
            (pl.int_range(pl.len(), dtype=pl.Int64) + int(max_id) + 1).alias(ID_COL),
            pl.col("year").cast(pl.Int16),
            pl.col("month").cast(pl.Int8),
        ).filter(pl.col("year").is_not_null() & pl.col("month").is_not_null())
    syn_parts: dict[tuple[int, int], pl.DataFrame] = {}
    if syn.height:
        for key, df in syn.partition_by(["year", "month"], as_dict=True).items():
            y, m = int(key[0]), int(key[1])  # type: ignore[arg-type]
            syn_parts[(y, m)] = _conform(df, full_schema)
    tmp = p.filled_dir.with_name(p.filled_dir.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)

    def _write(df: pl.DataFrame, y: int, m: int) -> None:
        out = tmp / f"year={y}" / f"month={m:02d}"
        out.mkdir(parents=True, exist_ok=True)
        df.write_parquet(
            out / "00000000.parquet",
            compression=ic.compression,
            compression_level=ic.compression_level,
        )

    ids = imputed_ids.implode()
    for y, m, pdir in parts:
        orig = pl.read_parquet(pdir / "*.parquet").with_columns(
            pl.lit(False).alias("is_synthetic"),
            pl.lit(None, pl.String).alias("fill_mode"),
            pl.lit(None, pl.String).alias("filled_columns"),
            pl.lit(None, pl.Int64).alias("source_record_id"),
            pl.col(ID_COL).is_in(ids).alias("has_imputed_version"),
        )
        s = syn_parts.pop((y, m), None)
        _write(orig if s is None else pl.concat([orig, s]), y, m)
    for (y, m), s in sorted(syn_parts.items()):  # months with no original partition
        _write(s, y, m)
    if p.filled_dir.exists():
        shutil.rmtree(p.filled_dir)
    tmp.rename(p.filled_dir)
    return {"partitions": len(list_partitions(p.filled_dir))}


def check_invariants(cfg: Settings) -> dict[str, Any]:
    """Counts that must add up in the filled store (raises if any check fails)."""
    f = scan_filled(cfg)
    n_orig = scan_thor(cfg).select(pl.len()).collect().item()
    n_real = view(f, "real").select(pl.len()).collect().item()
    modes = dict(view(f, "synthetic").group_by("fill_mode").len().collect().iter_rows())
    n_has_imp = (
        view(f, "real").filter(pl.col("has_imputed_version")).select(pl.len()).collect().item()
    )
    n_aug = view(f, "augmented").select(pl.len()).collect().item()
    n_all = f.select(pl.len()).collect().item()
    n_ids = f.select(pl.col(ID_COL).n_unique()).collect().item()
    bad_flags = (
        view(f, "synthetic")
        .filter(
            pl.col("fill_mode").is_null()
            | ~pl.col("fill_mode").is_in(list(MODES))
            | pl.col("filled_columns").is_null()
        )
        .select(pl.len())
        .collect()
        .item()
    )
    checks = {
        "original_rows_preserved": n_real == n_orig,
        "one_copy_per_imputed_record": n_has_imp == modes.get("impute", 0),
        "augmented_adds_up": n_aug
        == n_real - n_has_imp + modes.get("impute", 0) + modes.get("temporal_gap", 0),
        "total_adds_up": n_all == n_real + sum(modes.values()),
        "record_ids_unique": n_ids == n_all,
        "synthetic_rows_fully_flagged": bad_flags == 0,
    }
    res = {
        "checks": checks,
        "rows": {
            "original": n_orig,
            "real_in_filled": n_real,
            "augmented": n_aug,
            "total": n_all,
            **{f"synthetic_{k}": v for k, v in modes.items()},
        },
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"filled-store invariants failed: {failed} ({res['rows']})")
    return res


# --------------------------------------------------------------------------- figures
def fig_gaps(summary: pl.DataFrame, path: Path) -> Path:
    s = summary.filter(pl.col("expected").is_not_null()).sort(
        "year", "month", "gap", descending=True
    )
    labels = s["gap"].to_list()
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(labels) + 1.7))
    obs, gen = s["observed"].to_numpy(), s["generated"].to_numpy()
    ax.barh(
        y,
        obs,
        0.62,
        color=plotting.REAL_COLOR,
        label="observed (real)",
        edgecolor=plotting.SURFACE,
        linewidth=1.2,
    )
    ax.barh(
        y,
        gen,
        0.62,
        left=obs,
        color=plotting.SYNTH_COLOR,
        label="generated (temporal_gap)",
        edgecolor=plotting.SURFACE,
        linewidth=1.2,
    )
    ax.scatter(
        s["expected"].to_numpy(),
        y,
        marker="|",
        s=260,
        lw=2,
        color=plotting.INK,
        label="expected (rolling median)",
        zorder=4,
    )
    ax.set_yticks(y, labels)
    ax.xaxis.set_major_formatter(plotting.human_fmt)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Flagged temporal gaps: observed + generated vs expected records", pad=22)
    plotting.subtitle(
        ax,
        "Expected = centred 13-month rolling median (see thor ingest); generated rows are synthetic",
    )
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    return plotting.finish(fig, path)


def fig_imputed_classes(cfg: Settings, rows: pl.DataFrame, path: Path) -> Path | None:
    col = "WEAPONTYPECLASS"
    if rows.height == 0 or col not in rows.columns:
        return None
    imp = rows.filter(pl.col("filled_columns").str.contains(col))
    if imp.height == 0:
        return None
    real = (
        scan_thor(cfg)
        .filter(pl.col(col).is_not_null())
        .group_by(col)
        .len()
        .collect()
        .with_columns((pl.col("len") / pl.col("len").sum() * 100).alias("pct"))
    )
    synth = (
        imp.group_by(col)
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum() * 100).alias("pct"))
    )
    order = real.sort("pct")[col].to_list()
    rv = dict(zip(real[col], real["pct"], strict=True))
    sv = dict(zip(synth[col], synth["pct"], strict=True))
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(order) + 1.6))
    ax.barh(
        y + 0.19,
        [rv.get(c, 0) for c in order],
        0.36,
        color=plotting.REAL_COLOR,
        label="records with a recorded class (real)",
    )
    ax.barh(
        y - 0.19,
        [sv.get(c, 0) for c in order],
        0.36,
        color=plotting.SYNTH_COLOR,
        label=f"imputed copies (n={imp.height:,})",
    )
    ax.set_yticks(y, order)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Weapon class shares (%): recorded vs imputed", pad=22)
    plotting.subtitle(
        ax, "Imputation is conditional on each record's date, aircraft, target, country, ..."
    )
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    return plotting.finish(fig, path)


def comparison_maps(
    cfg: Settings, syn: pl.DataFrame, summary: pl.DataFrame | None
) -> dict[str, Path]:
    from thor_synth import maps

    fd = cfg.paths.figures_dir
    out: dict[str, Path | None] = {}
    imp = (
        syn.filter(
            (pl.col("fill_mode") == "impute")
            & pl.col("filled_columns").str.contains(cfg.ingest.lat_column)
        )
        if syn.height
        else syn
    )
    if imp.height:
        out["imputed_coords"] = maps.comparison_map(
            cfg,
            scan_thor(cfg),
            imp.lazy(),
            fd / "density_imputed_coords.png",
            labels=(
                "Real records with valid coordinates",
                "Imputed coordinates (synthetic copies)",
            ),
        )
    if summary is not None and summary.height:
        top = summary.filter(pl.col("level") == "month").sort("generated", descending=True).head(1)
        if top.height:
            y, m = int(top["year"][0]), int(top["month"][0])
            prev_m = (y * 12 + m - 2) // 12, (y * 12 + m - 2) % 12 + 1
            next_m = (y * 12 + m) // 12, (y * 12 + m) % 12 + 1
            ym = pl.col("year").cast(pl.Int32) * 12 + pl.col("month").cast(pl.Int32)
            near = scan_thor(cfg).filter(
                ym.is_in([prev_m[0] * 12 + prev_m[1], next_m[0] * 12 + next_m[1]])
            )
            gap = syn.filter(
                (pl.col("fill_mode") == "temporal_gap")
                & (pl.col("year") == y)
                & (pl.col("month") == m)
            )
            out["gap_month"] = maps.comparison_map(
                cfg,
                near,
                gap.lazy(),
                fd / "density_gap_fill.png",
                labels=(
                    f"Real, neighbouring months {prev_m[0]}-{prev_m[1]:02d} and {next_m[0]}-{next_m[1]:02d}",
                    f"Synthetic fill for {y}-{m:02d}",
                ),
            )
    return {k: v for k, v in out.items() if v is not None}


# --------------------------------------------------------------------------- driver
def outputs(cfg: Settings) -> list[Path]:
    return [cfg.paths.filled_dir, cfg.paths.tables_dir / "fill_summary.json"]


def enabled_modes(cfg: Settings) -> list[str]:
    f = cfg.fill
    on = {
        "impute": f.impute.enabled,
        "temporal_gap": f.temporal.enabled,
        "rebalance": f.rebalance.enabled,
    }
    return [m for m in MODES if on[m]]


def run(
    cfg: Settings,
    force: bool = False,
    modes: Sequence[str] | None = None,
    generator: SynthGenerator | None = None,
    quiet: bool = False,
) -> None:
    if modes is None and stage_done(cfg, STAGE, outputs(cfg), force):
        return
    modes = list(modes) if modes else enabled_modes(cfg)
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"unknown fill modes {unknown}; choose from {MODES}")
    gen = generator or load_generator(cfg, quiet)
    p = cfg.paths
    frames: list[pl.DataFrame] = []
    summary: dict[str, Any] = {"modes": modes}
    gap_summary = None
    if "impute" in modes:
        rows, summary["impute"] = impute(cfg, gen)
        frames.append(rows)
    if "temporal_gap" in modes:
        rows, summary["temporal_gap"] = temporal(cfg, gen)
        frames.append(rows)
        if (p.tables_dir / "fill_gap_summary.csv").exists() and rows.height:
            gap_summary = pl.read_csv(p.tables_dir / "fill_gap_summary.csv")
    rebalance_rows = pl.DataFrame()
    if "rebalance" in modes:
        rebalance_rows, summary["rebalance"] = rebalance(cfg, gen)
        frames.append(rebalance_rows)
    frames = [f for f in frames if f.height]
    syn = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()
    with timed("writing data/processed/thor_filled"):
        summary["store"] = write_filled(cfg, syn)
    summary["invariants"] = check_invariants(cfg)
    logger.info(f"fill invariants OK: {summary['invariants']['rows']}")

    figs: dict[str, Path] = {}
    from thor_synth import describe

    f = scan_filled(cfg)
    real_t = describe.compute_tables(view(f, "real"), cfg)
    aug_t = describe.compute_tables(view(f, "augmented"), cfg)
    write_table(aug_t["records_by_month"], p.tables_dir / "fill_records_by_month_augmented.csv")
    figs["monthly"] = describe.fig_monthly(
        real_t,
        cfg,
        p.figures_dir / "fill_monthly_real_vs_augmented.png",
        compare=aug_t,
        labels=("real records", "augmented (real + imputed copies + temporal-gap fill)"),
    )
    if gap_summary is not None and gap_summary.height:
        figs["gaps"] = fig_gaps(gap_summary, p.figures_dir / "fill_gaps.png")
    if syn.height:
        fi = fig_imputed_classes(
            cfg,
            syn.filter(pl.col("fill_mode") == "impute"),
            p.figures_dir / "fill_imputed_classes.png",
        )
        if fi:
            figs["imputed_classes"] = fi
        figs.update(comparison_maps(cfg, syn, gap_summary))
    if rebalance_rows.height:
        with timed("rebalance effect on LightGBM"):
            eff = rebalance_effect(cfg, rebalance_rows)
        if eff:
            write_json(eff, p.tables_dir / "fill_rebalance_effect.json")
            summary["rebalance_effect"] = {
                k: {m: eff[k][m] for m in ("macro_f1", "balanced_accuracy")}
                for k in ("real", "real+rebalance")
            }
    summary["figures"] = {k: str(v) for k, v in figs.items()}
    write_json(summary, p.tables_dir / "fill_summary.json")
    from thor_synth.synth import write_report

    path = write_report(cfg)
    mark_stage(cfg, STAGE, ["seed", "fill", "synth"])
    logger.info(f"fill done: {syn.height:,} synthetic rows ({', '.join(modes)}); report {path}")


# --------------------------------------------------------------------------- report
def report_section(cfg: Settings) -> list[str]:
    p = cfg.paths
    path = p.tables_dir / "fill_summary.json"
    if not path.exists():
        return []
    s = json.loads(path.read_text())
    rep = p.reports_dir
    inv = s["invariants"]
    rows = inv["rows"]
    lines = [
        "## 2. Gap filling (`thor fill`)",
        "",
        f"Store: `{rel(p.filled_dir, rep)}` ({s['store']['partitions']} partitions). "
        f"{rows['original']:,} original rows are kept unchanged (`is_synthetic = false`). "
        "Synthetic rows by mode: "
        + ", ".join(
            f"`{k.removeprefix('synthetic_')}` {v:,}"
            for k, v in rows.items()
            if k.startswith("synthetic_")
        )
        + f". The *augmented* view (originals without an imputed copy + imputed copies + temporal-gap rows) has {rows['augmented']:,} rows.",
        "",
        "Select subsets with `thor_synth.io.view(scan_filled(cfg), 'real' | 'augmented' | 'synthetic')`, "
        "or rebuild the descriptive charts on a view with `thor describe --view augmented`.",
        "",
        "Invariant checks: "
        + ", ".join(f"{k} {'OK' if v else 'FAILED'}" for k, v in inv["checks"].items())
        + ".",
        "",
    ]
    if "impute" in s:
        lines += [
            "### (a) Imputation",
            "",
            "| Target | Filter | Imputed columns | Matching records | Selected (cap) | Imputed copies | Non-null after (%) |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in s["impute"]:
            nn = ", ".join(f"{k} {v}" for k, v in t.get("non_null_after_pct", {}).items())
            if "valid_coord_after_pct" in t:
                nn += f"; valid coordinates {t['valid_coord_after_pct']}"
            lines.append(
                f"| {t['target']} | `{t['where']}` | {', '.join(t['columns'])} | {t['matching_records']:,} | "
                f"{t['selected']:,} | {t.get('imputed_copies', 0):,} | {nn} |"
            )
        lines += [
            "",
            "Each imputed copy keeps every other column of its source record (`source_record_id`). "
            "Only the null values of the listed columns are generated, conditional on the known ones.",
            "",
        ]
    tg = s.get("temporal_gap")
    gs_path = p.tables_dir / "fill_gap_summary.csv"
    if tg and gs_path.exists():
        g = pl.read_csv(gs_path)
        lines += [
            "### (b) Temporal gaps",
            "",
            f"Generated {tg.get('generated', 0):,} records for the flagged gaps (scale factor {tg.get('scale', 1):.3f}; "
            "1.0 = the full deficit, smaller when capped by `fill.temporal.max_rows`).",
            "",
            "| Gap | Observed | Expected | Generated | Observed + generated / expected |",
            "|---|---|---|---|---|",
        ]
        for r in g.iter_rows(named=True):
            lines.append(
                f"| {r['gap']} | {r['observed'] or 0:,} | {r['expected'] or 0:,.0f} | {r['generated'] or 0:,} | "
                f"{(r['ratio_after'] if r['ratio_after'] is not None else float('nan')):.2f} |"
            )
        lines += [""]
    rb = s.get("rebalance")
    if rb and rb.get("classes"):
        n_rb = sum(c["n"] for c in rb["classes"])
        lines += [
            "### (c) Rebalancing (ML augmentation demo, not part of the augmented view)",
            "",
            "| Class | Real records | Generated |",
            "|---|---|---|",
            *[f"| {c[rb['column']]} | {c['real_records']:,} | {c['n']:,} |" for c in rb["classes"]],
            "",
            "Their dates are generated, not seeded: "
            f"{share_with_count(rb.get('share_in_months_without_real_records'), n_rb)} "
            "fall in months without any real record.",
            "",
        ]
        eff = s.get("rebalance_effect")
        if eff:
            lines += [
                f"LightGBM on the synth training split, evaluated on the real holdout: macro-F1 "
                f"{eff['real']['macro_f1']:.3f} (real only) vs {eff['real+rebalance']['macro_f1']:.3f} "
                f"(real + rebalancing rows); balanced accuracy {eff['real']['balanced_accuracy']:.3f} vs "
                f"{eff['real+rebalance']['balanced_accuracy']:.3f}. Per-class details: "
                f"`{rel(p.tables_dir / 'fill_rebalance_effect.json', rep)}`.",
                "",
            ]
    for key in ("monthly", "gaps", "gap_month", "imputed_classes", "imputed_coords"):
        if key in s.get("figures", {}):
            lines += [f"![{key}]({rel(Path(s['figures'][key]), rep)})", ""]
    lines += [
        "### Limitations",
        "",
        "* The generator learns from the recorded data, including its biases. It cannot recover what "
        "was never recorded: a filled gap shows what a *typical* month would have looked like, not what happened.",
        "* Expected volumes come from a rolling median. Real operational changes (pauses, surges) are "
        "excluded through `ingest.gaps.ignore` only where they are configured.",
        "* Imputed coordinates are plausible locations for a record's context, not reconstructed targets. "
        "**Never use them for UXO survey, clearance or any safety decision.**",
        "",
    ]
    return lines
