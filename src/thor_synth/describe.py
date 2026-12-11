"""Stage 2 - descriptive statistics as lazy aggregations over the partitioned store.

Every number is computed with a Polars lazy query (streaming engine); only small aggregate
tables are materialised. ``compute_tables`` takes any LazyFrame with the processed schema so
the same code runs on the real store and on the gap-filled store (``thor fill``).

Tonnage proxy (assumptions, also in docs/methodology.md):
    tons = NUMWEAPONSDELIVERED x WEAPONTYPEWEIGHT / 2000   (short tons)
* WEAPONTYPEWEIGHT is the nominal unit weight in lb from the THOR weapon glossary.
* Only ordnance classes count (guns: NUMWEAPONSDELIVERED is rounds/hundreds of rounds;
  non-ordnance: cargo tons, passengers, leaflets...).
* Records with more than ``max_weapons_per_record`` weapons are excluded as entry/unit errors.
* Weights of 0 or missing contribute nothing. The result is a proxy, not an official total.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from loguru import logger

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.io import mark_stage, rel, scan_thor, stage_done, write_table

STAGE = "describe"
TOP_DIMS = {
    "aircraft": "AIRCRAFT_ROOT",
    "weapon_class": "WEAPONTYPECLASS",
    "weapon_type": "WEAPONTYPE",
    "target_type": "TGTTYPE",
    "mission_function": "MFUNC_DESC",
}
PERIOD_LABELS = {"D": "Day", "N": "Night", "M": "Morning twilight (M)", "E": "Evening twilight (E)"}


def tonnage_expr(cfg: Settings) -> pl.Expr:
    t = cfg.describe.tonnage
    n, w = pl.col("NUMWEAPONSDELIVERED"), pl.col("WEAPONTYPEWEIGHT")
    ok = (
        pl.col("WEAPONTYPECLASS").is_in(t.ordnance_classes)
        & n.is_between(1, t.max_weapons_per_record)
        & (w > 0)
    )
    return pl.when(ok).then(n.cast(pl.Float64) * w / 2000.0).otherwise(0.0).alias("tons")


def compute_tables(lf: pl.LazyFrame, cfg: Settings) -> dict[str, pl.DataFrame]:
    """All descriptive tables as small DataFrames (keys are file stems)."""
    t = cfg.describe.tonnage
    names = set(lf.collect_schema().names())
    lf = lf.with_columns(tonnage_expr(cfg))
    acft = pl.col("NUMOFACFT").fill_null(1) if "NUMOFACFT" in names else pl.lit(1)
    base_aggs = [
        pl.len().alias("records"),
        acft.sum().alias("aircraft_sorties"),
        pl.col("tons").sum().round(1).alias("tons"),
        (pl.col("is_valid_coord").mean() * 100).round(2).alias("pct_valid_coords"),
    ]
    q: dict[str, pl.LazyFrame] = {
        "records_by_month": lf.group_by("year", "month").agg(base_aggs).sort("year", "month"),
        "records_by_year": lf.group_by("year").agg(base_aggs).sort("year"),
        "records_by_phase": lf.group_by("campaign_phase").agg(
            [
                *base_aggs,
                pl.col(cfg.ingest.date_column).min().alias("first"),
                pl.col(cfg.ingest.date_column).max().alias("last"),
            ]
        ),
        "tonnage_by_class": lf.filter(pl.col("tons") > 0)
        .group_by("WEAPONTYPECLASS")
        .agg(pl.len().alias("records"), pl.col("tons").sum().round(1).alias("tons"))
        .sort("tons", descending=True),
        "tonnage_exclusions": lf.filter(pl.col("WEAPONTYPECLASS").is_in(t.ordnance_classes)).select(
            pl.len().alias("ordnance_records"),
            (pl.col("NUMWEAPONSDELIVERED") > t.max_weapons_per_record)
            .sum()
            .alias("excluded_too_many_weapons"),
            (pl.col("WEAPONTYPEWEIGHT").fill_null(0) <= 0).sum().alias("zero_or_missing_weight"),
            pl.col("NUMWEAPONSDELIVERED").is_null().sum().alias("missing_count"),
        ),
        # every table in a fixed row order: the same data give the same files on every run
        "country_by_service": lf.group_by("TGTCOUNTRY", "MILSERVICE")
        .agg(pl.len().alias("records"))
        .sort("TGTCOUNTRY", "MILSERVICE", nulls_last=True),
        "period_by_year": lf.group_by("year", "PERIODOFDAY")
        .agg(pl.len().alias("records"))
        .sort("year", "PERIODOFDAY", nulls_last=True),
    }
    for stem, col in TOP_DIMS.items():
        if col in names:
            q[f"top_{stem}"] = (
                lf.group_by(col)
                .agg(pl.len().alias("records"), pl.col("tons").sum().round(1).alias("tons"))
                .with_columns(
                    (pl.col("records") / pl.col("records").sum() * 100)
                    .round(2)
                    .alias("pct_records")
                )
                .sort("records", descending=True)
            )
    keys = list(q)
    frames = [q[k].collect(engine="streaming") for k in keys]
    out = dict(zip(keys, frames, strict=True))
    for stem in TOP_DIMS:
        if f"top_{stem}" in out:
            out[f"top_{stem}"] = out[f"top_{stem}"].head(cfg.describe.top_n)
    order = {p: i for i, p in enumerate(cfg.phases.ids)}
    out["records_by_phase"] = (
        out["records_by_phase"]
        .with_columns(
            pl.col("campaign_phase").replace_strict(order, default=99).alias("_o"),
            ((pl.col("last") - pl.col("first")).dt.total_days() + 1).alias("days_covered"),
            pl.col("campaign_phase")
            .replace_strict(cfg.phases.labels, default=pl.col("campaign_phase"))
            .alias("label"),
        )
        .with_columns(
            (pl.col("records") / pl.col("days_covered")).round(1).alias("records_per_day"),
            (pl.col("tons") / pl.col("days_covered")).round(1).alias("tons_per_day"),
        )
        .sort("_o")
        .drop("_o")
    )
    return out


def null_rate_by_year(lf: pl.LazyFrame, exclude: set[str]) -> pl.DataFrame:
    cols = [c for c in lf.collect_schema().names() if c not in exclude]
    wide = (
        lf.group_by("year")
        .agg([(pl.col(c).null_count() / pl.len() * 100).alias(c) for c in cols])
        .sort("year")
        .collect(engine="streaming")
    )
    return wide.unpivot(index="year", variable_name="column", value_name="null_pct")


# --------------------------------------------------------------------------- figures
def fig_monthly(
    tables: dict[str, pl.DataFrame],
    cfg: Settings,
    path: Path,
    compare: dict[str, pl.DataFrame] | None = None,
    labels: tuple[str, str] = ("real", "real + synthetic"),
) -> Path:
    """Records and tonnage per month in two stacked panels (shared x, separate y)."""

    def _d(df: pl.DataFrame) -> tuple[list[dt.date], pl.DataFrame]:
        df = df.sort("year", "month")
        return [dt.date(y, m, 15) for y, m in zip(df["year"], df["month"], strict=True)], df

    d, m = _d(tables["records_by_month"])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True, gridspec_kw={"hspace": 0.28})
    lo, hi = min(d) - dt.timedelta(days=20), max(d) + dt.timedelta(days=20)
    for ax, col, title in [
        (axes[0], "records", "THOR records per month"),
        (axes[1], "tons", "Ordnance delivered per month (tonnage proxy, short tons)"),
    ]:
        plotting.shade_phases(ax, cfg.phases, xmin=lo, xmax=hi, label=ax is axes[0])
        if compare is not None:
            dc, mc = _d(compare["records_by_month"])
            ax.plot(
                dc, mc[col].to_list(), color=plotting.SYNTH_COLOR, lw=1.4, label=labels[1], zorder=3
            )
        ax.plot(d, m[col].to_list(), color=plotting.REAL_COLOR, lw=1.6, label=labels[0], zorder=4)
        ax.yaxis.set_major_formatter(plotting.human_fmt)
        ax.set_title(title, pad=20 if ax is axes[0] else 6)
        ax.set_xlim(lo, hi)
    plotting.date_axis(axes[1])
    if compare is not None:
        axes[1].legend(loc="upper right", bbox_to_anchor=(1, -0.1), ncol=2)
    return plotting.finish(fig, path)


def fig_phase(tables: dict[str, pl.DataFrame], path: Path) -> Path:
    ph = tables["records_by_phase"].filter(pl.col("records") > 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"wspace": 0.55})
    labels = ph["label"].to_list()
    plotting.barh(axes[0], labels, ph["records_per_day"].to_list(), value_fmt="{:,.0f}")
    axes[0].set_title("Records per day, by campaign phase")
    plotting.barh(axes[1], labels, ph["tons_per_day"].to_list(), value_fmt="{:,.0f}")
    axes[1].set_title("Tonnage proxy per day (short tons)")
    for ax in axes:  # chronological top-to-bottom reads better than ranked here
        ax.invert_yaxis()
        ax.set_yticks(ax.get_yticks(), labels[::-1])
    return plotting.finish(fig, path)


def fig_top(tables: dict[str, pl.DataFrame], path: Path, n: int) -> Path:
    panels = [
        ("top_aircraft", "AIRCRAFT_ROOT", "Aircraft (root type)"),
        ("top_weapon_class", "WEAPONTYPECLASS", "Weapon class (derived)"),
        ("top_target_type", "TGTTYPE", "Target type"),
        ("top_mission_function", "MFUNC_DESC", "Mission function"),
    ]
    panels = [p for p in panels if p[0] in tables]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), gridspec_kw={"wspace": 0.6, "hspace": 0.3})
    for ax, (key, col, title) in zip(axes.flat, panels, strict=False):
        df = tables[key].head(n)
        labels = [("(missing)" if v is None else str(v))[:26] for v in df[col].to_list()]
        plotting.barh(ax, labels, df["records"].to_list(), value_fmt="{:,.0f}")
        ax.set_title(f"Top {len(labels)}: {title}")
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Records by category",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="semibold",
        color=plotting.INK,
    )
    return plotting.finish(fig, path)


def fig_country_service(tables: dict[str, pl.DataFrame], path: Path) -> Path:
    df = tables["country_by_service"].with_columns(
        pl.col("TGTCOUNTRY").fill_null("(missing)"), pl.col("MILSERVICE").fill_null("(missing)")
    )
    countries = (
        df.group_by("TGTCOUNTRY")
        .agg(pl.sum("records"))
        .sort("records", descending=True)["TGTCOUNTRY"]
        .to_list()[:8]
    )
    services = (
        df.group_by("MILSERVICE")
        .agg(pl.sum("records"))
        .sort("records", descending=True)["MILSERVICE"]
        .to_list()[:9]
    )
    mat = np.zeros((len(countries), len(services)))
    for r in df.iter_rows(named=True):
        if r["TGTCOUNTRY"] in countries and r["MILSERVICE"] in services:
            mat[countries.index(r["TGTCOUNTRY"]), services.index(r["MILSERVICE"])] = r["records"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(np.log10(mat + 1), cmap=plotting.SEQ_CMAP, aspect="auto")
    ax.set_xticks(range(len(services)), services, rotation=0)
    ax.set_yticks(range(len(countries)), countries)
    ax.grid(False)
    for i in range(len(countries)):
        for j in range(len(services)):
            v = mat[i, j]
            if v > 0:
                dark = np.log10(v + 1) > 0.6 * np.log10(mat.max() + 1)
                ax.text(
                    j,
                    i,
                    plotting.human(v),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if dark else plotting.INK,
                )
    ax.set_title("Records by target country and military service", pad=20)
    plotting.subtitle(ax, "Cell shade is log-scaled; numbers are record counts")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("log10(records + 1)")
    cb.outline.set_visible(False)
    return plotting.finish(fig, path)


def fig_day_night(tables: dict[str, pl.DataFrame], path: Path) -> Path:
    df = tables["period_by_year"].with_columns(pl.col("PERIODOFDAY").fill_null("missing"))
    years = sorted(df["year"].unique().to_list())
    cats = ["D", "N", "M", "E", "missing"]
    colors = {
        "D": plotting.PALETTE[3],
        "N": plotting.PALETTE[6],
        "M": plotting.PALETTE[1],
        "E": plotting.PALETTE[0],
        "missing": plotting.OTHER,
    }
    tot = df.group_by("year").agg(pl.sum("records").alias("tot"))
    df = df.join(tot, on="year").with_columns(
        (pl.col("records") / pl.col("tot") * 100).alias("pct")
    )
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bottom = np.zeros(len(years))
    for c in cats:
        vals = np.array(
            [
                df.filter((pl.col("year") == y) & (pl.col("PERIODOFDAY") == c))["pct"].sum()
                for y in years
            ]
        )
        ax.bar(
            years,
            vals,
            bottom=bottom,
            width=0.72,
            color=colors[c],
            label=PERIOD_LABELS.get(c, "missing"),
            edgecolor="white",
            linewidth=1.5,
            zorder=2,
        )
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of records")
    ax.set_xticks(years, [str(y) for y in years])
    ax.set_title("Day / night split by year (PERIODOFDAY)", pad=20)
    plotting.subtitle(ax, "M and E codes are undocumented; interpreted as twilight periods")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return plotting.finish(fig, path)


def fig_null_heatmap(nulls: pl.DataFrame, path: Path) -> Path:
    piv = nulls.pivot(on="year", index="column", values="null_pct").sort("column")
    years = [c for c in piv.columns if c != "column"]
    mat = piv.select(years).to_numpy()
    fig, ax = plt.subplots(figsize=(8.5, max(5, 0.15 * len(piv) + 1.2)))
    im = ax.imshow(
        mat, cmap=plotting.SEQ_CMAP, vmin=0, vmax=100, aspect="auto", interpolation="nearest"
    )
    ax.set_yticks(range(len(piv)), piv["column"].to_list(), fontsize=6.5)
    ax.set_xticks(range(len(years)), years, fontsize=8)
    ax.grid(False)
    ax.set_title("Null rate (%) by column and year", pad=20)
    plotting.subtitle(ax, "After cleaning: null tokens and -1 sentinels count as missing")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("% null")
    cb.outline.set_visible(False)
    return plotting.finish(fig, path)


# --------------------------------------------------------------------------- report
def _md_table(df: pl.DataFrame, cols: list[str], n: int = 20) -> str:
    df = df.select(cols).head(n)
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    rows = []
    for r in df.iter_rows():
        rows.append(
            "| "
            + " | ".join(
                f"{v:,.0f}"
                if isinstance(v, float) and abs(v) >= 100
                else (
                    f"{v:,}"
                    if isinstance(v, int) and not isinstance(v, bool) and abs(v) >= 10000
                    else str(v)
                )
                for v in r
            )
            + " |"
        )
    return head + "\n".join(rows) + "\n"


def write_report(tables: dict[str, pl.DataFrame], figs: dict[str, Path], cfg: Settings) -> Path:
    rep = cfg.paths.reports_dir
    by_year = tables["records_by_year"]
    total = int(by_year["records"].sum())
    tons = float(by_year["tons"].sum())
    valid = float((by_year["records"] * by_year["pct_valid_coords"]).sum() / total)
    excl = tables["tonnage_exclusions"].row(0, named=True)
    first, last = by_year["year"].min(), by_year["year"].max()
    sub = cfg.paths.reports_dir.parent.name == "views"
    lines = [
        "# Descriptive statistics"
        + (f" - view `{cfg.paths.reports_dir.name}` of the filled store" if sub else ""),
        "",
        *(
            [
                "> Built from `data/processed/thor_filled/` filtered with `io.view(..., "
                f"'{cfg.paths.reports_dir.name}')`. Synthetic rows are statistical artefacts.",
                "",
            ]
            if sub
            else []
        ),
        "Generated by `thor describe` from the partitioned store with lazy Polars aggregations. "
        "Tables are in `reports/tables/`. *Records* are THOR rows (roughly one aircraft-mission x weapon "
        "line), not missions or sorties.",
        "",
        "## Headline numbers",
        "",
        f"* **{total:,} records**, {first}-{last}",
        f"* **{valid:.1f}%** of records have a valid target coordinate (inside lat 5-25, lon 95-115, not 0)",
        f"* **{tons / 1e6:.2f} million short tons** of ordnance (tonnage proxy, see below)",
        f"* Tonnage exclusions among {excl['ordnance_records']:,} ordnance records: {excl['excluded_too_many_weapons']:,} with > "
        f"{cfg.describe.tonnage.max_weapons_per_record} weapons, {excl['zero_or_missing_weight']:,} with zero/missing unit weight",
        "",
        "## Activity over time",
        "",
        f"![monthly]({rel(figs['monthly'], rep)})",
        "",
        f"![phase]({rel(figs['phase'], rep)})",
        "",
        _md_table(
            tables["records_by_phase"],
            ["label", "first", "last", "records", "records_per_day", "tons", "tons_per_day"],
        ),
        "",
        "## What, who and where",
        "",
        f"![top]({rel(figs['top'], rep)})",
        "",
        f"![country]({rel(figs['country'], rep)})",
        "",
        "Tonnage proxy by weapon class:",
        "",
        _md_table(tables["tonnage_by_class"], ["WEAPONTYPECLASS", "records", "tons"]),
        "",
        "## Day and night",
        "",
        f"![daynight]({rel(figs['day_night'], rep)})",
        "",
        "## Data quality: missingness",
        "",
        f"![nulls]({rel(figs['nulls'], rep)})",
        "",
        "## Tonnage proxy: assumptions",
        "",
        "`tons = NUMWEAPONSDELIVERED x WEAPONTYPEWEIGHT / 2000` (short tons), only for ordnance classes "
        f"{cfg.describe.tonnage.ordnance_classes}; records with more than {cfg.describe.tonnage.max_weapons_per_record} "
        "weapons are excluded as entry or unit errors; WEAPONTYPEWEIGHT is the nominal unit weight (lb). "
        "This is a proxy for comparing periods and categories, not an official total.",
        "",
    ]
    path = rep / "descriptive.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def outputs(cfg: Settings) -> list[Path]:
    return [
        cfg.paths.reports_dir / "descriptive.md",
        cfg.paths.tables_dir / "records_by_month.csv",
        cfg.paths.figures_dir / "null_rate_heatmap.png",
    ]


def for_view(cfg: Settings, kind: str) -> Settings:
    """Same settings, with reports written to ``reports/views/<kind>/``."""
    paths = cfg.paths.model_copy(update={"reports_dir": cfg.paths.reports_dir / "views" / kind})
    return cfg.model_copy(update={"paths": paths})


def run(cfg: Settings, force: bool = False, view: str | None = None) -> None:
    """Describe the processed store, or (``view``) a subset of the filled store.

    ``view`` is one of ``real``, ``augmented``, ``synthetic`` or ``all`` (see
    :func:`thor_synth.io.view`); outputs then go to ``reports/views/<view>/``.
    """
    stage = STAGE
    if view is None:
        lf = scan_thor(cfg)
    else:
        from thor_synth.io import scan_filled
        from thor_synth.io import view as select

        lf = select(scan_filled(cfg), view)  # type: ignore[arg-type]
        cfg, stage = for_view(cfg, view), f"{STAGE}_{view}"
    if stage_done(cfg, stage, outputs(cfg), force):
        return
    tables = compute_tables(lf, cfg)
    exclude = {"RECORD_ID", "year", "month"}
    tables["null_rate_by_year"] = null_rate_by_year(lf, exclude)
    for name, df in tables.items():
        write_table(df, cfg.paths.tables_dir / f"{name}.csv")
    fd = cfg.paths.figures_dir
    figs = {
        "monthly": fig_monthly(tables, cfg, fd / "monthly_activity.png"),
        "phase": fig_phase(tables, fd / "phase_intensity.png"),
        "top": fig_top(tables, fd / "top_categories.png", cfg.describe.top_n),
        "country": fig_country_service(tables, fd / "country_by_service.png"),
        "day_night": fig_day_night(tables, fd / "day_night_by_year.png"),
        "nulls": fig_null_heatmap(tables["null_rate_by_year"], fd / "null_rate_heatmap.png"),
    }
    path = write_report(tables, figs, cfg)
    logger.info(f"describe done: {len(tables)} tables, {len(figs)} figures, report {path}")
    mark_stage(cfg, stage, outputs(cfg))
