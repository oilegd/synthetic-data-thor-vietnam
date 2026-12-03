"""Stage 5 - maps of target locations.

* **Interactive** (lonboard / deck.gl): ScatterplotLayer of valid targets coloured by weapon
  group (or campaign phase), with a year range slider (DataFilterExtension linked client-side,
  so it works in the standalone HTML). Large inputs are sampled per partition.
* **GeoParquet** (GeoArrow encoding) export of every valid point with key attributes,
  written partition by partition.
* **Static density rasters** (datashader, log-scaled) over a contextily basemap, for all
  years and for each campaign phase; aggregated partition by partition (bounded memory).
* **Comparison** of real vs synthetic densities side by side (used by ``thor fill``).
"""

from __future__ import annotations

import math
from pathlib import Path

import datashader as ds
import datashader.transfer_functions as tf
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xarray as xr
from loguru import logger

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.io import (
    list_partitions,
    mark_stage,
    progress,
    rel,
    scan_partition,
    stage_done,
    stratified_sample,
    write_json,
)

STAGE = "map"
# Three colour slots (validated for all-pairs CVD separation) + neutral grey.
WEAPON_GROUPS = {
    "GP_BOMB": "Bombs (general-purpose, guided)",
    "GUIDED_BOMB": "Bombs (general-purpose, guided)",
    "OTHER_BOMB": "Bombs (general-purpose, guided)",
    "CLUSTER": "Area munitions (cluster, incendiary, mines)",
    "INCENDIARY": "Area munitions (cluster, incendiary, mines)",
    "MINE": "Area munitions (cluster, incendiary, mines)",
    "ROCKET": "Rockets, missiles and guns",
    "MISSILE": "Rockets, missiles and guns",
    "GUN": "Rockets, missiles and guns",
}
GROUP_ORDER = [
    "Bombs (general-purpose, guided)",
    "Area munitions (cluster, incendiary, mines)",
    "Rockets, missiles and guns",
    "Other / unknown",
]
GROUP_COLORS = dict(zip(GROUP_ORDER, [*plotting.PALETTE[:3], plotting.OTHER], strict=True))
_SOURCE = "Source: USAF THOR (data.mil). Basemap tiles: Esri, HERE, Garmin, (c) OpenStreetMap contributors"
POINT_COLS = [
    "RECORD_ID",
    "MSNDATE",
    "campaign_phase",
    "WEAPONTYPECLASS",
    "TGTCOUNTRY",
    "TGTTYPE",
    "AIRCRAFT_ROOT",
    "MILSERVICE",
    "NUMWEAPONSDELIVERED",
]


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def weapon_group(col: str = "WEAPONTYPECLASS") -> pl.Expr:
    return (
        pl.col(col)
        .replace_strict(WEAPON_GROUPS, default="Other / unknown")
        .fill_null("Other / unknown")
        .alias("weapon_group")
    )


def lnglat_to_mercator(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.radians(lon) * 6378137.0
    y = np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * 6378137.0
    return x, y


# --------------------------------------------------------------------------- interactive (lonboard)
def lonboard_map(df: pl.DataFrame, cfg: Settings, path: Path, title: str) -> Path:
    import geopandas as gpd
    import ipywidgets as w
    from ipywidgets.embed import dependency_state, embed_minimal_html
    from lonboard import Map, ScatterplotLayer
    from lonboard.basemap import MaplibreBasemap
    from lonboard.layer_extension import DataFilterExtension

    ic = cfg.ingest
    df = df.with_columns(weapon_group(), pl.col("MSNDATE").dt.year().alias("_year"))
    if cfg.maps.color_by == "weapon_group":
        colors = np.array(
            [_hex_rgb(GROUP_COLORS[g]) for g in df["weapon_group"].to_list()], dtype=np.uint8
        )
        legend = [(g, GROUP_COLORS[g]) for g in GROUP_ORDER]
    else:  # ordinal phase -> sequential blue ramp
        ids = cfg.phases.ids
        ramp = (
            plotting.SEQ_BLUE[-len(ids) :]
            if len(ids) <= len(plotting.SEQ_BLUE)
            else plotting.SEQ_BLUE
        )
        pal = {p: ramp[min(i, len(ramp) - 1)] for i, p in enumerate(ids)}
        colors = np.array(
            [_hex_rgb(pal.get(p, plotting.OTHER)) for p in df["campaign_phase"].to_list()],
            dtype=np.uint8,
        )
        legend = [(cfg.phases.labels[p], pal[p]) for p in ids]
    gdf = gpd.GeoDataFrame(
        df.select(
            "RECORD_ID",
            "MSNDATE",
            "campaign_phase",
            "WEAPONTYPECLASS",
            "TGTCOUNTRY",
            "TGTTYPE",
            "AIRCRAFT_ROOT",
        )
        .with_columns(pl.col("MSNDATE").cast(pl.String))
        .to_pandas(),
        geometry=gpd.points_from_xy(df[ic.lon_column].to_numpy(), df[ic.lat_column].to_numpy()),
        crs="EPSG:4326",
    )
    years = df["_year"].to_numpy().astype(np.float32)
    y0, y1 = int(years.min()), int(years.max())
    layer = ScatterplotLayer.from_geopandas(
        gdf,
        get_fill_color=colors,
        radius_units="meters",
        get_radius=600,
        radius_min_pixels=0.6,
        radius_max_pixels=6,
        opacity=0.55,
        extensions=[DataFilterExtension(filter_size=1)],
        get_filter_value=years,
        filter_range=(y0, y1),
    )
    m = Map(layers=[layer], basemap=MaplibreBasemap(style=cfg.maps.web_basemap_style), height=760)
    slider = w.IntRangeSlider(
        value=(y0, y1),
        min=y0,
        max=y1,
        step=1,
        description="Years",
        continuous_update=True,
        layout=w.Layout(width="640px"),
    )
    w.jsdlink((slider, "value"), (layer, "filter_range"))
    chips = " ".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:14px"><span style="width:10px;height:10px;border-radius:50%;background:{c};display:inline-block;margin-right:5px"></span>{name}</span>'
        for name, c in legend
    )
    header = w.HTML(
        f'<div style="font-family:system-ui,Segoe UI,sans-serif;color:#191919"><div style="font-size:16px;font-weight:600">{title}</div>'
        f'<div style="font-size:12px;color:#666;margin:2px 0 6px">{len(df):,} target records (sampled per partition). Source: USAF THOR (data.mil). '
        f'Historical record, not suitable for UXO or safety decisions.</div><div style="font-size:12px;color:#191919">{chips}</div></div>'
    )
    box = w.VBox([header, slider, m])
    path.parent.mkdir(parents=True, exist_ok=True)
    embed_minimal_html(
        path,
        views=[box],
        title=title,
        drop_defaults=False,
        state=dependency_state([box], drop_defaults=False),
    )
    logger.info(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(df):,} points)")
    return path


# --------------------------------------------------------------------------- GeoParquet
def export_geoparquet(cfg: Settings, path: Path) -> dict[str, float]:
    """Write every valid point as GeoParquet 1.1 with native GeoArrow ``point`` encoding.

    The geometry column is a ``struct<x: double, y: double>`` (lon/lat, OGC:CRS84), written
    partition by partition with a single ParquetWriter; no full-table materialisation.
    """
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from thor_synth.io import scan_thor

    ic = cfg.ingest
    lat, lon = pl.col(ic.lat_column), pl.col(ic.lon_column)
    bb = (
        scan_thor(cfg)
        .filter(pl.col("is_valid_coord"))
        .select(
            lon.min().alias("x0"),
            lat.min().alias("y0"),
            lon.max().alias("x1"),
            lat.max().alias("y1"),
        )
        .collect()
        .row(0)
    )
    geo_meta = {
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "point",
                "geometry_types": ["Point"],
                "bbox": [float(v) for v in bb],
            }
        },
    }
    geom_type = pa.struct(
        [pa.field("x", pa.float64(), nullable=False), pa.field("y", pa.float64(), nullable=False)]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    n = 0
    parts = list_partitions(cfg.paths.thor_dir)
    with progress() as prog:
        task = prog.add_task("GeoParquet export", total=len(parts))
        for y, m, pdir in parts:
            prog.advance(task)
            df = (
                scan_partition(pdir, y, m)
                .filter(pl.col("is_valid_coord"))
                .select(*POINT_COLS, ic.lon_column, ic.lat_column)
                .collect()
            )
            if df.height == 0:
                continue
            geom = pa.StructArray.from_arrays(
                [pa.array(df[ic.lon_column].to_numpy()), pa.array(df[ic.lat_column].to_numpy())],
                fields=list(geom_type),
            )
            table = (
                df.drop(ic.lon_column, ic.lat_column)
                .to_arrow()
                .append_column(pa.field("geometry", geom_type), geom)
            )
            if writer is None:
                schema = table.schema.with_metadata({b"geo": json.dumps(geo_meta).encode()})
                writer = pq.ParquetWriter(path, schema, compression="zstd")
            writer.write_table(table.cast(schema))
            n += df.height
    if writer is not None:
        writer.close()
    logger.info(f"GeoParquet: {n:,} points -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return {"points": n, "size_mb": round(path.stat().st_size / 1e6, 1)}


# --------------------------------------------------------------------------- datashader
def _canvas(cfg: Settings) -> ds.Canvas:
    e = cfg.maps.extent
    x0, y0 = lnglat_to_mercator(np.array([e.lon_min]), np.array([e.lat_min]))
    x1, y1 = lnglat_to_mercator(np.array([e.lon_max]), np.array([e.lat_max]))
    return ds.Canvas(
        plot_width=cfg.maps.raster_width,
        plot_height=cfg.maps.raster_height,
        x_range=(float(x0[0]), float(x1[0])),
        y_range=(float(y0[0]), float(y1[0])),
    )


def density_aggregates(
    cfg: Settings, frames: list[tuple[str, pl.LazyFrame]] | None = None, by_phase: bool = True
) -> dict[str, xr.DataArray]:
    """Count rasters per key ('all' + every phase), accumulated partition by partition."""
    import pandas as pd

    ic = cfg.ingest
    cvs = _canvas(cfg)
    aggs: dict[str, xr.DataArray] = {}
    if frames is None:
        frames = [
            (f"{y}-{m:02d}", scan_partition(p, y, m))
            for y, m, p in list_partitions(cfg.paths.thor_dir)
        ]
    with progress() as prog:
        task = prog.add_task("density rasters", total=len(frames))
        for _, lf in frames:
            prog.advance(task)
            d = (
                lf.filter(pl.col("is_valid_coord"))
                .select(ic.lon_column, ic.lat_column, "campaign_phase")
                .collect()
            )
            if d.height == 0:
                continue
            x, y = lnglat_to_mercator(d[ic.lon_column].to_numpy(), d[ic.lat_column].to_numpy())
            pdf = pd.DataFrame({"x": x, "y": y})  # small (one partition, two float columns)
            keys = ["all"]
            phases = d["campaign_phase"].to_numpy()
            if by_phase:
                keys += sorted(set(phases.tolist()))
            for k in keys:
                sub = pdf if k == "all" else pdf[phases == k]
                if len(sub) == 0:
                    continue
                a = cvs.points(sub, "x", "y", agg=ds.count())
                aggs[k] = a if k not in aggs else aggs[k] + a
    return aggs


_basemap_cache: dict[tuple, tuple[np.ndarray, tuple] | None] = {}


def basemap(cfg: Settings) -> tuple[np.ndarray, tuple] | None:
    if cfg.maps.basemap == "none":
        return None
    e = cfg.maps.extent
    key = (e.lon_min, e.lat_min, e.lon_max, e.lat_max)
    if key not in _basemap_cache:
        try:
            import contextily as ctx

            provider = ctx.providers.flatten()[cfg.maps.tile_provider]
            img, ext = ctx.bounds2img(
                e.lon_min, e.lat_min, e.lon_max, e.lat_max, zoom=6, source=provider, ll=True
            )
            _basemap_cache[key] = (img, ext)
        except Exception as exc:  # offline or tile server down
            logger.warning(f"basemap unavailable ({exc.__class__.__name__}); rendering without it")
            _basemap_cache[key] = None
    return _basemap_cache[key]


def _shade(agg: xr.DataArray, span: tuple[float, float] | None = None) -> np.ndarray:
    img = tf.shade(agg.where(agg > 0), cmap=plotting.SEQ_BLUE, how="log", span=span, min_alpha=90)
    return np.asarray(img.to_pil())


def _draw(
    ax: plt.Axes,
    agg: xr.DataArray,
    cfg: Settings,
    title: str,
    span: tuple[float, float] | None = None,
) -> None:
    cvs = _canvas(cfg)
    x0, x1 = cvs.x_range
    y0, y1 = cvs.y_range
    bm = basemap(cfg)
    if bm is not None:
        img, ext = bm
        ax.imshow(img, extent=ext, interpolation="bilinear", zorder=0)
    ax.imshow(
        _shade(agg, span),
        extent=(x0, x1, y0, y1),
        origin="upper",
        zorder=1,
        interpolation="nearest",
    )
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10.5)


def _density_legend(fig: plt.Figure, span: tuple[float, float]) -> None:
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    # keep the colour bar, its label and the source line (y=0.005) apart on short figures
    fig.subplots_adjust(bottom=max(fig.subplotpars.bottom, 0.16))
    cax = fig.add_axes((0.25, 0.085, 0.5, 0.015))
    sm = plt.cm.ScalarMappable(
        norm=LogNorm(vmin=max(1, span[0]), vmax=max(2, span[1])),
        cmap=LinearSegmentedColormap.from_list("b", plotting.SEQ_BLUE),
    )
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("records per pixel (log scale)", fontsize=8)
    cb.outline.set_visible(False)


def density_figures(aggs: dict[str, xr.DataArray], cfg: Settings) -> dict[str, Path]:
    fd = cfg.paths.figures_dir
    out: dict[str, Path] = {}
    span = (1.0, float(max(a.max() for a in aggs.values())))
    fig, ax = plt.subplots(figsize=(7.5, 9))
    _draw(ax, aggs["all"], cfg, f"All years: {int(aggs['all'].sum()):,} target records", span)
    _density_legend(fig, span)
    out["all"] = plotting.finish(fig, fd / "density_all_years.png", source=_SOURCE)
    phases = [p for p in cfg.phases.phases if p.id in aggs]
    for p in phases:
        fig, ax = plt.subplots(figsize=(7.5, 9))
        _draw(
            ax,
            aggs[p.id],
            cfg,
            f"{p.label} ({p.start:%b %Y} - {p.end:%b %Y}): {int(aggs[p.id].sum()):,} records",
            span,
        )
        _density_legend(fig, span)
        out[p.id] = plotting.finish(fig, fd / f"density_phase_{p.id}.png", source=_SOURCE)
    # small multiples
    n = len(phases)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 5.0 * rows), squeeze=False)
    for ax, p in zip(axes.flat, phases, strict=False):
        _draw(ax, aggs[p.id], cfg, f"{p.label}\n{int(aggs[p.id].sum()):,} records", span)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(
        "Where targets were recorded, by campaign phase (shared log colour scale)",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="semibold",
        color=plotting.INK,
    )
    _density_legend(fig, span)
    out["phases"] = plotting.finish(fig, fd / "density_by_phase.png", source=_SOURCE)
    return out


def comparison_map(
    cfg: Settings,
    real: pl.LazyFrame,
    synth: pl.LazyFrame,
    path: Path,
    labels: tuple[str, str] = ("Real (holdout-free sample)", "Synthetic (MOSTLY AI)"),
) -> Path | None:
    """Side-by-side density maps; None (and a warning) if a side has no valid coordinates."""
    a = density_aggregates(cfg, [("real", real)], by_phase=False).get("all")
    b = density_aggregates(cfg, [("synthetic", synth)], by_phase=False).get("all")
    if a is None or b is None:
        logger.warning(f"comparison map {path.name} skipped: a side has no valid coordinates")
        return None
    # normalise to shares so different sample sizes are comparable
    a_n, b_n = a / float(a.sum()) * 1e6, b / float(b.sum()) * 1e6
    span = (1.0, float(max(a_n.max(), b_n.max())))
    fig, axes = plt.subplots(1, 2, figsize=(12, 8))
    _draw(axes[0], a_n, cfg, f"{labels[0]}: {int(a.sum()):,} points", span)
    _draw(axes[1], b_n, cfg, f"{labels[1]}: {int(b.sum()):,} points", span)
    fig.suptitle(
        "Target density, real vs synthetic (per-million share, shared log scale)",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="semibold",
        color=plotting.INK,
    )
    _density_legend(fig, span)
    return plotting.finish(fig, path, source=_SOURCE)


# --------------------------------------------------------------------------- driver
def outputs(cfg: Settings) -> list[Path]:
    return [
        cfg.paths.maps_dir / "targets_all_years.html",
        cfg.paths.figures_dir / "density_all_years.png",
        cfg.paths.processed_dir / "geo" / "thor_targets.parquet",
    ]


def run(cfg: Settings, force: bool = False) -> None:
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return
    ic = cfg.ingest
    cols = [*POINT_COLS, ic.lat_column, ic.lon_column]
    valid = pl.col("is_valid_coord")
    sample = stratified_sample(
        cfg, cfg.maps.lonboard_max_points, columns=cols, where=valid, seed=cfg.seed + 11
    )
    maps = {
        "all": lonboard_map(
            sample,
            cfg,
            cfg.paths.maps_dir / "targets_all_years.html",
            "THOR target records, 1965-1975",
        )
    }
    for p in cfg.phases.phases:
        ph = stratified_sample(
            cfg,
            cfg.maps.per_phase_max_points,
            columns=cols,
            where=valid & (pl.col("campaign_phase") == p.id),
            seed=cfg.seed + 13,
        )
        if ph.height:
            maps[p.id] = lonboard_map(
                ph,
                cfg,
                cfg.paths.maps_dir / f"targets_{p.id}.html",
                f"THOR target records: {p.label}",
            )
    geo = export_geoparquet(cfg, cfg.paths.processed_dir / "geo" / "thor_targets.parquet")
    aggs = density_aggregates(cfg)
    figs = density_figures(aggs, cfg)
    synth_path = cfg.paths.synth_dir / "synthetic.parquet"
    if synth_path.exists():
        from thor_synth.synth import synthetic_as_processed

        cmp = comparison_map(
            cfg,
            pl.scan_parquet(cfg.paths.synth_dir / "train.parquet"),
            synthetic_as_processed(cfg),
            cfg.paths.figures_dir / "density_real_vs_synthetic.png",
        )
        if cmp is not None:
            figs["compare"] = cmp
    write_json(
        {
            "maps": {k: str(v) for k, v in maps.items()},
            "geoparquet": geo,
            "lonboard_points": sample.height,
        },
        cfg.paths.tables_dir / "maps_summary.json",
    )
    _write_report(cfg, maps, figs, geo)
    mark_stage(cfg, STAGE, ["maps"])
    logger.info(f"map done: {len(maps)} interactive maps, {len(figs)} static images")


def _write_report(
    cfg: Settings, maps: dict[str, Path], figs: dict[str, Path], geo: dict[str, float]
) -> None:
    rep = cfg.paths.reports_dir
    lines = [
        "# Maps",
        "",
        "Interactive (open in a browser; deck.gl via lonboard, year slider at the top):",
        "",
        *[f"* [`{rel(p, rep)}`]({rel(p, rep)})" for p in maps.values()],
        "",
        f"GeoParquet (GeoArrow encoding) with every valid target point: `{rel(cfg.paths.processed_dir / 'geo' / 'thor_targets.parquet', rep)}` "
        f"({geo['points']:,} points, {geo['size_mb']} MB).",
        "",
        f"![all]({rel(figs['all'], rep)})",
        "",
        f"![phases]({rel(figs['phases'], rep)})",
        "",
    ]
    if "compare" in figs:
        lines += [f"![compare]({rel(figs['compare'], rep)})", ""]
    (rep / "maps.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
