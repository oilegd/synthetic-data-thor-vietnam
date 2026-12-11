"""Static web map: H3 hexagon vector tiles in one PMTiles file and a MapLibre page.

``thor site`` builds ``reports/site/``:

* ``thor_hex.pmtiles``: records per H3 hexagon as Mapbox vector tiles, one H3 resolution per
  zoom (``site.zoom_resolutions``), packed into a single PMTiles v3 archive. Each feature
  carries the H3 index, the cell area, the records of every campaign phase and the total
  records and tonnage. Copies flagged by ``thor quality`` (``site.drop_duplicates_rule``)
  are dropped first.
* ``index.html``: one page that draws the tiles with MapLibre GL and the PMTiles protocol
  (both loaded from unpkg), with a phase selector, a legend and a hover read-out.

There is no tile server: any static host that honours HTTP range requests can serve the two
files (GitHub Pages, S3, ...). Browsers do not allow range requests on ``file://``, so
``thor site --serve`` starts a small range-capable server on 127.0.0.1 for local viewing.
Nothing is uploaded anywhere by this stage.

Historical analysis only: the map shows where records place targets, not where ordnance
lies today. It must not be used for UXO clearance or any targeting or safety decision.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import html
import io
import json
import math
import os
import re
import time
import urllib.request
from collections import defaultdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import polars_h3 as plh3
from loguru import logger

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.describe import tonnage_expr
from thor_synth.geo import MERCATOR_RADIUS_M, mercator
from thor_synth.io import mark_stage, stage_done, write_json

STAGE = "site"
LAYER = "hex"
HALF = math.pi * MERCATOR_RADIUS_M  # half the width of the web-mercator world, metres
EXTENT = 4096
PMTILES = "thor_hex.pmtiles"
LEGEND_QUANTILES = (0.25, 0.5, 0.75, 0.9, 0.97, 0.995)  # 7 classes, one per SEQ_BLUE step


# --------------------------------------------------------------------------- geometry
def tile_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Web-mercator bounds (minx, miny, maxx, maxy) of tile z/x/y (y counted from the north)."""
    size = 2 * HALF / 2**z
    minx = -HALF + x * size
    maxy = HALF - y * size
    return minx, maxy - size, minx + size, maxy


def tile_range(z: int, xs: np.ndarray, ys: np.ndarray) -> tuple[range, range]:
    """Tiles touched by the bounding box of the mercator points ``xs``, ``ys``."""
    n = 2**z
    size = 2 * HALF / n

    def clamp(v: float) -> int:
        return min(n - 1, max(0, math.floor(v)))

    tx = range(clamp((xs.min() + HALF) / size), clamp((xs.max() + HALF) / size) + 1)
    ty = range(clamp((HALF - ys.max()) / size), clamp((HALF - ys.min()) / size) + 1)
    return tx, ty


# --------------------------------------------------------------------------- data
def hex_tables(cfg: Settings) -> tuple[dict[int, pl.DataFrame], dict[str, Any]]:
    """Per H3 resolution: one row per cell with records per phase, totals, area and outline."""
    from thor_synth.panel import valid_records

    ic, sc = cfg.ingest, cfg.site
    resolutions = sorted(set(sc.zoom_resolutions.values()))
    finest = resolutions[-1]
    lf, info = valid_records(cfg, sc.drop_duplicates_rule)
    base = (
        lf.select(
            plh3.latlng_to_cell(ic.lat_column, ic.lon_column, finest).alias("c"),
            pl.col("campaign_phase"),
            tonnage_expr(cfg),
        )
        .group_by("c", "campaign_phase")
        .agg(pl.len().alias("records"), pl.col("tons").sum())
        .collect(engine="streaming")
    )
    info["records"] = int(base["records"].sum()) if base.height else 0
    phases = [p.id for p in cfg.phases.phases]
    out: dict[int, pl.DataFrame] = {}
    for r in resolutions:
        t = base
        if r != finest:
            t = (
                base.with_columns(plh3.cell_to_parent("c", r).alias("c"))
                .group_by("c", "campaign_phase")
                .agg(pl.col("records").sum(), pl.col("tons").sum())
            )
        totals = t.group_by("c").agg(
            pl.col("records").sum().alias("r"),
            pl.col("tons").sum().round(0).cast(pl.Int64).alias("t"),
        )
        per_phase = [
            t.filter(pl.col("campaign_phase") == pid).select("c", pl.col("records").alias(f"p{i}"))
            for i, pid in enumerate(phases)
        ]
        df = totals
        for pp in per_phase:
            df = df.join(pp, on="c", how="left")
        df = (
            df.with_columns(pl.col(f"p{i}").fill_null(0) for i in range(len(phases)))
            .with_columns(
                plh3.int_to_str("c").alias("h"),
                plh3.cell_area("c", "km^2").round(1).alias("a"),
                plh3.cell_to_boundary("c").alias("boundary"),
            )
            .sort("c")
        )
        out[r] = df
    return out, info


def density(df: pl.DataFrame, col: str = "r") -> np.ndarray:
    """Records per 100 km2 (the map's colour variable)."""
    return (df[col] / df["a"] * 100).to_numpy()


def legend_breaks(values: np.ndarray) -> list[float]:
    """Strictly increasing class breaks at fixed quantiles of the positive values."""
    v = values[values > 0]
    if v.size == 0:
        return [1.0]
    qs = np.quantile(v, LEGEND_QUANTILES)
    out: list[float] = []
    for q in qs:
        q = float(f"{q:.2g}")  # readable legend numbers
        if not out or q > out[-1]:
            out.append(q)
    return out


def month_span(start: dt.date, end: dt.date) -> str:
    """'Mar 1965 to Oct 1968', or a single month when both fall in it."""
    a, b = f"{start:%b %Y}", f"{end:%b %Y}"
    return a if a == b else f"{a} to {b}"


# --------------------------------------------------------------------------- tiles
def encode_zoom(df: pl.DataFrame, z: int, props: list[str]) -> dict[tuple[int, int], bytes]:
    """Gzipped MVT tiles of one zoom: every hexagon goes into each tile its box touches."""
    import mapbox_vector_tile
    import shapely

    polys, by_tile = [], defaultdict(list)
    for i, ring in enumerate(df["boundary"].to_list()):
        a = np.asarray(ring, dtype=float)
        xs, ys = mercator(a[:, 0], a[:, 1])
        polys.append(shapely.Polygon(np.column_stack([xs, ys])))
        tx, ty = tile_range(z, xs, ys)
        for x in tx:
            for y in ty:
                by_tile[(x, y)].append(i)
    rows = df.select(props).to_dicts()
    out = {}
    for (x, y), idx in by_tile.items():
        data = mapbox_vector_tile.encode(
            [
                {
                    "name": LAYER,
                    "features": [{"geometry": polys[i], "properties": rows[i]} for i in idx],
                }
            ],
            default_options={"quantize_bounds": tile_bounds(z, x, y), "extents": EXTENT},
        )
        out[(x, y)] = gzip.compress(data, mtime=0)
    return out


def write_pmtiles(
    path: Path, tiles: dict[tuple[int, int, int], bytes], bounds: dict[str, float], metadata: dict
) -> Path:
    from pmtiles.tile import Compression, TileType, zxy_to_tileid
    from pmtiles.writer import write

    path.parent.mkdir(parents=True, exist_ok=True)
    zooms = sorted({z for z, _, _ in tiles})
    header = {
        "tile_type": TileType.MVT,
        "tile_compression": Compression.GZIP,
        "min_lon_e7": int(bounds["lon_min"] * 1e7),
        "min_lat_e7": int(bounds["lat_min"] * 1e7),
        "max_lon_e7": int(bounds["lon_max"] * 1e7),
        "max_lat_e7": int(bounds["lat_max"] * 1e7),
        "center_zoom": min(max(zooms[0], 5), zooms[-1]),
        "center_lon_e7": int((bounds["lon_min"] + bounds["lon_max"]) / 2 * 1e7),
        "center_lat_e7": int((bounds["lat_min"] + bounds["lat_max"]) / 2 * 1e7),
    }
    tmp = path.with_suffix(".part")
    with write(tmp) as w:
        for tid, data in sorted((zxy_to_tileid(z, x, y), d) for (z, x, y), d in tiles.items()):
            w.write_tile(tid, data)
        w.finalize(header, metadata)
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- page
PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
__LIBRARIES__
<style>
  :root { --ink: #191919; --ink2: #5f5f5f; --rule: #e7e7e7; --surface: #ffffff; }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; font: 14px/1.4 "Segoe UI", Arial, Helvetica, sans-serif;
               color: var(--ink); background: var(--surface); }
  body { display: grid; grid-template-rows: auto 1fr auto; }
  header { padding: 12px 16px 10px; border-bottom: 1px solid var(--rule); }
  h1 { font-size: 18px; margin: 0 0 2px; font-weight: 600; }
  header p { margin: 0 0 8px; color: var(--ink2); }
  label { color: var(--ink2); }
  select { font: inherit; padding: 3px 6px; margin-left: 6px; }
  #wrap { position: relative; min-height: 360px; }
  #map { position: absolute; inset: 0; }
  #legend { position: absolute; left: 12px; bottom: 28px; background: rgba(255,255,255,.94);
            padding: 8px 10px; border: 1px solid var(--rule); border-radius: 4px; font-size: 12px; }
  #legend b { display: block; font-weight: 600; margin-bottom: 4px; }
  .row { display: flex; align-items: center; gap: 6px; line-height: 18px; }
  .sw { width: 18px; height: 12px; border-radius: 2px; }
  #tip { position: absolute; pointer-events: none; background: #fff; border: 1px solid var(--rule);
         border-radius: 4px; padding: 6px 8px; font-size: 12px; box-shadow: 0 1px 4px rgba(0,0,0,.12); }
  #tip b { font-weight: 600; }
  footer { padding: 8px 16px; border-top: 1px solid var(--rule); font-size: 12px; color: var(--ink2); }
  footer strong { color: var(--ink); }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <p>__SUBTITLE__</p>
  <label>Campaign phase<select id="phase"></select></label>
</header>
<div id="wrap"><div id="map"></div><div id="legend"></div><div id="tip" hidden></div></div>
<footer><strong>Not for operational use.</strong> __DISCLAIMER__</footer>
<script>
const CFG = __CONFIG__;
const fmt = (v, d = 0) => Number(v).toLocaleString("en-US", {maximumFractionDigits: d});
const value = (prop) => ["*", 100, ["/", ["get", prop], ["get", "a"]]];
function colour(prop) {
  const e = ["step", value(prop), CFG.colors[0]];
  CFG.breaks.forEach((b, i) => e.push(b, CFG.colors[i + 1]));
  return e;
}
function legend() {
  const n = CFG.breaks.length, rows = [];
  for (let i = n; i >= 0; i--) {
    const lo = i === 0 ? null : CFG.breaks[i - 1], hi = i === n ? null : CFG.breaks[i];
    const text = lo === null ? "under " + fmt(hi, 2) : hi === null ? fmt(lo, 2) + " or more" : fmt(lo, 2) + " to " + fmt(hi, 2);
    rows.push('<div class="row"><span class="sw" style="background:' + CFG.colors[i] + '"></span>' + text + "</div>");
  }
  document.getElementById("legend").innerHTML = "<b>Records per 100 km\\u00b2</b>" + rows.join("");
}
const select = document.getElementById("phase");
CFG.layers.forEach((l) => { const o = document.createElement("option"); o.value = l.prop; o.textContent = l.label; select.appendChild(o); });
legend();
const protocol = new pmtiles.Protocol();
maplibregl.addProtocol("pmtiles", protocol.tile);
const map = new maplibregl.Map({container: "map", style: CFG.basemap, center: CFG.center,
  zoom: CFG.zoom, minZoom: CFG.minzoom, maxZoom: CFG.maxzoom + 3, attributionControl: {compact: true}});
map.addControl(new maplibregl.NavigationControl({showCompass: false}), "top-right");
map.on("load", () => {
  map.addSource("thor", {type: "vector", url: "pmtiles://" + new URL(CFG.file, location.href).href,
    attribution: CFG.attribution});
  map.addLayer({id: "hex", type: "fill", source: "thor", "source-layer": CFG.layer,
    filter: [">", ["get", select.value], 0],
    paint: {"fill-color": colour(select.value), "fill-opacity": 0.82, "fill-outline-color": "rgba(255,255,255,0.7)"}});
  map.addLayer({id: "hex-hover", type: "line", source: "thor", "source-layer": CFG.layer,
    filter: ["==", ["get", "h"], ""], paint: {"line-color": "#191919", "line-width": 2}});
});
const tip = document.getElementById("tip");
const unhover = () => { map.setFilter("hex-hover", ["==", ["get", "h"], ""]); map.getCanvas().style.cursor = ""; tip.hidden = true; };
select.addEventListener("change", () => {
  map.setFilter("hex", [">", ["get", select.value], 0]);
  map.setPaintProperty("hex", "fill-color", colour(select.value));
  unhover();
});
map.on("mousemove", "hex", (e) => {
  const f = e.features[0], p = f.properties, layer = CFG.layers.find((l) => l.prop === select.value);
  map.setFilter("hex-hover", ["==", ["get", "h"], p.h]);
  map.getCanvas().style.cursor = "pointer";
  tip.innerHTML = "<b>" + layer.label + ": " + fmt(p[select.value]) + " records</b><br>" +
    fmt(p[select.value] / p.a * 100, 1) + " per 100 km\\u00b2<br>" +
    (select.value === "r" ? "" : "All phases: " + fmt(p.r) + " records, ") + fmt(p.t) + " short tons<br>" +
    '<span style="color:#5f5f5f">H3 ' + p.h + ", " + fmt(p.a) + " km\\u00b2</span>";
  tip.style.left = (e.point.x + 14) + "px"; tip.style.top = (e.point.y + 14) + "px"; tip.hidden = false;
});
map.on("mouseleave", "hex", unhover);
</script>
</body>
</html>
"""

DISCLAIMER = (
    "Hexagons count records in the USAF Theater History of Operations (THOR) data "
    "(data.mil), a historical record with known errors and gaps. The map shows where records "
    "place targets, not where ordnance lies today. It must not be used for "
    "unexploded-ordnance (UXO) clearance or any targeting or safety decision."
)


# file in <site>/vendor -> where it comes from ({m}: MapLibre GL JS version, {p}: PMTiles version)
VENDOR_DIR = "vendor"
LIBRARIES = {
    "maplibre-gl.css": "https://unpkg.com/maplibre-gl@{m}/dist/maplibre-gl.css",
    "maplibre-gl.js": "https://unpkg.com/maplibre-gl@{m}/dist/maplibre-gl.js",
    "pmtiles.js": "https://unpkg.com/pmtiles@{p}/dist/pmtiles.js",
}
LICENCES = {  # both are BSD-3-Clause: the licence text travels with the copy
    "maplibre-gl.LICENSE.txt": "https://unpkg.com/maplibre-gl@{m}/LICENSE.txt",
    "pmtiles.LICENSE.txt": "https://raw.githubusercontent.com/protomaps/PMTiles/main/LICENSE",
}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def vendor_libraries(cfg: Settings, d: Path) -> dict[str, str] | None:
    """Write the map libraries next to the page, so that it loads no code from a CDN.

    Each file is downloaded once per version to ``paths.external_dir`` and copied to
    ``<site>/vendor`` with its licence. Returns {file: SHA-256}, or None when ``site.vendor``
    is off or a file cannot be had: the page then loads the same versions from unpkg.
    """
    sc = cfg.site
    if not sc.vendor:
        return None
    versions = {"m": sc.maplibre_version, "p": sc.pmtiles_js_version}
    cache = cfg.paths.external_dir / "site_vendor" / "maplibre-{m}_pmtiles-{p}".format(**versions)
    try:
        for name, url in {**LIBRARIES, **LICENCES}.items():
            if not (cache / name).exists():
                data = fetch(url.format(**versions))
                cache.mkdir(parents=True, exist_ok=True)
                (cache / name).write_bytes(data)
    except OSError as e:  # URLError and timeouts included
        logger.warning(
            f"site: could not fetch the map libraries ({type(e).__name__}: {e}); "
            "the page will load them from unpkg"
        )
        return None
    out = d / VENDOR_DIR
    out.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name in (*LIBRARIES, *LICENCES):
        data = (cache / name).read_bytes()
        (out / name).write_bytes(data)
        digests[name] = hashlib.sha256(data).hexdigest()
    return digests


def library_tags(cfg: Settings, vendored: bool) -> str:
    sc = cfg.site
    if vendored:
        urls = {name: f"{VENDOR_DIR}/{name}" for name in LIBRARIES}
    else:
        urls = {
            name: url.format(m=sc.maplibre_version, p=sc.pmtiles_js_version)
            for name, url in LIBRARIES.items()
        }
    return "\n".join(
        f'<link rel="stylesheet" href="{html.escape(u)}">'
        if name.endswith(".css")
        else f'<script src="{html.escape(u)}"></script>'
        for name, u in urls.items()
    )


def write_page(
    cfg: Settings, path: Path, config: dict[str, Any], subtitle: str, vendored: bool = False
) -> Path:
    sc = cfg.site
    page = (
        PAGE.replace("__TITLE__", html.escape(sc.title))
        .replace("__SUBTITLE__", html.escape(subtitle))
        .replace("__DISCLAIMER__", html.escape(DISCLAIMER))
        .replace("__LIBRARIES__", library_tags(cfg, vendored))
        .replace("__CONFIG__", json.dumps(config).replace("</", "<\\/"))
    )
    path.write_text(page, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- driver
def site_dir(cfg: Settings) -> Path:
    return cfg.paths.reports_dir / "site"


def outputs(cfg: Settings) -> list[Path]:
    return [site_dir(cfg) / "index.html", site_dir(cfg) / PMTILES]


def run(cfg: Settings, force: bool = False) -> dict[str, Any] | None:
    sc = cfg.site
    if not sc.enabled:
        logger.info("site disabled in the config")
        return None
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return None
    t0 = time.perf_counter()
    tables, info = hex_tables(cfg)
    if info["records"] == 0:
        raise RuntimeError("no records with valid coordinates to map")
    phases = cfg.phases.phases
    props = ["h", "a", "r", "t", *[f"p{i}" for i in range(len(phases))]]
    tiles: dict[tuple[int, int, int], bytes] = {}
    per_zoom = []
    for z, r in sorted(sc.zoom_resolutions.items()):
        enc = encode_zoom(tables[r], z, props)
        tiles.update({(z, x, y): d for (x, y), d in enc.items()})
        size = sum(len(d) for d in enc.values())
        per_zoom.append(
            {
                "zoom": z,
                "h3_resolution": r,
                "cells": tables[r].height,
                "tiles": len(enc),
                "bytes": size,
            }
        )
        logger.info(
            f"site: zoom {z} (H3 r{r}): {tables[r].height:,} cells in {len(enc):,} tiles, {size / 1e6:.1f} MB"
        )
    finest = max(sc.zoom_resolutions.values())
    breaks = legend_breaks(density(tables[finest]))
    colors = plotting.SEQ_BLUE[: len(breaks) + 1]
    bb = cfg.maps.extent
    bounds = {
        "lat_min": bb.lat_min,
        "lat_max": bb.lat_max,
        "lon_min": bb.lon_min,
        "lon_max": bb.lon_max,
    }
    layers = [{"prop": "r", "label": "All phases"}] + [
        {"prop": f"p{i}", "label": f"{p.label} ({month_span(p.start, p.end)})"}
        for i, p in enumerate(phases)
    ]
    metadata = {
        "name": sc.title,
        "description": "Records per H3 hexagon from the USAF THOR Vietnam data (thor-vietnam-synth).",
        "attribution": "USAF THOR (data.mil)",
        "vector_layers": [
            {
                "id": LAYER,
                "minzoom": min(sc.zoom_resolutions),
                "maxzoom": max(sc.zoom_resolutions),
                "fields": {
                    "h": "String",
                    "a": "Number",
                    "r": "Number",
                    "t": "Number",
                    **{f"p{i}": "Number" for i in range(len(phases))},
                },
            }
        ],
        "thor": {
            "layers": layers,
            "zoom_resolutions": {str(k): v for k, v in sc.zoom_resolutions.items()},
        },
    }
    d = site_dir(cfg)
    write_pmtiles(d / PMTILES, tiles, bounds, metadata)
    config = {
        "file": PMTILES,
        "layer": LAYER,
        "layers": layers,
        "breaks": breaks,
        "colors": colors,
        "basemap": cfg.maps.web_basemap_style,
        "center": [(bb.lon_min + bb.lon_max) / 2, (bb.lat_min + bb.lat_max) / 2],
        "zoom": 5,
        "minzoom": min(sc.zoom_resolutions),
        "maxzoom": max(sc.zoom_resolutions),
        "attribution": "Data: USAF THOR (data.mil)",
    }
    dup = (
        f", {info['duplicates_dropped']:,} duplicate copies dropped"
        if info.get("duplicates_rule")
        else ""
    )
    subtitle = (
        f"{info['records']:,} records with valid target coordinates{dup}. Hexagons get finer as you zoom in "
        f"(H3 resolution {min(sc.zoom_resolutions.values())} to {finest}). Hover a hexagon for its numbers."
    )
    digests = vendor_libraries(cfg, d)
    write_page(cfg, d / "index.html", config, subtitle, vendored=digests is not None)
    summary = {
        "libraries": {
            "maplibre-gl": sc.maplibre_version,
            "pmtiles": sc.pmtiles_js_version,
            "served_from": VENDOR_DIR if digests else "unpkg.com",
            "sha256": digests or {},
        },
        "records": info["records"],
        "duplicates_rule": info.get("duplicates_rule"),
        "duplicates_dropped": info.get("duplicates_dropped", 0),
        "zooms": per_zoom,
        "pmtiles_bytes": (d / PMTILES).stat().st_size,
        "legend_breaks_per_100km2": breaks,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    write_json(summary, cfg.paths.tables_dir / "site_summary.json")
    zmax = max(sc.zoom_resolutions)
    summary["tiles_at_max_zoom"] = [{"x": x, "y": y} for z, x, y in sorted(tiles) if z == zmax]
    mark_stage(cfg, STAGE, outputs(cfg))
    logger.info(
        f"site: {d / PMTILES} ({summary['pmtiles_bytes'] / 1e6:.1f} MB) and index.html in {summary['seconds']:.0f}s. "
        "View it with `thor site --serve`."
    )
    return summary


# --------------------------------------------------------------------------- local server
class RangeRequestHandler(SimpleHTTPRequestHandler):
    """Static files with HTTP byte ranges (PMTiles reads the archive in pieces)."""

    def send_head(self):  # type: ignore[override]
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or os.path.isdir(path):
            return super().send_head()
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        try:
            f = open(path, "rb")  # noqa: SIM115 - closed below or by the caller via BytesIO
        except OSError:
            self.send_error(404, "File not found")
            return None
        with f:
            size = os.fstat(f.fileno()).st_size
            if not m or m.groups() == ("", ""):
                self.send_error(416, "Bad range")
                return None
            first, last = m.groups()
            if first == "":
                start, end = max(0, size - int(last)), size - 1
            else:
                start, end = int(first), min(int(last) if last else size - 1, size - 1)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return None
            f.seek(start)
            body = f.read(end - start + 1)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        return io.BytesIO(body)

    def end_headers(self) -> None:
        if not self.headers.get("Range"):
            self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # quiet console
        logger.debug(format % args)


def make_server(directory: Path, port: int) -> ThreadingHTTPServer:
    handler = partial(RangeRequestHandler, directory=str(directory))
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def serve(cfg: Settings) -> None:
    d = site_dir(cfg)
    if not (d / "index.html").exists():
        raise FileNotFoundError(f"{d / 'index.html'} not found: run `thor site` first")
    server = make_server(d, cfg.site.port)
    logger.info(f"serving {d} at http://127.0.0.1:{server.server_port}/ (Ctrl+C stops)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
