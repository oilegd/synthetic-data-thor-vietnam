"""Geometry shared by the stages: distances, web-mercator, and the country a point falls in.

One great-circle distance (numpy and Polars forms, same Earth radius), one web-mercator
projection, the rasterised country masks that answer "is this coordinate in the country
the record states?" for `thor quality` and for anything that generates coordinates, and the
accuracy a recorded coordinate can have given the format it was written in.
"""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from loguru import logger

from thor_synth.config import Settings

EARTH_RADIUS_KM = 6371.0088  # mean Earth radius (IUGG)
MERCATOR_RADIUS_M = 6378137.0  # WGS84 semi-major axis, the web-mercator sphere
MERCATOR_MAX_LAT = 85.05112878  # latitude at which the web-mercator world is square
OUTCOMES = ("consistent", "at_sea", "other_country", "wrong_side")

Masks = tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]


# --------------------------------------------------------------------------- distance
def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    """Great-circle distance in km between points given in degrees (NaN in, NaN out)."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def haversine_km_expr(lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr) -> pl.Expr:
    """`haversine_km` as a Polars expression (null in, null out)."""
    r = math.pi / 180
    a = ((lat2 - lat1) * r / 2).sin() ** 2 + (lat1 * r).cos() * (lat2 * r).cos() * (
        (lon2 - lon1) * r / 2
    ).sin() ** 2
    return 2 * EARTH_RADIUS_KM * a.clip(0, 1).sqrt().arcsin()


# --------------------------------------------------------------------------- projection
KM_PER_DEGREE = math.pi / 180 * EARTH_RADIUS_KM


def offset_km_expr(
    lat0: pl.Expr, lon0: pl.Expr, lat: pl.Expr, lon: pl.Expr
) -> tuple[pl.Expr, pl.Expr]:
    """How far (north, east) in km the point lies from the origin (lat0, lon0).

    A flat-earth step, exact enough for the few km between the records of one mission; the
    inverse is :func:`from_offset_km_expr`.
    """
    north = (lat - lat0) * KM_PER_DEGREE
    east = (lon - lon0) * KM_PER_DEGREE * lat0.radians().cos()
    return north, east


def from_offset_km_expr(
    lat0: pl.Expr, lon0: pl.Expr, north: pl.Expr, east: pl.Expr
) -> tuple[pl.Expr, pl.Expr]:
    """The point (lat, lon) that lies ``north`` and ``east`` km from the origin."""
    lat = lat0 + north / KM_PER_DEGREE
    lon = lon0 + east / (KM_PER_DEGREE * lat0.radians().cos())
    return lat, lon


def mercator(lat: Any, lon: Any) -> tuple[np.ndarray, np.ndarray]:
    """Web-mercator x, y in metres; latitude is clipped to the projection's limits."""
    lat = np.clip(np.asarray(lat, dtype=float), -MERCATOR_MAX_LAT, MERCATOR_MAX_LAT)
    x = np.radians(np.asarray(lon, dtype=float)) * MERCATOR_RADIUS_M
    y = np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * MERCATOR_RADIUS_M
    return x, y


# --------------------------------------------------------------------------- precision
ORIG_COORDS_COL = "TGTORIGCOORDS"  # the coordinate as recorded, e.g. 144110N1073207E
ORIG_FORMAT_COL = "TGTORIGCOORDSFORMAT"  # the format it is written in, e.g. DDMMSSN DDDMMSSE
PRECISION_COL = "coord_precision_m"  # added to the released files


@dataclass(frozen=True)
class CoordFormat:
    """One value of TGTORIGCOORDSFORMAT and the accuracy it allows.

    ``precision_m`` is the "limit of geolocation accuracy" of Table 1 in the THOR draft data
    dictionary (2016). ``zeros`` is what both components of a coordinate end in when it was
    really written in the next coarser format (``coarser_m``): "00" for seconds or minutes,
    "0" for a decimal or a grid digit.
    """

    name: str
    precision_m: float
    kind: Literal["latlon", "mgrs"]
    zeros: str
    coarser_m: float

    @property
    def chance(self) -> float:
        """How often both components end in ``zeros`` by accident."""
        return (1 / 60 if self.zeros == "00" else 1 / 10) ** 2


COORD_FORMATS: tuple[CoordFormat, ...] = (
    CoordFormat("DDMMN DDDMME", 1868.0, "latlon", "00", 112080.0),
    CoordFormat("DDMMSSN DDDMMSSE", 31.133, "latlon", "00", 1868.0),
    CoordFormat("DD.DDDN DDD.DDDE", 112.0, "latlon", "0", 1120.8),
    CoordFormat("DD.DDDDN DDD.DDDDE", 11.2, "latlon", "0", 112.0),
    CoordFormat("##ABC1122", 1000.0, "mgrs", "0", 10000.0),
    CoordFormat("##ABC111222", 100.0, "mgrs", "0", 1000.0),
    CoordFormat("##ABC11112222", 10.0, "mgrs", "0", 100.0),
)


def coord_precision_expr(fmt: pl.Expr) -> pl.Expr:
    """Metres of accuracy the recorded coordinate format allows (null: format not listed)."""
    table = {f.name: f.precision_m for f in COORD_FORMATS}
    return fmt.replace_strict(table, default=None, return_dtype=pl.Float32)


def coord_coarser_expr(orig: pl.Expr, fmt: pl.Expr) -> pl.Expr:
    """True where a coordinate is written one step coarser than its format allows.

    Both components end in zeros: 174000N1054600E is given to the minute although the format
    holds seconds, 49PCN09006700 to the kilometre although the grid reference holds 10 m.
    Null where the format is not listed or the string does not have its shape.
    """
    lat = orig.str.extract(r"^(\d+)[NS]", 1)
    lon = orig.str.extract(r"[NS](\d+)[EW]$", 1)
    grid = orig.str.extract(r"^\d{1,2}[A-Z]{3}(\d+)$", 1)  # easting then northing, same length
    east = grid.str.slice(0, grid.str.len_chars() // 2)
    out = pl.lit(None, pl.Boolean)
    for f in COORD_FORMATS:
        a, b = (lat, lon) if f.kind == "latlon" else (east, grid)
        hit = a.str.ends_with(f.zeros) & b.str.ends_with(f.zeros)
        out = pl.when(fmt == f.name).then(hit).otherwise(out)
    return out


# --------------------------------------------------------------------------- countries
def boundary_file(cfg: Settings) -> Path | None:
    """Cached Natural Earth countries file (downloaded once; public domain)."""
    b = cfg.quality.boundaries
    path = cfg.paths.external_dir / b.file
    if path.exists():
        return path
    if not b.url:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(b.url, timeout=60) as resp, open(tmp, "wb") as fh:
            fh.write(resp.read())
        tmp.replace(path)
        logger.info(f"downloaded country boundaries to {path}")
        return path
    except Exception as e:  # offline or blocked: the caller skips its country test
        logger.warning(f"country boundaries unavailable ({e}); skipping the country check")
        return None


def country_masks(cfg: Settings, path: Path) -> Masks:
    """Rasterise each configured country (exact and buffered) on a regular lat/lon grid."""
    import geopandas as gpd
    import shapely

    b, bb = cfg.quality.boundaries, cfg.ingest.bbox
    gdf = gpd.read_file(path)
    if b.name_field not in gdf.columns:
        raise KeyError(f"{b.name_field!r} not in boundary file columns {list(gdf.columns)[:10]}")
    r = b.resolution_deg
    lons = np.arange(bb.lon_min + r / 2, bb.lon_max, r)
    lats = np.arange(bb.lat_min + r / 2, bb.lat_max, r)
    X, Y = np.meshgrid(lons, lats)
    buf = b.buffer_km / 111.0
    exact, buffered = {}, {}
    wanted = set(b.countries.values())
    for name in sorted(wanted - set(gdf[b.name_field])):
        logger.warning(f"country {name!r} not found in {path.name}")
    box = shapely.box(bb.lon_min, bb.lat_min, bb.lon_max, bb.lat_max)
    # every country in the box is located (so "none" really means sea); buffers only where tested
    for name, geom in gdf.groupby(b.name_field)["geometry"]:
        g = shapely.union_all(geom.values)
        if not g.intersects(box):
            continue
        exact[name] = shapely.contains_xy(g, X, Y)
        if name in wanted:
            buffered[name] = shapely.contains_xy(g.buffer(buf), X, Y)
    grid = {"lon0": bb.lon_min, "lat0": bb.lat_min, "res": r, "shape": X.shape}
    return exact, buffered, grid


def _in_mask(lat: np.ndarray, lon: np.ndarray, mask: np.ndarray, grid: dict) -> np.ndarray:
    """Is each point in a set cell of ``mask``? False off the grid and for missing coordinates."""
    h, w = grid["shape"]
    with np.errstate(invalid="ignore"):
        iy = np.floor((lat - grid["lat0"]) / grid["res"])
        ix = np.floor((lon - grid["lon0"]) / grid["res"])
        inside = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    hit = np.zeros(lat.shape, dtype=bool)
    hit[inside] = mask[iy[inside].astype(np.int64), ix[inside].astype(np.int64)]
    return hit


def locate(
    lat: np.ndarray, lon: np.ndarray, masks: dict[str, np.ndarray], grid: dict
) -> np.ndarray:
    """Name of the (first) country mask each point falls in, '' when none."""
    out = np.full(lat.shape, "", dtype=object)
    for name, m in masks.items():
        out[(out == "") & _in_mask(lat, lon, m, grid)] = name
    return out


def country_status(
    cfg: Settings, masks: Masks, lat: Any, lon: Any, stated: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Does each coordinate fall in the country its record states?

    ``stated`` holds country codes, all of them keys of `quality.boundaries.countries`.
    Returns three arrays: the boundary-file name of the stated country, the name of the
    country the point is in ('' for none), and one of `OUTCOMES` per point. A point is
    ``consistent`` when it is inside the stated country widened by `buffer_km` and, for the
    codes in `boundaries.split`, on the stated side of `split_lat` (same tolerance).
    Otherwise it is ``at_sea`` (in no country), ``wrong_side`` (right country, wrong side of
    the line) or ``other_country``.
    """
    b = cfg.quality.boundaries
    exact, buffered, grid = masks
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    stated = np.asarray(stated, dtype=object)
    expected = np.array([b.countries[s] for s in stated], dtype=object)
    ok = np.zeros(len(stated), dtype=bool)
    for name, m in buffered.items():
        sel = expected == name
        if sel.any():
            ok[sel] = _in_mask(lat[sel], lon[sel], m, grid)
    tol = b.buffer_km / 111.0
    for s, side in b.split.items():  # North / South Vietnam: the 17th-parallel line
        sel = stated == s
        if side == "north":
            ok[sel] &= lat[sel] >= b.split_lat - tol
        else:
            ok[sel] &= lat[sel] <= b.split_lat + tol
    found = locate(lat, lon, exact, grid)
    outcome = np.where(
        ok,
        "consistent",
        np.where(found == "", "at_sea", np.where(found == expected, "wrong_side", "other_country")),
    ).astype(object)
    return expected, found, outcome
