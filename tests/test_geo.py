"""Shared geometry: one distance, one projection, and the country a coordinate falls in."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import fake_boundaries

from thor_synth import evaluate as E
from thor_synth import geo, maps, quality
from thor_synth import missions as M
from thor_synth import webmap as W
from thor_synth.config import Settings


def test_both_distance_forms_agree() -> None:
    # Hanoi - Ho Chi Minh City, about 1,140 km
    pts = pl.DataFrame(
        {
            "a": [21.0285, 16.0, 0.0, None],
            "b": [105.8542, 106.0, 0.0, 100.0],
            "c": [10.7769, 16.0, 0.0, 10.0],
            "d": [106.7009, 106.0, 180.0, 100.0],
        }
    )
    arr = geo.haversine_km(*(pts[c].to_numpy() for c in "abcd"))
    expr = pts.select(geo.haversine_km_expr(*(pl.col(c) for c in "abcd")).alias("km"))["km"]
    assert 1_130 < arr[0] < 1_150
    assert arr[1] == 0
    assert arr[2] == pytest.approx(math.pi * geo.EARTH_RADIUS_KM)  # half way round
    assert np.isnan(arr[3]) and expr[3] is None
    assert expr.to_list()[:3] == pytest.approx(arr[:3].tolist())


def test_offsets_in_km_and_back() -> None:
    pts = pl.DataFrame(
        {
            "lat0": [16.0, 21.0285, 10.0, None],
            "lon0": [107.0, 105.8542, 105.0, 100.0],
            "lat": [16.05, 21.0, 10.0, 10.0],
            "lon": [107.03, 105.9, 105.0, 100.0],
        }
    )
    origin, point = (pl.col("lat0"), pl.col("lon0")), (pl.col("lat"), pl.col("lon"))
    north, east = geo.offset_km_expr(*origin, *point)
    off = pts.with_columns(north.alias("n"), east.alias("e"))
    lat, lon = geo.from_offset_km_expr(*origin, pl.col("n"), pl.col("e"))
    back = off.with_columns(lat.alias("lat2"), lon.alias("lon2"))
    assert back["lat2"].to_list()[:3] == pytest.approx(pts["lat"].to_list()[:3], abs=1e-9)
    assert back["lon2"].to_list()[:3] == pytest.approx(pts["lon"].to_list()[:3], abs=1e-9)
    assert off["n"][2] == 0 and off["e"][2] == 0  # the origin itself
    assert off["n"][3] is None and back["lat2"][3] is None  # no origin, no offset
    # north of the origin is positive, and the length is the great-circle distance
    assert off["n"][0] > 0 and off["e"][0] > 0 and off["n"][1] < 0
    flat = (off["n"] ** 2 + off["e"] ** 2).sqrt().to_numpy()[:2]
    true = geo.haversine_km(*(pts[c].to_numpy()[:2] for c in ("lat0", "lon0", "lat", "lon")))
    assert flat.tolist() == pytest.approx(true.tolist(), rel=1e-3)


def test_every_stage_uses_the_same_helpers() -> None:
    assert E.haversine_km is geo.haversine_km is M.haversine_km
    assert quality.haversine_km_expr is geo.haversine_km_expr
    assert W.mercator is geo.mercator is maps.mercator


def test_coordinate_formats_and_what_they_allow() -> None:
    dms, dm, d3, d4 = "DDMMSSN DDDMMSSE", "DDMMN DDDMME", "DD.DDDN DDD.DDDE", "DD.DDDDN DDD.DDDDE"
    g4, g6, g8 = "##ABC1122", "##ABC111222", "##ABC11112222"
    rows = [  # original string, format, metres the format allows, written one step coarser?
        ("174230N1054618E", dms, 31.133, False),
        ("174000N1054600E", dms, 31.133, True),  # to the minute
        ("174000N1054618E", dms, 31.133, False),  # one part only: could be the place itself
        ("1743N10549E", dm, 1868.0, False),
        ("1700N10500E", dm, 1868.0, True),
        ("16233N106700E", d3, 112.0, False),
        ("16230N106700E", d3, 112.0, True),
        ("143701N1090930E", d4, 11.2, False),
        ("48PWR7715", g4, 1000.0, False),
        ("48PWR7010", g4, 1000.0, True),
        ("48PXS925243", g6, 100.0, False),
        ("48PXS920240", g6, 100.0, True),
        ("49PCN09016702", g8, 10.0, False),
        ("49PCN09006700", g8, 10.0, True),  # an 8-digit reference holding 6 digits
        ("8PCN09006700", g8, 10.0, True),  # single-digit grid zone
        ("48PXS925 530", None, None, None),  # no format stated
        ("48PXS925530", "SOMETHING ELSE", None, None),
        ("not a coordinate", dms, 31.133, None),
        (None, dms, 31.133, None),
    ]
    df = pl.DataFrame(rows, schema=["orig", "format", "m", "coarser"], orient="row")
    got = df.select(
        geo.coord_precision_expr(pl.col("format")).alias("m"),
        geo.coord_coarser_expr(pl.col("orig"), pl.col("format")).alias("coarser"),
    )
    assert got.schema == {"m": pl.Float32, "coarser": pl.Boolean}
    assert got["m"].to_list() == pytest.approx(df["m"].to_list(), nan_ok=True)
    assert got["coarser"].to_list() == df["coarser"].to_list()
    names = [f.name for f in geo.COORD_FORMATS]
    assert len(set(names)) == len(names) == 7
    for f in geo.COORD_FORMATS:
        assert f.coarser_m > f.precision_m
        assert f.chance == pytest.approx(1 / 3600 if f.zeros == "00" else 0.01)


def test_mercator() -> None:
    x, y = geo.mercator([0.0, 90.0, -90.0], [180.0, 0.0, 0.0])
    half = math.pi * geo.MERCATOR_RADIUS_M
    assert x.tolist() == pytest.approx([half, 0.0, 0.0], abs=1e-3)
    # the poles are clipped to the square web-mercator world, not infinite
    assert y.tolist() == pytest.approx([0.0, half, -half], abs=1e-3)


@pytest.fixture
def bounded(cfg: Settings, tmp_path: Path) -> Settings:
    c = cfg.model_copy(deep=True)
    c.paths.external_dir = tmp_path
    c.quality.boundaries.url = ""
    c.quality.boundaries.file = fake_boundaries(tmp_path / "fake.geojson").name
    return c


def test_country_status(bounded: Settings) -> None:
    path = geo.boundary_file(bounded)
    assert path is not None
    masks = geo.country_masks(bounded, path)
    rows = [
        ("LAOS", 18.0, 102.0, "consistent", "Laos"),
        ("LAOS", 18.0, 107.5, "other_country", "Vietnam"),
        ("NORTH VIETNAM", 20.0, 107.0, "consistent", "Vietnam"),
        ("NORTH VIETNAM", 12.0, 107.0, "wrong_side", "Vietnam"),
        ("SOUTH VIETNAM", 12.0, 112.0, "at_sea", ""),
        ("CAMBODIA", 12.0, 105.05, "consistent", "Vietnam"),  # 5 km over: inside the tolerance
        ("THAILAND", 15.0, 300.0, "at_sea", ""),  # off the grid
        ("LAOS", float("nan"), 102.0, "at_sea", ""),  # no coordinate: never consistent
    ]
    expected, found, outcome = geo.country_status(
        bounded,
        masks,
        [r[1] for r in rows],
        [r[2] for r in rows],
        [r[0] for r in rows],
    )
    assert outcome.tolist() == [r[3] for r in rows]
    assert found.tolist() == [r[4] for r in rows]
    assert expected[0] == "Laos" and expected[2] == expected[4] == "Vietnam"
    assert set(outcome) <= set(geo.OUTCOMES)


def test_no_boundary_file_and_nothing_to_download(bounded: Settings, tmp_path: Path) -> None:
    bounded.paths.external_dir = tmp_path / "empty"
    assert geo.boundary_file(bounded) is None
