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
