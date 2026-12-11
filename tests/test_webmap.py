"""thor site: mercator tiles, PMTiles archive, page and the range-capable local server."""

from __future__ import annotations

import datetime as dt
import gzip
import itertools
import math
import threading
import urllib.error
import urllib.request

import numpy as np
import polars as pl
import pytest

from thor_synth import webmap as W
from thor_synth.config import Settings, SiteCfg


def slippy_xy(lat: float, lon: float, z: int) -> tuple[int, int]:
    """The usual OSM tile formula, for comparison."""
    n = 2**z
    x = int((lon + 180) / 360 * n)
    lr = math.radians(lat)
    y = int((1 - math.asinh(math.tan(lr)) / math.pi) / 2 * n)
    return x, y


def test_mercator_and_tile_bounds() -> None:
    assert W.tile_bounds(0, 0, 0) == pytest.approx((-W.HALF, -W.HALF, W.HALF, W.HALF))
    x, y = W.mercator(np.array([0.0]), np.array([180.0]))
    assert x[0] == pytest.approx(W.HALF) and y[0] == pytest.approx(0.0, abs=1e-6)
    for lat, lon, z in [(21.0285, 105.8542, 8), (16.0, 106.5, 5), (10.8, 106.7, 11)]:
        xs, ys = W.mercator(np.array([lat]), np.array([lon]))
        tx, ty = W.tile_range(z, xs, ys)
        assert (tx.start, ty.start) == slippy_xy(lat, lon, z)
        assert len(tx) == len(ty) == 1


def test_legend_breaks_are_increasing_and_readable() -> None:
    v = np.concatenate([np.zeros(10), np.random.default_rng(0).lognormal(1, 1.5, 5000)])
    b = W.legend_breaks(v)
    assert all(a < c for a, c in itertools.pairwise(b))
    assert all(float(f"{x:.2g}") == x for x in b)
    assert W.legend_breaks(np.zeros(5)) == [1.0]


def test_month_span_names_a_single_month_once() -> None:
    assert W.month_span(dt.date(1965, 3, 2), dt.date(1968, 10, 31)) == "Mar 1965 to Oct 1968"
    assert W.month_span(dt.date(1972, 12, 18), dt.date(1972, 12, 29)) == "Dec 1972"


def test_encode_zoom_puts_a_hexagon_on_every_tile_it_touches() -> None:
    import mapbox_vector_tile
    import polars_h3 as plh3

    # a coarse cell spans several zoom-6 tiles; a fine one sits in one
    df = (
        pl.DataFrame({"lat": [16.0, 21.03], "lon": [106.5, 105.85], "res": [2, 7]})
        .with_columns(
            pl.when(pl.col("res") == 2)
            .then(plh3.latlng_to_cell("lat", "lon", 2))
            .otherwise(plh3.latlng_to_cell("lat", "lon", 7))
            .alias("c")
        )
        .with_columns(
            plh3.int_to_str("c").alias("h"),
            plh3.cell_to_boundary("c").alias("boundary"),
            pl.lit(12.5).alias("a"),
            pl.Series("r", [10, 3]),
        )
    )
    tiles = W.encode_zoom(df, 6, ["h", "a", "r"])
    seen: dict[str, int] = {}
    for data in tiles.values():
        layer = mapbox_vector_tile.decode(gzip.decompress(data))[W.LAYER]
        assert layer["extent"] == W.EXTENT
        for f in layer["features"]:
            seen[f["properties"]["h"]] = seen.get(f["properties"]["h"], 0) + 1
            assert f["geometry"]["type"] == "Polygon"
    coarse, fine = df["h"].to_list()
    assert seen[fine] == 1 and seen[coarse] > 1


def test_site_config_rejects_falling_resolutions() -> None:
    with pytest.raises(ValueError, match="must not fall"):
        SiteCfg(zoom_resolutions={3: 5, 4: 4})


def test_stage_end_to_end(ingested: Settings) -> None:
    import mapbox_vector_tile
    from pmtiles.reader import MmapSource, Reader
    from pmtiles.tile import TileType

    summary = W.run(ingested, force=True)
    assert summary is not None
    d = W.site_dir(ingested)
    with open(d / W.PMTILES, "rb") as fh:
        reader = Reader(MmapSource(fh))
        header, meta = reader.header(), reader.metadata()
        assert header["tile_type"] == TileType.MVT
        zr = ingested.site.zoom_resolutions
        assert (header["min_zoom"], header["max_zoom"]) == (min(zr), max(zr))
        assert meta["vector_layers"][0]["id"] == W.LAYER
        layers = meta["thor"]["layers"]
        assert len(layers) == 1 + len(ingested.phases.phases)
        # every record is in exactly one hexagon of the finest zoom (hexagons may repeat across tiles)
        zmax = max(zr)
        cells: dict[str, dict] = {}
        for z, x, y in [(zmax, e["x"], e["y"]) for e in summary["tiles_at_max_zoom"]]:
            data = reader.get(z, x, y)
            for f in mapbox_vector_tile.decode(gzip.decompress(data))[W.LAYER]["features"]:
                cells[f["properties"]["h"]] = f["properties"]
    assert sum(p["r"] for p in cells.values()) == summary["records"]
    phase_props = [lay["prop"] for lay in layers[1:]]
    assert all(sum(p[k] for k in phase_props) <= p["r"] for p in cells.values())
    page = (d / "index.html").read_text(encoding="utf-8")
    assert W.PMTILES in page and "unexploded-ordnance" in page and "Users" not in page
    assert W.run(ingested) is None  # up to date


def test_libraries_are_written_next_to_the_page(
    ingested: Settings, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ingested.model_copy(deep=True)
    cfg.site.vendor = True
    cfg.paths.external_dir = tmp_path / "external"
    asked: list[str] = []

    def fake_fetch(url: str) -> bytes:
        asked.append(url)
        return f"/* {url} */".encode()

    monkeypatch.setattr(W, "fetch", fake_fetch)
    site = tmp_path / "site"
    digests = W.vendor_libraries(cfg, site)
    assert digests is not None and set(digests) == {*W.LIBRARIES, *W.LICENCES}
    sc = cfg.site
    assert f"https://unpkg.com/maplibre-gl@{sc.maplibre_version}/dist/maplibre-gl.js" in asked
    assert f"https://unpkg.com/pmtiles@{sc.pmtiles_js_version}/dist/pmtiles.js" in asked
    for name in digests:
        assert (site / W.VENDOR_DIR / name).exists()
    W.vendor_libraries(cfg, site)  # the second time nothing is downloaded
    assert len(asked) == len(digests)
    page = W.write_page(cfg, site / "index.html", {"a": 1}, "sub", vendored=True).read_text()
    assert 'src="vendor/maplibre-gl.js"' in page and 'href="vendor/maplibre-gl.css"' in page
    assert "unpkg.com" not in page and "__LIBRARIES__" not in page
    # switched off, or offline: the page names the same versions on the CDN
    off = cfg.model_copy(deep=True)
    off.site.vendor = False
    assert W.vendor_libraries(off, tmp_path / "other") is None

    def offline(url: str) -> bytes:
        raise OSError("no network")

    monkeypatch.setattr(W, "fetch", offline)
    cfg.paths.external_dir = tmp_path / "empty"
    assert W.vendor_libraries(cfg, tmp_path / "other") is None
    page = W.write_page(cfg, site / "index.html", {"a": 1}, "sub").read_text()
    assert f"https://unpkg.com/maplibre-gl@{sc.maplibre_version}/dist/maplibre-gl.js" in page


def test_range_server_serves_byte_ranges(tmp_path) -> None:
    (tmp_path / "a.bin").write_bytes(bytes(range(100)))
    server = W.make_server(tmp_path, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/a.bin"
    try:

        def get(rng: str | None) -> tuple[int, bytes, dict]:
            req = urllib.request.Request(base, headers={"Range": rng} if rng else {})
            with urllib.request.urlopen(req) as resp:
                return resp.status, resp.read(), dict(resp.headers)

        status, body, headers = get("bytes=10-19")
        assert status == 206 and body == bytes(range(10, 20))
        assert headers["Content-Range"] == "bytes 10-19/100"
        assert get("bytes=-5")[1] == bytes(range(95, 100))
        assert get("bytes=90-")[1] == bytes(range(90, 100))
        status, body, headers = get(None)
        assert status == 200 and len(body) == 100 and headers["Accept-Ranges"] == "bytes"
        with pytest.raises(urllib.error.HTTPError) as e:
            get("bytes=200-300")
        assert e.value.code == 416
    finally:
        server.shutdown()
        server.server_close()
