"""Several generations per imputed record, and the country test on generated coordinates.

Each record that needs imputing is generated `fill.impute.draws` times. One draw is stored:
the first whose coordinate falls in the record's stated country. The other draws give the
per-record agreement and spread columns of the filled store.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import polars as pl
import pytest
from conftest import fake_boundaries, make_cfg
from test_synth_fill import FakeGenerator

from thor_synth import fill, ingest, synth
from thor_synth.config import Settings
from thor_synth.io import ID_COL, scan_filled, scan_thor, view
from thor_synth.synth import DRAW, LATLON, SOURCE_ID, to_model_frame

K = 4
# a point inside each country of tests/conftest.py::fake_boundaries, and one in none of them
INSIDE = {
    "LAOS": "18.0,102.0",
    "NORTH VIETNAM": "20.0,107.0",
    "SOUTH VIETNAM": "12.0,107.0",
    "CAMBODIA": "12.0,103.0",
    "THAILAND": "15.0,98.0",
}
ELSEWHERE = "24.0,103.0"  # the rectangle that stands for China


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """A store of its own with the fake country rectangles switched on."""
    root = tmp_path_factory.mktemp("draws")
    (root / "external").mkdir()
    fake_boundaries(root / "external" / "fake.geojson")
    cfg = make_cfg(
        root,
        f"fill.impute.draws={K}",
        f"paths.external_dir={root.as_posix()}/external",
        "quality.boundaries.enabled=true",
        "quality.boundaries.url=null",
        "quality.boundaries.file=fake.geojson",
    )
    ingest.run(cfg, force=True)
    synth.make_split(cfg)
    return cfg


class PlacingGenerator(FakeGenerator):
    """Puts generated coordinates where the test wants them, by draw number."""

    def __init__(self, cfg: Settings, good_from: int | None) -> None:
        super().__init__(cfg)
        self.good_from = good_from  # first draw placed inside the stated country (None: never)

    def conditional(self, seed: pl.DataFrame, impute: Sequence[str] = ()) -> pl.DataFrame:
        out = super().conditional(seed, impute)
        if LATLON not in impute or DRAW not in seed.columns:
            return out
        inside = pl.col("TGTCOUNTRY").replace_strict(INSIDE, default=ELSEWHERE)
        good = pl.lit(False) if self.good_from is None else pl.col(DRAW) >= self.good_from
        placed = pl.when(good).then(inside).otherwise(pl.lit(ELSEWHERE))
        return out.with_columns(
            pl.when(seed[LATLON].is_null()).then(placed).otherwise(pl.col(LATLON)).alias(LATLON)
        )


# --------------------------------------------------------------------------- draw_many
def test_every_seed_row_comes_back_once_per_draw(store: Settings) -> None:
    rows = scan_thor(store).head(7).collect()
    seed = to_model_frame(rows, store, keep=[pl.col(ID_COL).alias(SOURCE_ID)])
    gen = FakeGenerator(store)
    out = synth.draw_many(gen, seed, ["TGTTYPE"], draws=K, chunk_rows=10)
    assert out.height == 7 * K
    assert (
        out.group_by(SOURCE_ID).agg(pl.col(DRAW).sort()).select(DRAW).to_series().to_list()
        == [list(range(K))] * 7
    )
    assert all(n <= 10 for n, _ in gen.calls) and len(gen.calls) == 4  # 2 records x 4 draws a call
    # known values are the record's own in every draw
    known = out.join(seed.select(SOURCE_ID, pl.col("year").alias("__y")), on=SOURCE_ID)
    assert (known["year"] == known["__y"]).all()

    class Shuffling(FakeGenerator):
        def conditional(self, seed: pl.DataFrame, impute: Sequence[str] = ()) -> pl.DataFrame:
            return super().conditional(seed, impute).reverse()

    assert synth.draw_many(Shuffling(store), seed, ["TGTTYPE"], draws=K).height == 7 * K

    class Losing(FakeGenerator):
        def conditional(self, seed: pl.DataFrame, impute: Sequence[str] = ()) -> pl.DataFrame:
            out = super().conditional(seed, impute)
            return pl.concat([out.head(out.height - 1), out.head(1)])  # one lost, one twice

    with pytest.raises(RuntimeError, match="seed rows without a result"):
        synth.draw_many(Losing(store), seed, ["TGTTYPE"], draws=K)
    with pytest.raises(ValueError, match="must be unique"):
        synth.draw_many(gen, pl.concat([seed, seed]), ["TGTTYPE"], draws=K)


# --------------------------------------------------------------------------- choosing a draw
def test_the_stored_draw_is_the_first_inside_the_stated_country(store: Settings) -> None:
    masks, why = fill.country_test(store)
    assert masks is not None, why
    laos, laos_north, vietnam = INSIDE["LAOS"], "19.0,102.0", "18.0,107.5"
    records = {
        # id: (stated country, is the target type missing, coordinates per draw, types per draw)
        1: ("LAOS", True, [vietnam, laos, laos_north, vietnam], ["X", "A", "A", "B"]),
        2: ("LAOS", True, [vietnam] * 4, ["A", "A", "B", "C"]),
        3: ("WESTPAC WATERS", False, [vietnam, laos, laos, laos], ["A", "B", "C", "D"]),
        4: ("LAOS", True, [laos, laos, laos, "18.5,102.0"], ["A"] * 4),
    }
    draws = pl.DataFrame(
        [
            {
                SOURCE_ID: i,
                DRAW: j,
                f"__gen_{LATLON}": lls[j],
                f"__null_{LATLON}": True,
                "__gen_TGTTYPE": types[j],
                "__null_TGTTYPE": type_missing,
                "__country": country,
            }
            for i, (country, type_missing, lls, types) in records.items()
            for j in range(4)
        ],
        schema_overrides={SOURCE_ID: pl.Int64, DRAW: pl.Int32},
    )
    cols = ["TGTTYPE", LATLON]
    judged = fill.judge_draws(store, draws, cols, masks)
    best = fill.summarise_draws(store, judged, cols)
    got = {r[SOURCE_ID]: r for r in best.iter_rows(named=True)}

    one = got[1]  # draw 1 is the first in Laos; draws 0 and 3 are not counted
    assert one[f"__gen_{LATLON}"] == laos and one["__gen_TGTTYPE"] == "A"
    assert one["impute_draws"] == 2 and one["impute_agreement"] == 1.0
    assert one["impute_spread_km"] == pytest.approx(111.2, abs=0.1)  # one degree of latitude
    assert one["__tested"] and not one["__first_ok"] and one["__any"]

    two = got[2]  # no draw in Laos: no coordinate, the first draw gives the other columns
    assert two[f"__null_{LATLON}"] is False and two["impute_spread_km"] is None
    assert two["__gen_TGTTYPE"] == "A" and two["impute_draws"] == 4
    assert two["impute_agreement"] == pytest.approx(1 / 3)
    assert two["__tested"] and not two["__any"]

    three = got[3]  # a country without a boundary is not tested; nothing categorical generated
    assert not three["__tested"] and three[f"__gen_{LATLON}"] == vietnam
    assert three["impute_draws"] == 4 and three["impute_agreement"] is None
    assert three["impute_spread_km"] == pytest.approx(581.5, abs=1.0)

    four = got[4]
    assert four["__first_ok"] and four["impute_agreement"] == 1.0
    assert four["impute_spread_km"] == 0.0  # the median of 0, 0 and 55.6 km

    # without boundaries every draw may be stored: the first one is
    free = fill.summarise_draws(store, fill.judge_draws(store, draws, cols, None), cols)
    assert free[f"__gen_{LATLON}"].to_list() == [vietnam, vietnam, vietnam, laos]
    assert free["impute_draws"].to_list() == [4] * 4 and not free["__tested"].any()


def test_a_single_draw_has_nothing_to_compare(store: Settings) -> None:
    draws = pl.DataFrame(
        {
            SOURCE_ID: [1, 2],
            DRAW: [0, 0],
            "__gen_TGTTYPE": ["A", "B"],
            "__null_TGTTYPE": [True] * 2,
        },
        schema_overrides={DRAW: pl.Int32},
    )
    best = fill.summarise_draws(
        store, fill.judge_draws(store, draws, ["TGTTYPE"], None), ["TGTTYPE"]
    )
    assert best["impute_draws"].to_list() == [1, 1]
    assert best["impute_agreement"].is_null().all() and best["impute_spread_km"].is_null().all()


# --------------------------------------------------------------------------- the fill stage
def coordinate_copies(cfg: Settings) -> pl.DataFrame:
    lat = cfg.ingest.lat_column
    return (
        view(scan_filled(cfg), "synthetic")
        .filter(pl.col("fill_mode") == "impute")
        .filter(pl.col("filled_columns").str.contains(lat))
        .collect()
    )


def summary_of(cfg: Settings, target: str) -> dict:
    s = json.loads((cfg.paths.tables_dir / "fill_summary.json").read_text())
    assert all(s["invariants"]["checks"].values())
    return next(t for t in s["impute"] if t["target"] == target)


def test_imputed_coordinates_fall_in_the_recorded_country(store: Settings) -> None:
    ic = store.ingest
    fill.run(store, force=True, generator=PlacingGenerator(store, good_from=1), quiet=True)
    copies = coordinate_copies(store).filter(pl.col("TGTCOUNTRY").is_in(list(INSIDE)))
    assert copies.height > 0
    got = copies.select(
        pl.format("{},{}", pl.col(ic.lat_column), pl.col(ic.lon_column)).alias("ll"), "TGTCOUNTRY"
    )
    assert got["ll"].to_list() == [INSIDE[c] for c in got["TGTCOUNTRY"].to_list()]
    assert copies["is_valid_coord"].all()
    # the first draw was outside, so it does not count; the others all gave the same point
    assert (copies["impute_draws"] == K - 1).all()
    assert (copies["impute_spread_km"] == 0).all()

    cc = summary_of(store, "invalid_coords")["country_check"]
    assert cc["records_tested"] > 0 and cc["first_draw_in_country"] == 0
    assert cc["stored_in_country"] == cc["records_tested"] and cc["left_without_coordinate"] == 0

    text = (store.paths.reports_dir / "synthetic.md").read_text(encoding="utf-8")
    assert "the first draw passed for 0.00% (0 records)" in text and "`impute_agreement`" in text

    f = scan_filled(store)
    rest = f.filter((pl.col("fill_mode") != "impute").fill_null(True)).collect()
    assert all(rest[c].is_null().all() for c in fill.DRAW_FLAGS)  # imputed copies only
    imputed = f.filter(pl.col("fill_mode") == "impute").collect()
    assert imputed["impute_draws"].is_between(1, K).all()
    agreement = imputed["impute_agreement"].drop_nulls()
    assert agreement.len() > 0 and agreement.is_between(0, 1).all()


def test_no_coordinate_is_stored_when_no_draw_is_in_the_country(store: Settings) -> None:
    fill.run(store, force=True, generator=PlacingGenerator(store, good_from=None), quiet=True)
    assert coordinate_copies(store).filter(pl.col("TGTCOUNTRY").is_in(list(INSIDE))).height == 0
    cc = summary_of(store, "invalid_coords")["country_check"]
    assert cc["stored_in_country"] == 0 and cc["left_without_coordinate"] == cc["records_tested"]
    # a record that needed only the coordinate has no copy, and is not marked as having one
    f = scan_filled(store)
    n_copies = f.filter(pl.col("fill_mode") == "impute").select(pl.len()).collect().item()
    assert f.filter(pl.col("has_imputed_version")).select(pl.len()).collect().item() == n_copies


def test_the_country_test_can_be_switched_off(store: Settings) -> None:
    cfg = store.model_copy(deep=True)
    cfg.fill.impute.country_check = False
    assert fill.country_test(cfg) == (None, "switched off (fill.impute.country_check)")
    fill.run(cfg, force=True, generator=PlacingGenerator(cfg, good_from=None), quiet=True)
    copies = coordinate_copies(cfg)
    assert copies.height > 0 and (copies["impute_draws"] == K).all()
    assert summary_of(cfg, "invalid_coords")["country_check"] == {
        "skipped": "switched off (fill.impute.country_check)"
    }
