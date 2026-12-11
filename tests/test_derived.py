"""Derived generator columns: weapon class and unit weight follow from the weapon type.

The generator learns the weapon type only. Class and weight are looked up from the real
records, so a generated record cannot pair a type with the class or weight of another type,
and the fill no longer conditions on the weight 0 that every record without a type carries.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
import pytest
from conftest import make_cfg
from test_synth_fill import FakeGenerator

from thor_synth import fill, ingest, synth
from thor_synth.config import Settings
from thor_synth.io import ID_COL, scan_filled, scan_thor, view
from thor_synth.synth import SOURCE_ID, to_model_frame

TYPE, CLASS, WEIGHT = "WEAPONTYPE", "WEAPONTYPECLASS", "WEAPONTYPEWEIGHT"


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """A store of its own with a train/holdout split (these tests write a filled store)."""
    cfg = make_cfg(
        tmp_path_factory.mktemp("derived"),
        "fill.rebalance.min_share=0.15",
        "fill.rebalance.max_rows=60",
    )
    ingest.run(cfg, force=True)
    synth.make_split(cfg)
    return cfg


def real_pairs(cfg: Settings) -> set[tuple[str | None, str | None, float | None]]:
    df = scan_thor(cfg).select(TYPE, CLASS, WEIGHT).unique().collect()
    return {(t, c, None if w is None else float(w)) for t, c, w in df.iter_rows()}


def test_the_generator_learns_the_source_column_only(store: Settings) -> None:
    assert store.synth.derived_columns == {CLASS: TYPE, WEIGHT: TYPE}
    learned = synth.generator_columns(store)
    assert TYPE in learned and CLASS not in learned and WEIGHT not in learned
    assert {CLASS, WEIGHT} <= set(synth.model_columns(store))  # still in the model frame
    assert [e["name"] for e in synth.encodings(store)] == learned


def test_derivation_table_is_the_real_mapping(store: Settings) -> None:
    table = synth.derivation(store, TYPE)
    assert table[TYPE].n_unique() == table.height  # one row per type, the missing type included
    got = {
        (t, c, None if w is None else float(w))
        for t, c, w in table.select(TYPE, CLASS, WEIGHT).iter_rows()
    }
    assert got == real_pairs(store)
    missing = table.filter(pl.col(TYPE).is_null()).row(0, named=True)
    assert missing[CLASS] is None and missing[WEIGHT] == 0  # as the records without a type


def test_with_derived_overwrites_what_contradicts_the_type(store: Settings) -> None:
    table = synth.derivation(store, TYPE).drop_nulls(TYPE)
    a, b = table.row(0, named=True), table.row(1, named=True)
    df = pl.DataFrame(
        {
            TYPE: [a[TYPE], b[TYPE], None, "NO SUCH WEAPON"],
            CLASS: [b[CLASS], None, "GP_BOMB", "GP_BOMB"],  # wrong, missing, invented, invented
            "TGTCOUNTRY": ["LAOS"] * 4,
        }
    )
    out = synth.with_derived(df, store)
    assert out.columns[:3] == [TYPE, CLASS, "TGTCOUNTRY"] and WEIGHT in out.columns
    assert out[CLASS].to_list() == [a[CLASS], b[CLASS], None, None]
    assert out[WEIGHT].to_list()[:3] == [a[WEIGHT], b[WEIGHT], 0]
    assert out[WEIGHT][3] is None  # a type no real record has: nothing to look up
    lazy = synth.with_derived(df.lazy(), store).collect()
    assert lazy.equals(out)


class Recorder:
    """Records what the wrapped generator is asked for, and answers with one fixed type."""

    def __init__(self, weapon: str) -> None:
        self.weapon, self.seeds, self.imputes = weapon, [], []

    def sample(self, size: int) -> pl.DataFrame:
        return pl.DataFrame({TYPE: [self.weapon] * size, CLASS: ["WRONG"] * size})

    def conditional(self, seed: pl.DataFrame, impute: Sequence[str] = ()) -> pl.DataFrame:
        self.seeds.append(seed)
        self.imputes.append(tuple(impute))
        if TYPE in seed.columns:
            return seed.with_columns(pl.col(TYPE).fill_null(self.weapon))
        return seed.with_columns(pl.lit(self.weapon).alias(TYPE))


def test_deriving_generator_asks_for_the_source_and_looks_the_rest_up(store: Settings) -> None:
    row = synth.derivation(store, TYPE).drop_nulls(TYPE).row(0, named=True)
    inner = Recorder(row[TYPE])
    gen = synth.deriving(inner, store)
    assert synth.deriving(gen, store) is gen  # wrapping twice changes nothing

    out = gen.sample(3)
    assert out[CLASS].to_list() == [row[CLASS]] * 3 and out[WEIGHT].to_list() == [row[WEIGHT]] * 3

    seed = pl.DataFrame(
        {
            "TGTCOUNTRY": ["LAOS", "LAOS"],
            TYPE: pl.Series([None, None], dtype=pl.String),
            CLASS: pl.Series([None, None], dtype=pl.String),
            WEIGHT: [0, 0],  # what a record without a weapon type carries
            SOURCE_ID: [7, 8],
        }
    )
    out = gen.conditional(seed, impute=[CLASS, TYPE, WEIGHT])
    assert inner.imputes[-1] == (TYPE,)
    assert CLASS not in inner.seeds[-1].columns and WEIGHT not in inner.seeds[-1].columns
    assert out[SOURCE_ID].to_list() == [7, 8]
    assert out[CLASS].to_list() == [row[CLASS]] * 2 and out[WEIGHT].to_list() == [row[WEIGHT]] * 2

    with pytest.raises(ValueError, match="seed WEAPONTYPE instead"):
        gen.conditional(pl.DataFrame({CLASS: ["GP_BOMB"]}))


def test_imputed_weapon_rows_agree_with_their_type(store: Settings) -> None:
    gen = FakeGenerator(store)
    fill.run(store, force=True, generator=gen, quiet=True)
    pairs = real_pairs(store)
    syn = view(scan_filled(store), "synthetic").collect()
    got = {
        (t, c, None if w is None else float(w))
        for t, c, w in syn.select(TYPE, CLASS, WEIGHT).iter_rows()
    }
    assert got <= pairs  # every synthetic row is a pairing that exists in the real records

    imp = syn.filter(
        (pl.col("fill_mode") == "impute") & pl.col("filled_columns").str.contains(TYPE)
    )
    assert imp.height > 0
    assert imp[TYPE].is_not_null().all() and imp[CLASS].is_not_null().all()
    for cols in imp["filled_columns"].unique():
        assert {TYPE, CLASS, WEIGHT} <= set(cols.split(","))
    # the source records had no type, and the weight 0 that goes with that
    src = scan_thor(store).filter(pl.col(ID_COL).is_in(imp["source_record_id"].implode())).collect()
    assert src[TYPE].is_null().all() and (src[WEIGHT] == 0).all()
    # the generator was never shown that weight
    assert all(WEIGHT not in imp_cols and CLASS not in imp_cols for _, imp_cols in gen.calls)


def test_rebalancing_seeds_real_types_of_the_rare_class(store: Settings) -> None:
    # runs after the fill above (same module store)
    reb = view(scan_filled(store), "synthetic").filter(pl.col("fill_mode") == "rebalance").collect()
    assert reb.height > 0
    by_class = (
        scan_thor(store)
        .filter(pl.col(CLASS).is_not_null())
        .group_by(CLASS)
        .agg(pl.col(TYPE).unique())
        .collect()
    )
    types_of = dict(by_class.iter_rows())
    for cls, typ in reb.select(CLASS, TYPE).unique().iter_rows():
        assert typ in types_of[cls]
    # a seeded type is not a generated value
    assert not reb["filled_columns"].str.contains(TYPE).any()


def test_model_frame_of_a_seed_keeps_the_real_values(store: Settings) -> None:
    real = scan_thor(store).head(50).collect()
    mf = to_model_frame(real, store)
    assert mf[CLASS].to_list() == real[CLASS].to_list()  # derived columns stay in the frame
