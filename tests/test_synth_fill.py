from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from thor_synth import fill, synth
from thor_synth.config import Settings
from thor_synth.io import ID_COL, scan_filled, scan_thor, view
from thor_synth.synth import LATLON, SOURCE_ID, from_model_frame, model_columns, to_model_frame

FLAGS = set(fill.FLAG_DTYPES)


class FakeGenerator:
    """Stand-in for MOSTLY AI with the same contract (see ``synth.SynthGenerator``).

    It resamples complete rows of the training split, so it is fast and deterministic;
    it is *not* a synthesiser and exists only to test the fill bookkeeping.
    """

    def __init__(self, cfg: Settings, seed: int = 0) -> None:
        pool = to_model_frame(pl.read_parquet(cfg.paths.synth_dir / "train.parquet"), cfg)
        self.pool = pool.drop_nulls()
        self.cols = model_columns(cfg)
        self.rng = np.random.default_rng(seed)
        self.calls: list[tuple[int, tuple[str, ...]]] = []

    def _draw(self, n: int) -> pl.DataFrame:
        return self.pool[self.rng.integers(0, self.pool.height, n).tolist()]

    def sample(self, size: int) -> pl.DataFrame:
        return self._draw(size)

    def conditional(self, seed: pl.DataFrame, impute: Sequence[str] = ()) -> pl.DataFrame:
        self.calls.append((seed.height, tuple(impute)))
        base = self._draw(seed.height)
        cols = []
        for c in self.cols:
            if c not in seed.columns:
                cols.append(base[c])
            elif c in impute:
                cols.append(
                    pl.select(pl.coalesce(seed[c], base[c].cast(seed[c].dtype)))
                    .to_series()
                    .alias(c)
                )
            else:
                cols.append(seed[c])
        extra = [seed[c] for c in seed.columns if c not in self.cols]
        return pl.DataFrame([*cols, *extra])


# --------------------------------------------------------------------------- model frame
def test_model_frame_round_trip(ingested: Settings) -> None:
    ic = ingested.ingest
    real = scan_thor(ingested).head(500).collect()
    mf = to_model_frame(real, ingested, keep=[ID_COL])
    assert set(model_columns(ingested)) <= set(mf.columns)
    assert mf.filter(~pl.col(LATLON).is_null()).height == real["is_valid_coord"].sum()
    back = from_model_frame(mf, ingested)
    assert (back[ic.date_column] == real[ic.date_column]).all()
    assert (back["campaign_phase"] == real["campaign_phase"]).all()
    assert (back["is_valid_coord"] == real["is_valid_coord"]).all()
    v = real["is_valid_coord"]
    for c in (ic.lat_column, ic.lon_column):
        assert np.allclose(back.filter(v)[c].to_numpy(), real.filter(v)[c].to_numpy(), atol=1e-5)


def test_generated_day_is_clipped_and_phase_recomputed(cfg: Settings) -> None:
    syn = pl.DataFrame(
        {
            "year": ["1968", "1967", "1972"],
            "month": ["02", "02", "12"],
            "day": ["31", "30", "20"],
            "campaign_phase": ["wrong", "wrong", "wrong"],
            LATLON: ["16.5, 106.25", "45.0,106.0", None],
        }
    )
    out = from_model_frame(syn, cfg, keep_generated_phase=True)
    ic = cfg.ingest
    assert out[ic.date_column].cast(pl.String).to_list() == [
        "1968-02-29",
        "1967-02-28",
        "1972-12-20",
    ]
    assert out["campaign_phase"].to_list() == [
        "rolling_thunder",
        "rolling_thunder",
        "linebacker_ii",
    ]
    assert out["campaign_phase_generated"].to_list() == ["wrong"] * 3
    assert out["is_valid_coord"].to_list() == [True, False, False]  # 45N is outside the bbox
    assert out[ic.lat_column][0] == pytest.approx(16.5)


def test_generated_columns_lists_processed_names(cfg: Settings) -> None:
    ic = cfg.ingest
    cols = fill.generated_columns(cfg, {"year", "month", "day", "TGTCOUNTRY"}).split(",")
    assert ic.lat_column in cols and ic.lon_column in cols
    assert "TGTCOUNTRY" not in cols and ic.date_column not in cols
    assert "campaign_phase" not in cols  # recomputed from the date, never generated
    assert ic.date_column in fill.generated_columns(cfg, {"WEAPONTYPECLASS"}).split(",")


# --------------------------------------------------------------------------- fill (fake generator)
@pytest.fixture(scope="module")
def filled(ingested: Settings) -> tuple[Settings, FakeGenerator]:
    # a high min_share so the fixture has 'rare' classes to rebalance
    cfg = ingested.model_copy(
        update={
            "fill": ingested.fill.model_copy(
                update={
                    "rebalance": ingested.fill.rebalance.model_copy(
                        update={"min_share": 0.15, "max_rows": 60}
                    )
                }
            )
        }
    )
    synth.make_split(cfg)
    gen = FakeGenerator(cfg)
    fill.run(cfg, force=True, generator=gen, quiet=True)
    return cfg, gen


def test_fill_keeps_original_rows_untouched(filled) -> None:
    cfg, _ = filled
    orig = scan_thor(cfg).collect().sort(ID_COL)
    real = view(scan_filled(cfg), "real").collect().sort(ID_COL)
    assert real.height == orig.height
    assert real.select(orig.columns).equals(orig)
    assert not real["is_synthetic"].any()
    assert real["fill_mode"].is_null().all() and real["source_record_id"].is_null().all()


def test_fill_counts_add_up(filled) -> None:
    cfg, _ = filled
    f = scan_filled(cfg)
    n_orig = scan_thor(cfg).select(pl.len()).collect().item()
    syn = view(f, "synthetic").collect()
    modes = dict(syn.group_by("fill_mode").len().iter_rows())
    assert set(modes) <= set(fill.MODES) and modes.get("impute", 0) > 0
    assert modes.get("temporal_gap", 0) > 0 and modes.get("rebalance", 0) > 0
    assert f.select(pl.len()).collect().item() == n_orig + syn.height
    n_has = view(f, "real").filter(pl.col("has_imputed_version")).select(pl.len()).collect().item()
    assert n_has == modes["impute"]
    aug = view(f, "augmented").collect()
    assert aug.height == n_orig - n_has + modes["impute"] + modes["temporal_gap"]
    # no record is counted twice in the augmented view
    sources = aug.filter(pl.col("fill_mode") == "impute")["source_record_id"]
    assert not aug.filter(~pl.col("is_synthetic"))[ID_COL].is_in(sources.implode()).any()
    assert f.select(pl.col(ID_COL).n_unique()).collect().item() == n_orig + syn.height
    summary = json.loads((cfg.paths.tables_dir / "fill_summary.json").read_text())
    assert all(summary["invariants"]["checks"].values())


def test_imputed_copies_only_change_filled_columns(filled) -> None:
    cfg, _ = filled
    f = scan_filled(cfg)
    imp = view(f, "synthetic").filter(pl.col("fill_mode") == "impute").collect()
    orig = scan_thor(cfg).filter(pl.col(ID_COL).is_in(imp["source_record_id"].implode())).collect()
    src = {r[ID_COL]: r for r in orig.iter_rows(named=True)}
    derived = {"is_valid_coord", ID_COL, *FLAGS}
    for r in imp.iter_rows(named=True):
        s = src[r["source_record_id"]]
        filled_cols = set(r["filled_columns"].split(","))
        assert filled_cols, "an imputed copy must list what was generated"
        for c, v in s.items():
            if c in filled_cols or c in derived:
                continue
            assert r[c] == v, f"column {c} changed in imputed copy of {s[ID_COL]}"
        for c in filled_cols:
            # missing in the source, or derived from a column that was (the unit weight is 0,
            # not null, on a record without a weapon type)
            source = cfg.synth.derived_columns.get(c, c)
            assert s[source] is None or c in (cfg.ingest.lat_column, cfg.ingest.lon_column)
            assert r[c] is not None
    # missing-weapon-class copies really got a class
    wc = imp.filter(pl.col("filled_columns").str.contains("WEAPONTYPECLASS"))
    assert wc.height > 0 and wc["WEAPONTYPECLASS"].is_not_null().all()


def test_temporal_rows_land_in_flagged_gaps(filled) -> None:
    cfg, gen = filled
    plan = pl.read_csv(cfg.paths.tables_dir / "fill_gap_plan.csv")
    tg = view(scan_filled(cfg), "synthetic").filter(pl.col("fill_mode") == "temporal_gap").collect()
    gap_months = set(zip(plan["year"], plan["month"], strict=True))
    got = set(zip(tg["year"].cast(pl.Int64), tg["month"].cast(pl.Int64), strict=True))
    assert got <= gap_months
    assert tg.height == int(plan["n"].sum())
    assert tg["source_record_id"].is_null().all()
    assert (tg["campaign_phase"] != "out_of_range").all()
    # imputation calls passed the imputed columns, temporal/rebalance calls did not
    assert any(imp for _, imp in gen.calls) and any(not imp for _, imp in gen.calls)


def test_months_before_the_record_starts_are_reported_not_filled(filled) -> None:
    import datetime as dt

    cfg = filled[0].model_copy(deep=True)
    plan, _, left = fill.gap_plan(cfg)
    assert left.height == 0  # the fixture's gaps are all inside the record
    assert (1970, 3) in set(zip(plan["year"], plan["month"], strict=True))
    assert set(plan["cause"].unique()) == {"statistical"}

    cfg.ingest.gaps.coverage_start = dt.date(1970, 4, 1)  # now the empty month predates it
    plan, summary, left = fill.gap_plan(cfg)
    planned = set(zip(plan["year"], plan["month"], strict=True))
    assert (1970, 3) not in planned and (1971, 8) in planned
    assert not summary["gap"].str.starts_with("1970-03").any()
    alone = left.filter(pl.col("level") == "month")
    assert alone.select("year", "month", "cause").rows() == [(1970, 3, "out_of_coverage")]

    cfg.ingest.gaps.fill_out_of_coverage = True
    plan, _, left = fill.gap_plan(cfg)
    assert left.height == 0 and (1970, 3) in set(zip(plan["year"], plan["month"], strict=True))


def test_describe_on_augmented_view(filled) -> None:
    from thor_synth import describe

    cfg, _ = filled
    describe.run(cfg, force=True, view="augmented")
    out = cfg.paths.reports_dir / "views" / "augmented"
    by_month = pl.read_csv(out / "tables" / "records_by_month.csv")
    n_aug = view(scan_filled(cfg), "augmented").select(pl.len()).collect().item()
    assert by_month["records"].sum() == n_aug
    assert "view `augmented`" in (out / "descriptive.md").read_text(encoding="utf-8")


def test_fill_report_written(filled) -> None:
    cfg, _ = filled
    text = (cfg.paths.reports_dir / "synthetic.md").read_text(encoding="utf-8")
    assert "UXO" in text and "is_synthetic" in text
    assert "(a) Imputation" in text and "(b) Temporal gaps" in text


# --------------------------------------------------------------------------- real MOSTLY AI
@pytest.mark.slow
def test_mostly_ai_local_tiny_run(tmp_path) -> None:
    """Train a tiny generator in local mode, generate, TSTR, then impute with it."""
    from conftest import make_cfg

    from thor_synth import ingest

    cfg = make_cfg(tmp_path, "synth.sample_size=600", "fill.impute.max_rows_per_target=20")
    ingest.run(cfg, force=True)
    synth.run(cfg, force=True, quiet=True)
    d = cfg.paths.synth_dir
    syn = pl.read_parquet(d / "synthetic.parquet")
    train = pl.read_parquet(d / "train.parquet")
    assert syn.height == train.height
    assert set(model_columns(cfg)) <= set(syn.columns)
    assert (d / "generator.zip").stat().st_size > 10_000
    res = json.loads((cfg.paths.tables_dir / "synth_tstr.json").read_text())
    assert 0 <= res["TSTR"]["macro_f1"] <= 1
    gen = synth.load_generator(cfg, quiet=True)
    seed = to_model_frame(scan_thor(cfg).filter(~pl.col("is_valid_coord")).head(10).collect(), cfg)
    seed = seed.with_columns(pl.int_range(pl.len()).alias(SOURCE_ID))
    out = gen.conditional(seed, impute=[LATLON])
    assert out.height == 10 and out[LATLON].is_not_null().all()
    assert out[SOURCE_ID].to_list() == list(range(10))
    # several generations per seed row: every (record, draw) pair comes back once, and the
    # draws of one record are not all the same point
    many = synth.draw_many(gen, seed, [LATLON], draws=4, chunk_rows=25)
    assert many.height == 40 and many.select(SOURCE_ID, synth.DRAW).is_unique().all()
    assert many[LATLON].is_not_null().all()
    assert many.group_by(SOURCE_ID).agg(pl.col(LATLON).n_unique())[LATLON].max() > 1
    # sampling settings reach the engine
    cold = gen.sample(50, temperature=0.5, top_p=0.9)
    assert cold.height == 50 and set(model_columns(cfg)) <= set(cold.columns)
    fill.run(cfg, force=True, modes=["impute"], generator=gen, quiet=True)
    assert all(
        json.loads((cfg.paths.tables_dir / "fill_summary.json").read_text())["invariants"][
            "checks"
        ].values()
    )
