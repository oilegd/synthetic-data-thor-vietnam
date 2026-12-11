"""thor evaluate: metrics on known values, baselines, conformal sets, SDMetrics, end to end.

The generator is the ``FakeGenerator`` of ``test_synth_fill`` (it resamples training rows):
the tests check the bookkeeping and the metrics, not the quality of MOSTLY AI.
"""

from __future__ import annotations

import json
import math
from typing import ClassVar

import joblib
import numpy as np
import pandas as pd
import polars as pl
import pytest
from test_synth_fill import FakeGenerator
from typer.testing import CliRunner

from thor_synth import evaluate as E
from thor_synth import fill, ml, synth
from thor_synth.config import ImputationTask, Settings
from thor_synth.io import ID_COL, scan_thor
from thor_synth.synth import DRAW, LATLON, SOURCE_ID, to_model_frame


# =========================================================================== fixtures
@pytest.fixture(scope="module")
def prepared(trained: Settings) -> Settings:
    """Fixture store with an ml model, a train/holdout split, a 'synthetic' sample, a fill."""
    cfg = trained
    synth.make_split(cfg)
    gen = FakeGenerator(cfg, seed=1)
    n = pl.read_parquet(cfg.paths.synth_dir / "train.parquet").height
    gen.sample(n).write_parquet(cfg.paths.synth_dir / "synthetic.parquet")
    fill.run(cfg, force=True, generator=gen, quiet=True)
    return cfg


def _holdout_mf(cfg: Settings) -> pl.DataFrame:
    return to_model_frame(
        pl.read_parquet(cfg.paths.synth_dir / "holdout.parquet"),
        cfg,
        keep=[pl.col(ID_COL).alias(SOURCE_ID)],
    )


def _train_mf(cfg: Settings) -> pl.DataFrame:
    return to_model_frame(pl.read_parquet(cfg.paths.synth_dir / "train.parquet"), cfg)


# =========================================================================== metrics
def test_categorical_metrics_on_known_values() -> None:
    truth = pl.Series(["a", "a", "b", "c"])
    pred = pl.Series(["a", "b", "b", None])
    m = E.cat_metrics(truth, pred)
    assert m["n"] == 4
    assert m["predicted_share"] == pytest.approx(0.75)
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    # truth a .5 b .25 c .25; prediction (nulls dropped) a 1/3 b 2/3
    assert m["tvd"] == pytest.approx(0.5 * (1 / 6 + 5 / 12 + 1 / 4))
    assert E.tvd(truth, truth) == pytest.approx(0.0)


def test_distance_metrics_on_known_values() -> None:
    m = E.km_metrics([10, 10], [105, 105], [10, 11], [105, 105], within_km=25)
    assert m["n"] == 2 and m["predicted_share"] == 1.0
    assert m["median_km"] == pytest.approx(111.19 / 2, rel=1e-3)  # one exact, one 1 deg off
    assert m["share_within_km"] == pytest.approx(0.5)
    m = E.km_metrics([10], [105], [np.nan], [np.nan], within_km=25)
    assert m["predicted_share"] == 0.0 and "median_km" not in m


# =========================================================================== imputation baselines
def test_hot_deck_takes_donors_from_the_finest_stratum(ingested: Settings) -> None:
    train = pl.DataFrame(
        {
            "year": ["1966"] * 4 + ["1967"] * 2,
            "month": ["01"] * 4 + ["02"] * 2,
            "AIRCRAFT_ROOT": ["F4", "F4", "B52", "B52", "F4", "F4"],
            "TGTTYPE": ["BRIDGE", "BRIDGE", "ROAD", "ROAD", "TRUCKS", "TRUCKS"],
        }
    )
    test = pl.DataFrame(
        {
            "year": ["1966", "1966", "1967", "1970"],
            "month": ["01", "01", "02", "05"],
            "AIRCRAFT_ROOT": ["F4", "B52", "A1", "F4"],  # A1: no donor at the finest level
            "TGTTYPE": [None, None, None, None],
        },
        schema_overrides={"TGTTYPE": pl.String},
    )
    got = E.impute_hot_deck(train, test, ImputationTask(column="TGTTYPE"), ingested, seed=1)
    assert got.to_list()[:3] == ["BRIDGE", "ROAD", "TRUCKS"]
    assert got[3] in {"BRIDGE", "ROAD", "TRUCKS"}  # no stratum at all: any training donor


def test_masked_rows_hide_every_masked_column(prepared: Settings) -> None:
    task = prepared.evaluate.imputation.tasks[0]
    assert task.column == "WEAPONTYPECLASS" and len(task.hidden) == 3
    rows = E.masked_rows(prepared, _holdout_mf(prepared), task, seed=3)
    assert rows.height > 0
    for c in task.hidden:
        assert rows[c].null_count() == rows.height
    assert rows["__truth"].null_count() == 0


def test_mode_accuracy_is_the_share_of_the_most_frequent_class(prepared: Settings) -> None:
    train, task = _train_mf(prepared), ImputationTask(column="TGTCOUNTRY")
    test = E.masked_rows(prepared, _holdout_mf(prepared), task, seed=4)
    pred = E.impute_mode(train, test, task, prepared)
    top = pred[0]
    m = E.cat_metrics(test["__truth"], pred)
    assert m["accuracy"] == pytest.approx((test["__truth"] == top).mean())


def test_lightgbm_recovers_a_column_the_others_determine(prepared: Settings) -> None:
    """TGTTYPE made a function of TGTCOUNTRY: LightGBM must find it, the mode cannot."""
    rule = (pl.col("TGTCOUNTRY").fill_null("NONE") + "_T").alias("TGTTYPE")
    train = _train_mf(prepared).with_columns(rule)
    holdout = _holdout_mf(prepared).with_columns(rule)
    task = ImputationTask(column="TGTTYPE")
    test = E.masked_rows(prepared, holdout, task, seed=5)
    feats = test.drop(["__truth", SOURCE_ID])
    lgbm = E.cat_metrics(test["__truth"], E.impute_lightgbm(train, feats, task, prepared))
    mode = E.cat_metrics(test["__truth"], E.impute_mode(train, feats, task, prepared))
    assert lgbm["accuracy"] > 0.95
    assert lgbm["accuracy"] > mode["accuracy"] + 0.2


def test_lightgbm_baseline_stops_at_its_best_round(prepared: Settings) -> None:
    """Rows set aside choose the rounds: noise stops at once, a signal is still learned."""
    rng = np.random.default_rng(0)
    n = 2_000
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    params = E._lgb_params(prepared, objective="multiclass", num_class=4)
    assert params["min_sum_hessian_in_leaf"] >= 1 and params["lambda_l2"] > 0  # no blow-up
    noise = E._fit_lgb(params, X, rng.integers(0, 4, n).astype(np.int32), 200)
    assert noise.best_iteration <= 10  # nothing to learn: more rounds only fit the noise
    signal = (X["a"] > 0).to_numpy() * 2 + (X["b"] > 0).to_numpy() * 1
    fitted = E._fit_lgb(params, X, signal.astype(np.int32), 200)
    assert noise.best_iteration < fitted.best_iteration <= 200
    assert (np.asarray(fitted.predict(X)).argmax(axis=1) == signal).mean() > 0.97
    again = E._fit_lgb(params, X, signal.astype(np.int32), 200)
    assert again.best_iteration == fitted.best_iteration  # the same rows are set aside
    # too few rows to set any aside: every row, every round
    small = E._fit_lgb(params | {"min_data_in_leaf": 1}, X[:30], signal[:30].astype(np.int32), 7)
    assert small.current_iteration() == 7 and small.best_iteration == 0


def test_mice_recovers_coordinates_from_a_linear_signal(prepared: Settings) -> None:
    w = pl.col("NUMWEAPONSDELIVERED").fill_null(0).cast(pl.Float64)
    coords = pl.format("{},105.0", (10 + w / 100).round(5)).alias(LATLON)
    train = _train_mf(prepared).with_columns(coords)
    holdout = _holdout_mf(prepared).with_columns(coords)
    task = ImputationTask(column=LATLON)
    test = E.masked_rows(prepared, holdout, task, seed=6)
    feats = test.drop(["__truth", SOURCE_ID])
    mice = E._score(task, test, E.impute_mice(train, feats, task, prepared), prepared)
    mode = E._score(task, test, E.impute_mode(train, feats, task, prepared), prepared)
    assert mice["median_km"] < 5
    assert mice["median_km"] < mode["median_km"]
    assert E.impute_mice(train, feats, ImputationTask(column="TGTTYPE"), prepared) is None


def test_imputation_part_scores_every_task_and_method(prepared: Settings) -> None:
    res = E.imputation(prepared, FakeGenerator(prepared, seed=2))
    t = res["table"]
    ec = prepared.evaluate.imputation
    assert set(t["task"].unique()) == {task.column for task in ec.tasks}
    assert set(t["method"].unique()) == set(ec.methods)
    scored = t.filter(pl.col("accuracy").is_not_null())
    assert scored["accuracy"].is_between(0, 1).all()
    assert scored["tvd"].is_between(0, 1).all()
    latlon = t.filter((pl.col("task") == LATLON) & pl.col("median_km").is_not_null())
    assert set(latlon["method"]) == set(ec.methods)
    mice_cat = t.filter((pl.col("method") == "mice") & (pl.col("task") != LATLON))
    assert mice_cat["note"].str.contains("categorical").all()
    assert res["figure"].exists()
    # the two columns `thor fill` imputes are also scored on rows that resemble its records
    by_task = dict(t.group_by("task").agg(pl.col("design").unique().sort()).iter_rows())
    both = ["random", "structured"]
    assert by_task["WEAPONTYPECLASS"] == both and by_task[LATLON] == both
    assert by_task["TGTTYPE"] == ["random"] and by_task["MFUNC_DESC"] == ["random"]
    d = res["designs"]
    assert set(d["fill_target"].drop_nulls()) == {"missing_weapon_class", "invalid_coords"}
    for task in ("WEAPONTYPECLASS", LATLON):
        dist = dict(
            d.filter(pl.col("task") == task).select("design", "strata_distance").iter_rows()
        )
        assert dist["structured"] < dist["random"]
    # the generator is drawn as in the fill, and its agreement is scored against the truth
    assert res["draws"] == prepared.fill.impute.draws > 1
    a = res["agreement"]
    assert set(a["measure"].unique()) == {"impute_agreement", "impute_spread_km"}
    for (_, _, _), g in a.group_by("task", "design", "measure"):
        assert g["share"].sum() == pytest.approx(1.0)
    assert a.filter(pl.col("measure") == "impute_agreement")["accuracy"].is_between(0, 1).all()


def test_imputation_without_generator_skips_only_mostly_ai(prepared: Settings) -> None:
    res = E.imputation(prepared, None)
    t = res["table"]
    mostly = t.filter(pl.col("method").is_in(E.GENERATOR_METHODS))
    assert mostly.height > 0 and mostly["note"].str.contains("generator").all()
    assert t.filter(pl.col("method") == "lightgbm")["accuracy"].drop_nulls().len() > 0
    assert res["agreement"].height == 0


def test_structured_masking_resembles_the_population_it_is_given(prepared: Settings) -> None:
    """Known values are mostly in source A, the missing ones in B: the masked rows follow B."""
    cfg = prepared.model_copy(deep=True)
    cfg.evaluate.imputation.structured_strata = ["SOURCERECORD", "year"]
    cfg.evaluate.imputation.n_rows = 100
    n = 1000
    holdout = _holdout_mf(prepared).head(1)
    holdout = pl.concat([holdout] * n).with_columns(
        pl.int_range(pl.len(), dtype=pl.Int64).alias(SOURCE_ID),
        pl.Series("SOURCERECORD", ["A"] * 800 + ["B"] * 200),
        pl.Series("year", (["1966"] * 400 + ["1967"] * 400) + (["1970"] * 100 + ["1971"] * 100)),
        pl.lit("BRIDGE").alias("TGTTYPE"),
    )
    task = ImputationTask(column="TGTTYPE")
    want = pl.DataFrame(
        {
            "SOURCERECORD": ["A", "B", "B", "C"],
            "year": ["1966", "1970", "1971", "1972"],  # C / 1972 has no known holdout row
            "len": [10, 60, 20, 10],
            "share": [0.1, 0.6, 0.2, 0.1],
        }
    )
    random = E.masked_rows(cfg, holdout, task, seed=1)
    structured = E.masked_rows(cfg, holdout, task, seed=1, resemble=want)
    assert random.height == structured.height == 100
    assert structured[SOURCE_ID].n_unique() == 100 and structured["TGTTYPE"].null_count() == 100
    share = dict(
        structured.group_by("SOURCERECORD", "year")
        .len()
        .select(pl.concat_str("SOURCERECORD", "year"), pl.col("len") / 100)
        .iter_rows()
    )
    assert "A1967" not in share  # a stratum the population does not have is never drawn
    assert share["B1970"] == pytest.approx(0.6 / 0.9, abs=0.1)  # C cannot be drawn
    assert share["A1966"] == pytest.approx(0.1 / 0.9, abs=0.08)
    d_random = E.strata_distance(E.strata_shares(cfg, random), want)
    d_structured = E.strata_distance(E.strata_shares(cfg, structured), want)
    assert d_structured < 0.25 < d_random
    assert E.strata_distance(want, want) == 0.0
    # nothing to draw from: no rows, not an error
    nowhere = want.filter(pl.col("SOURCERECORD") == "C").with_columns(pl.lit(1.0).alias("share"))
    assert E.masked_rows(cfg, holdout, task, seed=1, resemble=nowhere).height == 0


def test_the_structured_design_follows_the_fill_target(prepared: Settings) -> None:
    ec = prepared.evaluate.imputation
    target = E.fill_target(prepared, ec.tasks[0])
    assert target is not None and target[0] == "missing_weapon_class"
    assert E.fill_target(prepared, ImputationTask(column=LATLON))[0] == "invalid_coords"  # type: ignore[index]
    assert E.fill_target(prepared, ImputationTask(column="TGTTYPE")) is None


def _judged(records: dict[int, list[str]], column: str, ok: dict[int, list[bool]] | None = None):
    rows = [
        {
            SOURCE_ID: i,
            DRAW: j,
            f"__gen_{column}": v,
            "__ok": True if ok is None else ok[i][j],
            "__acc": True if ok is None else ok[i][j],
        }
        for i, values in records.items()
        for j, v in enumerate(values)
    ]
    return pl.DataFrame(rows, schema_overrides={SOURCE_ID: pl.Int64, DRAW: pl.Int32})


def test_consensus_is_the_most_frequent_value_or_the_central_point(prepared: Settings) -> None:
    cat = _judged(
        {1: ["A", "B", "B", "C"], 2: ["C", "A", "A", "C"], 3: ["Z", "Z", "Z", "Z"]}, "TGTTYPE"
    )
    got = dict(E.consensus(prepared, cat, "TGTTYPE").iter_rows())
    assert got == {1: "B", 2: "C", 3: "Z"}  # a tie goes to the value drawn first

    num = _judged({1: [1, 2, 100, 3]}, "NUMWEAPONSDELIVERED")
    assert dict(E.consensus(prepared, num, "NUMWEAPONSDELIVERED").iter_rows()) == {1: 2.5}

    pts = {
        1: ["16.0,106.0", "16.1,106.0", "16.05,106.0", "20.0,100.0"],  # one far outlier
        2: ["10.0,105.0", "10.0,105.0", "12.0,107.0", "12.0,107.0"],
    }
    ok = {1: [True] * 4, 2: [False, False, True, True]}  # only the last two are in the country
    got = dict(E.consensus(prepared, _judged(pts, LATLON, ok), LATLON).iter_rows())
    assert got == {1: "16.05,106.0", 2: "12.0,107.0"}


def test_agreement_table_scores_the_stored_draw_within_each_band(prepared: Settings) -> None:
    task = ImputationTask(column="TGTTYPE")
    test = pl.DataFrame({"__truth": ["A", "A", "B", "B", "C", "C"]})
    records = pl.DataFrame(
        {
            "__stored": ["A", "X", "B", "B", "X", None],
            "impute_agreement": [0.1, 0.15, 0.9, 1.0, None, 0.5],
            "impute_spread_km": [None] * 6,
        },
        schema_overrides={"impute_spread_km": pl.Float64},
    )
    t = E.agreement_table(prepared, task, test, records)
    assert t["bin"].to_list() == ["0-0.2", "0.8-1"] and t["n"].to_list() == [2, 2]
    assert t["accuracy"].to_list() == [0.5, 1.0] and t["share"].to_list() == [0.5, 0.5]

    task = ImputationTask(column=LATLON)
    test = pl.DataFrame({"__truth": ["10.0,105.0"] * 4})
    records = pl.DataFrame(
        {
            "__stored": ["10.0,105.0", "10.1,105.0", "11.0,105.0", None],
            "impute_agreement": [None] * 4,
            "impute_spread_km": [2.0, 5.0, 300.0, 1.0],
        },
        schema_overrides={"impute_agreement": pl.Float64},
    )
    t = E.agreement_table(prepared, task, test, records)
    assert t["bin"].to_list() == ["0-10 km", "150 km and more"] and t["n"].to_list() == [2, 1]
    assert t["median_km"][0] == pytest.approx(111.19 / 20, rel=1e-3)
    assert t["share_within_km"].to_list() == [1.0, 0.0]
    numeric = ImputationTask(column="NUMWEAPONSDELIVERED")
    assert E.agreement_table(prepared, numeric, test, records).height == 0


# =========================================================================== gap backtest
def test_the_generator_never_sees_the_holdout_months(prepared: Settings) -> None:
    months = prepared.synth.backtest_months()
    assert months == [(1966, 9), (1968, 9), (1970, 9), (1972, 9)]
    held = [y * 100 + m for y, m in months]
    ym = pl.col("year").cast(pl.Int32) * 100 + pl.col("month").cast(pl.Int32)
    for name in ("train", "holdout"):
        split = pl.read_parquet(prepared.paths.synth_dir / f"{name}.parquet")
        assert split.height > 0 and split.filter(ym.is_in(held)).height == 0
    assert scan_thor(prepared).filter(ym.is_in(held)).select(pl.len()).collect().item() > 0
    with pytest.raises(ValueError):
        type(prepared.synth)(**{**prepared.synth.model_dump(), "holdout_months": ["1968-13"]})


def test_a_blanked_month_is_what_the_detector_would_see_had_it_been_lost(
    prepared: Settings,
) -> None:
    from thor_synth.ingest import detect_gaps

    real, _ = detect_gaps(prepared)
    lost, gaps = detect_gaps(prepared, blank=[(1968, 9)])
    pick = (pl.col("level") == "month") & (pl.col("year") == 1968) & (pl.col("month") == 9)
    before, after = real.filter(pick).row(0, named=True), lost.filter(pick).row(0, named=True)
    assert before["observed"] > 0 and not before["flagged"]
    assert after["observed"] == 0 and after["flagged"] and after["cause"] == "statistical"
    assert after["deficit"] == round(after["expected"]) > 0
    assert gaps.filter(pick).height == 1
    # the country cells of the month are emptied too, the other months keep their counts
    cells = lost.filter(
        (pl.col("level") != "month") & (pl.col("year") == 1968) & (pl.col("month") == 9)
    )
    assert cells.height > 0 and cells["observed"].sum() == 0
    same = (pl.col("year") != 1968) | (pl.col("month") != 9)
    assert lost.filter(same)["observed"].sum() == real.filter(same)["observed"].sum()


def test_month_similarity_on_known_samples(prepared: Settings) -> None:
    ic = prepared.ingest
    a = scan_thor(prepared).filter(pl.col("is_valid_coord")).head(60).collect()
    same = E.month_similarity(a, a, prepared, deg=0.5)
    assert same["tvd_mean"] == 0 and same["tvd_TGTCOUNTRY"] == 0
    assert same["cell_correlation"] == pytest.approx(1.0) and same["share_in_real_cells"] == 1.0
    moved = a.with_columns(
        pl.lit("NOWHERE").alias("TGTCOUNTRY"),
        (pl.col(ic.lon_column) + 20).alias(ic.lon_column),
        pl.lit(None, a.schema["TGTTYPE"]).alias("TGTTYPE"),
    )
    far = E.month_similarity(moved, a, prepared, deg=0.5)
    assert far["tvd_TGTCOUNTRY"] == 1.0 and far["share_in_real_cells"] == 0.0
    assert far["cell_correlation"] < 0
    # a column left blank is not the same as the recorded values
    assert far["tvd_TGTTYPE"] == pytest.approx(1 - a["TGTTYPE"].is_null().mean())
    assert E.binned_tvd(pl.Series([1, 2, 3, 4]), pl.Series([1, 2, 3, 4])) == 0
    # all of the sample in the top bin, which holds a quarter of the reference
    assert E.binned_tvd(pl.Series([100, 100]), pl.Series([1, 2, 3, 4])) == pytest.approx(0.75)
    assert E.binned_tvd(pl.Series([None, None], dtype=pl.Int64), pl.Series([1, 2])) == 1.0


def test_gap_backtest_compares_three_samples_with_the_real_month(prepared: Settings) -> None:
    res = E.gap_backtest(prepared, FakeGenerator(prepared, seed=3))
    assert res["months"] == ["1966-09", "1968-09", "1970-09", "1972-09"]
    vol = res["volume"]
    assert vol["month"].to_list() == res["months"]
    assert vol["detected_as_gap"].all() and (vol["real"] > 0).all()
    assert (vol["expected_by_detector"] > 0).all()
    t = res["table"].filter(pl.col("method").is_in(E.BACKTEST_METHODS))
    for (_month,), g in t.group_by("month"):
        assert set(g["method"]) == set(E.BACKTEST_METHODS)
        assert g["n"].n_unique() == 1 and g["n"][0] > 0  # the three samples have one size
    assert t["tvd_mean"].is_between(0, 1).all() and t["tvd_TGTCOUNTRY"].is_between(0, 1).all()
    s = res["summary"]
    assert set(s["method"]) == {*E.BACKTEST_METHODS, "real (reference)"}
    assert s.filter(pl.col("method") == "generator")["months"][0] == 4
    lines = E._backtest_lines(prepared, res)
    assert any("1968-09" in x for x in lines) and any("split_half" in x for x in lines)


def test_gap_backtest_is_skipped_when_it_cannot_be_honest(prepared: Settings, tmp_path) -> None:
    with pytest.raises(E.Skip, match="generator"):
        E.gap_backtest(prepared, None)
    cfg = prepared.model_copy(deep=True)
    cfg.synth.holdout_months = []
    with pytest.raises(E.Skip, match="holdout_months"):
        E.gap_backtest(cfg, FakeGenerator(prepared))
    # a generator that was trained on the months cannot be tested on them
    cfg = prepared.model_copy(deep=True)
    cfg.paths.processed_dir = tmp_path
    cfg.paths.synth_dir.mkdir(parents=True)
    scan_thor(prepared).filter(pl.col("year") == 1968).collect().write_parquet(
        cfg.paths.synth_dir / "train.parquet"
    )
    with pytest.raises(E.Skip, match="trained on the held-out months"):
        E.gap_backtest(cfg, FakeGenerator(prepared))


# =========================================================================== baselines
def test_baseline_samplers_keep_what_they_claim_and_nothing_else(prepared: Settings) -> None:
    from thor_synth import baselines

    train = _train_mf(prepared)
    n = 4000
    ind = baselines.sample("independent", train, prepared, n, seed=1)
    deck = baselines.sample("hot_deck", train, prepared, n, seed=1)
    assert ind.height == deck.height == n
    assert set(ind.columns) == set(deck.columns) == set(synth.model_columns(prepared))
    for df in (ind, deck):  # every value is one the training rows have
        for c in ("TGTCOUNTRY", "AIRCRAFT_ROOT", "year"):
            assert set(df[c].drop_nulls()) <= set(train[c].drop_nulls())
        assert E.tvd(train["TGTCOUNTRY"], df["TGTCOUNTRY"]) < 0.06  # marginals survive
    # derived columns follow their source, as for the trained generator
    pairs = set(train.select("WEAPONTYPE", "WEAPONTYPECLASS").unique().iter_rows())
    table = dict(
        synth.derivation(prepared, "WEAPONTYPE").select("WEAPONTYPE", "WEAPONTYPECLASS").iter_rows()
    )
    for t, c in deck.select("WEAPONTYPE", "WEAPONTYPECLASS").unique().iter_rows():
        assert table[t] == c
    assert pairs  # (the fixture has weapon types)

    def joint(df: pl.DataFrame) -> set[tuple]:
        return set(df.select("year", "month", "TGTCOUNTRY").unique().iter_rows())

    # the hot deck only produces (year, month, country) cells that exist; independent columns
    # produce cells that never occurred
    assert joint(deck) <= joint(train)
    assert len(joint(ind) - joint(train)) > 0
    with pytest.raises(ValueError, match="unknown baseline"):
        baselines.sample("copula", train, prepared, 10)


def test_baselines_part_scores_three_generators_alike(prepared: Settings) -> None:
    res = E.baseline_scores(prepared)
    t = res["table"]
    assert t["generator"].to_list() == ["mostly_ai", "independent", "hot_deck"]
    assert t["rows"].n_unique() == 1
    assert t["trtr_macro_f1"].n_unique() == 1  # one real-data reference for all three
    for c in ("macro_f1_ratio", "sd_quality", "column_shapes", "pair_trends", "new_row_synthesis"):
        assert t[c].is_not_null().all() and (t[c] >= 0).all(), c
    assert "qa_accuracy" not in t.columns  # mostlyai-qa is switched off in the fixture profile
    by = {r["generator"]: r for r in t.to_dicts()}
    # the stand-in generator of the tests resamples whole training rows: it copies, the
    # baselines do not, and it keeps the relations between columns that they destroy
    assert by["mostly_ai"]["new_row_synthesis"] < by["independent"]["new_row_synthesis"]
    assert by["mostly_ai"]["pair_trends"] > by["independent"]["pair_trends"]


def test_sampling_sensitivity_scores_every_setting(prepared: Settings) -> None:
    assert not prepared.evaluate.sampling.enabled  # opt-in: not part of a plain run
    assert "sampling" not in E.enabled_parts(prepared)
    cfg = prepared.model_copy(deep=True)
    cfg.evaluate.sampling.temperatures, cfg.evaluate.sampling.top_p = [0.5, 1.0], [1.0]
    cfg.evaluate.sampling.n_rows = 600

    class Tunable(FakeGenerator):
        """Colder sampling: more of the most frequent weapon type."""

        asked: ClassVar[list[tuple[float, float]]] = []

        def sample(self, size: int, temperature: float = 1.0, top_p: float = 1.0) -> pl.DataFrame:
            self.asked.append((temperature, top_p))
            out = super().sample(size)
            if temperature >= 1:
                return out
            top = out["WEAPONTYPE"].drop_nulls().mode().sort()[0]
            return out.with_columns(pl.lit(top).alias("WEAPONTYPE"))

    gen = synth.deriving(Tunable(cfg), cfg)
    t = E.sampling_sensitivity(cfg, gen)["table"]
    assert Tunable.asked == [(0.5, 1.0), (1.0, 1.0)]
    assert t.select("temperature", "top_p").rows() == [(0.5, 1.0), (1.0, 1.0)]
    cold, learned = t.to_dicts()
    assert cold["distinct_WEAPONTYPE"] == 1 < learned["distinct_WEAPONTYPE"]
    assert cold["column_shapes"] < learned["column_shapes"]
    # a generator without sampling settings is skipped, not an error
    with pytest.raises(E.Skip, match="no sampling settings"):
        E.sampling_sensitivity(cfg, synth.deriving(FakeGenerator(cfg), cfg))
    with pytest.raises(E.Skip, match="no trained generator"):
        E.sampling_sensitivity(cfg, None)


# =========================================================================== conformal
def _toy(n: int, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "x": rng.normal(size=n).astype("float32"),
            "k": pd.Categorical(rng.choice(list("abcd"), n), categories=list("abcd")),
        }
    )
    noise = rng.random(n) < 0.25
    y = (X["x"] > 0).astype(int) + X["k"].isin(["a", "b"]).astype(int) + noise
    return X, np.clip(y.to_numpy(), 0, 2).astype(np.int32)


def test_booster_classifier_gives_mapie_nominal_coverage() -> None:
    import lightgbm as lgb

    X, y = _toy(9000)
    b = lgb.train(
        {"objective": "multiclass", "num_class": 3, "verbose": -1, "seed": 0},
        lgb.Dataset(X[:3000], y[:3000]),
        60,
    )
    est = E.BoosterClassifier(b, 3)
    assert list(est.classes_) == [0, 1, 2] and est.n_features_in_ == 2
    sets = E.prediction_sets(est, X[3000:6000], y[3000:6000], X[6000:], [0.8, 0.9], "lac")
    assert sets.shape == (3000, 3, 2)
    for j, level in enumerate((0.8, 0.9)):
        s = E.set_stats(sets, y[6000:], j)
        assert s["coverage"] == pytest.approx(level, abs=0.03)
    assert (
        E.set_stats(sets, y[6000:], 1)["mean_set_size"]
        >= E.set_stats(sets, y[6000:], 0)["mean_set_size"]
    )


def test_own_lac_sets_match_mapie() -> None:
    import lightgbm as lgb

    X, y = _toy(9000)
    b = lgb.train(
        {"objective": "multiclass", "num_class": 3, "verbose": -1, "seed": 0},
        lgb.Dataset(X[:3000], y[:3000]),
        60,
    )
    est = E.BoosterClassifier(b, 3)
    levels = [0.8, 0.9]
    theirs = E.prediction_sets(est, X[3000:6000], y[3000:6000], X[6000:], levels, "lac")
    p_cal, p_te = est.predict_proba(X[3000:6000]), est.predict_proba(X[6000:])
    ours = E.lac_sets(p_te, E.lac_thresholds(p_cal, y[3000:6000], levels))
    assert ours.shape == theirs.shape and (ours == theirs).mean() > 0.999


def test_lac_quantile_is_the_conformal_rank() -> None:
    s = np.array([0.5, 0.1, 0.4, 0.2, 0.3, 0.9, 0.8, 0.7, 0.6])  # 9 scores
    assert E.lac_quantile(s, 0.8) == 0.8  # ceil(10 * 0.8) = 8th smallest
    assert E.lac_quantile(s, 0.9) == 0.9  # 9th smallest
    assert E.lac_quantile(s, 0.95) == math.inf  # would need a 10th: every class goes in
    assert E.lac_quantile(np.array([]), 0.9) == math.inf


def test_per_class_thresholds_cover_the_rare_class() -> None:
    # A model that never favours the rare class: 5% of rows, probability spread widely.
    rng = np.random.default_rng(0)
    n = 40_000
    y = (rng.random(n) < 0.05).astype(np.int64)
    p1 = np.where(y == 1, rng.beta(2, 5, n), rng.beta(1, 12, n))
    proba = np.c_[1 - p1, p1]
    cal, te = slice(0, n // 2), slice(n // 2, n)
    levels = [0.9]
    one = E.lac_sets(proba[te], E.lac_thresholds(proba[cal], y[cal], levels))
    per = E.lac_sets(
        proba[te], E.lac_thresholds(proba[cal], y[cal], levels, per_class=True, min_rows=50)
    )
    assert E.set_stats(one, y[te], 0)["coverage"] == pytest.approx(0.9, abs=0.01)
    assert E.lowest_class_coverage(one, y[te], 0, 50) < 0.3  # the rare class pays for the average
    assert E.lowest_class_coverage(per, y[te], 0, 50) == pytest.approx(0.9, abs=0.04)
    assert E.set_stats(per, y[te], 0)["mean_set_size"] > E.set_stats(one, y[te], 0)["mean_set_size"]
    # too few rows of a class: it keeps the common threshold
    few = E.lac_thresholds(proba[cal], y[cal], levels, per_class=True, min_rows=10**6)
    assert (few == E.lac_thresholds(proba[cal], y[cal], levels)).all()


def test_monthly_recalibration_follows_a_drift() -> None:
    # The model's confidence in the true class decays month by month: thresholds from an
    # early year under-cover later, thresholds from the months just before keep up.
    rng = np.random.default_rng(1)
    per_month, months = 400, 36
    month = np.repeat(np.arange(months) + 1971 * 12, per_month)
    y = rng.integers(0, 2, len(month))
    drift = np.repeat(np.linspace(0.0, 0.35, months), per_month)
    p_true = np.clip(rng.beta(8, 2, len(month)) - drift, 0.01, 0.99)
    proba = np.where(y[:, None] == np.arange(2)[None, :], p_true[:, None], 1 - p_true[:, None])
    test = month >= 1972 * 12
    first_year = month < 1972 * 12
    levels = [0.9]
    fixed = E.lac_sets(proba[test], E.lac_thresholds(proba[first_year], y[first_year], levels))
    sets, done = E.rolling_sets(proba, y, month, test, levels, 3, per_class=False, min_rows=50)
    assert done[test].all() and not done[~test].any()
    cov_fixed = E.set_stats(fixed, y[test], 0)["coverage"]
    cov_moving = E.set_stats(sets[done], y[done], 0)["coverage"]
    assert cov_fixed < 0.8 < cov_moving
    assert cov_moving == pytest.approx(0.9, abs=0.05)  # it lags the drift by a month or two
    # no month before the first one: nothing to calibrate on, the rows are left out
    _, none = E.rolling_sets(proba, y, month, month >= 0, levels, 3, False, 50)
    assert not none[month == month.min()].any()


def test_conformal_part_on_fixture(prepared: Settings) -> None:
    # The fixture is so small that the ml sample takes nearly every row; a smaller sample
    # leaves rows to calibrate on (in the real run the calibration rows are new to the model).
    cfg = prepared.model_copy(
        update={"ml": prepared.ml.model_copy(update={"sample_size": 500})}, deep=True
    )
    res = E.conformal(cfg)
    o = res["overall"]
    cc = cfg.evaluate.conformal
    fixed = o.filter(~pl.col("split").str.contains("recalibrated"))
    # MAPIE on both splits for every score, plus the per-class thresholds on both splits
    assert fixed.height == (2 * len(cc.scores) + 2) * len(cc.confidence_levels)
    assert set(o["thresholds"]) == {E.ONE, E.PER_CLASS}
    assert o["coverage"].is_between(0, 1).all()
    own, common = res["classes_with_own_threshold"], res["classes_on_common_threshold"]
    assert sorted(own + common) == sorted(joblib.load(ml.model_path(cfg))["spec"].classes)
    if res["rows"]["recalibrated_monthly"]:
        moving = o.filter(pl.col("split").str.contains("recalibrated"))
        assert moving.height == 2 * len(cc.confidence_levels)
        assert (moving["n"] == res["rows"]["recalibrated_monthly"]).all()
    assert (res["by_year"]["year"] >= cfg.ml.split.test_start_year).all()
    assert res["rows"]["calibration"] >= 50 and res["rows"]["test"] >= 50
    assert res["figure"].exists()


def test_conformal_skips_without_a_model(
    prepared: Settings, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ml, "model_path", lambda cfg: tmp_path / "missing.joblib")
    with pytest.raises(E.Skip, match="thor ml"):
        E.conformal(prepared)


# =========================================================================== spatial CV
def test_spatial_blocks_group_neighbours() -> None:
    lat = np.array([10.1, 10.9, 11.2, -0.5])
    lon = np.array([105.1, 105.8, 105.1, 100.2])
    g = E.spatial_blocks(lat, lon, 1.0)
    assert g[0] == g[1] and g[0] != g[2] and len(set(g.tolist())) == 3


def test_spatial_cv_holds_whole_blocks_out(prepared: Settings) -> None:
    res = E.spatial_cv(prepared)
    t = res["table"]
    sc = prepared.evaluate.spatial_cv
    assert t.height == 2 * sc.n_splits
    assert t["macro_f1"].is_between(0, 1).all()
    assert res["summary"].height == 2
    assert res["figure"].exists()


# =========================================================================== SDMetrics
def test_sdmetrics_runs_under_pandas_3(prepared: Settings) -> None:
    pytest.importorskip("sdmetrics")
    assert pd.__version__.startswith("3")
    res = E.sdmetrics_eval(prepared)
    assert 0 <= res["quality_score"] <= 1
    assert 0 <= res["diagnostic_score"] <= 1
    assert res["columns"].height > 0
    assert "Score (shared bins)" in res["pairs"].columns
    assert 0 <= res["quality_score_shared_bins"] <= 1
    pv = res["privacy"]
    for k in ("dcr_baseline_protection", "dcr_overfitting_protection", "new_row_synthesis"):
        assert pv[k] is not None and 0 <= pv[k] <= 1, pv.get(f"{k}_error")


def test_shared_bins_ignore_a_few_synthetic_outliers() -> None:
    """Per-table bins (SDMetrics' report) collapse on outliers; shared real bins do not."""
    pytest.importorskip("sdmetrics")
    from sdmetrics.reports import QualityReport

    rng = np.random.default_rng(0)
    n = 3000
    cat = rng.choice(["LAOS", "NORTH VIETNAM", "SOUTH VIETNAM"], n)
    lon = np.where(cat == "LAOS", 104.0, np.where(cat == "NORTH VIETNAM", 106.0, 107.5))
    real = pd.DataFrame({"C": pd.Series(cat, dtype=object), "LON": lon + rng.normal(0, 0.3, n)})
    syn = real.copy()
    syn.loc[:4, "LON"] = [95.0, 124.0, 123.0, 96.0, 125.0]  # 5 outliers in 3,000 rows
    meta = {
        "tables": {
            "t": {"columns": {"C": {"sdtype": "categorical"}, "LON": {"sdtype": "numerical"}}}
        }
    }
    q = QualityReport()
    q.generate({"t": real}, {"t": syn}, meta, verbose=False)
    pairs = pl.from_pandas(q.get_details("Column Pair Trends")).drop("Table", strict=False)
    rescored = E.shared_bin_scores(pairs, real, syn, {"LON"})
    row = rescored.row(0, named=True)
    assert row["Score"] < 0.8  # the report's per-table bins
    assert row["Score (shared bins)"] > 0.99


def test_sd_frame_keeps_text_as_object() -> None:
    mf = pl.DataFrame({"year": ["1966"], "LATLON": ["10.5,105.25"], "NUMWEAPONSDELIVERED": [4]})
    df = E._sd_frame(mf, {"NUMWEAPONSDELIVERED", "LAT", "LON"})
    assert df["year"].dtype == object
    assert df["LAT"].iloc[0] == pytest.approx(10.5) and df["LON"].iloc[0] == pytest.approx(105.25)


# =========================================================================== conformance, integrity
def test_conformance_flags_a_defect_the_generator_invents(prepared: Settings) -> None:
    path = prepared.paths.synth_dir / "synthetic.parquet"
    original = pl.read_parquet(path)
    try:  # a generator that puts a tenth of its targets at an impossible latitude
        bad = original.with_columns(
            pl.when(pl.int_range(pl.len()) % 10 == 0)
            .then(pl.lit("95.00000,105.00000"))
            .otherwise(LATLON)
            .alias(LATLON)
        )
        bad.write_parquet(path)
        res = E.conformance(prepared)
    finally:
        original.write_parquet(path)
    t = res["table"]
    row = t.filter(pl.col("check") == "validity.coords_physical").row(0, named=True)
    assert row["synthetic_share"] > row["real_share"] + 0.05
    assert "validity.coords_physical" in res["worse"]["check"].to_list()


def test_tonnage_is_compared_where_it_lies(prepared: Settings) -> None:
    """Same columns one by one, but the heavy loads moved to the wrong aircraft: tonnage is lost."""
    n = 1_000
    heavy = pl.int_range(pl.len()) % 10 == 0  # a tenth of the records: bombers
    real = pl.DataFrame({"i": range(n)}).select(
        pl.when(heavy).then(pl.lit("B52")).otherwise(pl.lit("F4")).alias("AIRCRAFT_ROOT"),
        pl.when(heavy).then(pl.lit("SACCOACT")).otherwise(None).alias("SOURCERECORD"),
        pl.when(heavy).then(pl.lit("GP_BOMB")).otherwise(pl.lit("GUN")).alias("WEAPONTYPECLASS"),
        pl.when(heavy).then(100).otherwise(4).alias("NUMWEAPONSDELIVERED"),
        pl.lit(500).alias("WEAPONTYPEWEIGHT"),
    )
    t = E.tonnage_by_group(real, real, prepared)
    assert t is not None and t["by"].to_list() == [
        "all records",
        "AIRCRAFT_ROOT",
        "AIRCRAFT_ROOT",
        "SOURCERECORD",
        "SOURCERECORD",
    ]
    whole = t.row(0, named=True)
    assert whole["real_tons_per_record"] == whole["synthetic_tons_per_record"] == pytest.approx(2.5)
    b52 = t.row(1, named=True)  # the group with the most real tonnage comes first
    assert (b52["value"], b52["real_record_share"], b52["real_tonnage_share"]) == ("B52", 0.1, 1.0)
    assert b52["real_tons_per_record"] == pytest.approx(25.0)  # 100 x 500 lb = 25 short tons
    assert t.row(3, named=True)["value"] == "SACCOACT" and t.row(4, named=True)["value"] == "(none)"

    # the generator keeps every column's distribution but gives the bombers the guns
    shuffled = real.with_columns(pl.col("WEAPONTYPECLASS").reverse())
    assert (
        shuffled["WEAPONTYPECLASS"]
        .value_counts()
        .sort("WEAPONTYPECLASS")
        .equals(real["WEAPONTYPECLASS"].value_counts().sort("WEAPONTYPECLASS"))
    )
    lost = E.tonnage_by_group(real, shuffled, prepared)
    assert lost is not None
    assert lost.row(0, named=True)["synthetic_tons_per_record"] < 0.2 * 2.5
    assert lost.row(1, named=True)["synthetic_record_share"] == 0.1  # as many bombers as before

    # a kind of record the generator never makes, and a sample without the columns
    none = E.tonnage_by_group(real, real.filter(pl.col("AIRCRAFT_ROOT") != "B52"), prepared)
    assert none is not None
    assert none.row(1, named=True)["synthetic_record_share"] == 0
    assert none.row(1, named=True)["synthetic_tons_per_record"] is None
    assert E.tonnage_by_group(real.drop("WEAPONTYPEWEIGHT"), real, prepared) is None

    res = E.conformance(prepared)  # the stage part carries the table and the two totals
    assert res["tonnage"].height >= 1 and set(res["tons_per_record"]) == {"real", "synthetic"}


def test_integrity_of_the_filled_store(prepared: Settings) -> None:
    res = E.integrity(prepared)
    assert res["result"] == "pass"
    assert all(res["checks"].values())


# =========================================================================== stage
def test_stage_end_to_end(prepared: Settings) -> None:
    res = E.run(prepared, force=True, generator=FakeGenerator(prepared, seed=3))
    assert res is not None
    assert {p: r["status"] for p, r in res.items()} == {
        "imputation": "done",
        "gap_backtest": "done",
        "conformal": res["conformal"]["status"],  # the fixture may lack calibration rows
        "spatial_cv": "done",
        "sdmetrics": "done",
        "baselines": "done",
        "conformance": "done",
        "integrity": "done",
    }
    assert res["conformal"]["status"] in ("done", "skipped")
    for p in E.outputs(prepared):
        assert p.exists()
    summary = json.loads((prepared.paths.tables_dir / "eval_summary.json").read_text())
    assert set(summary) == set(E.enabled_parts(prepared))
    text = (prepared.paths.reports_dir / "evaluation.md").read_text(encoding="utf-8")
    for heading in ("## Imputation", "## Gap filling: backtest", "## Spatial cross-validation",
                    "## What generators score that learn almost nothing",
                    "## SDMetrics", "## Conformance", "## Filled-store integrity",
                    "### Which rows are masked", "### Does the per-record agreement mean anything?",
                    "unexploded-ordnance"):  # fmt: skip
        assert heading in text
    for name in ("eval_imputation", "eval_imputation_designs", "eval_imputation_agreement",
                 "eval_gap_backtest", "eval_gap_backtest_volume", "eval_gap_backtest_summary"):  # fmt: skip
        assert (prepared.paths.tables_dir / f"{name}.csv").exists(), name
    assert summary["gap_backtest"]["summary"][0]["method"] == "generator"
    # up to date: a second run is skipped
    assert E.run(prepared) is None
    # --only reruns one part and keeps the others' last results in the report
    part = E.run(prepared, parts=["integrity"])
    assert part is not None and set(part) == set(E.enabled_parts(prepared))
    assert part["integrity"].get("cached") is None
    assert part["imputation"]["cached"] is True
    text = (prepared.paths.reports_dir / "evaluation.md").read_text(encoding="utf-8")
    assert "## Imputation" in text and "kept from an earlier run" in text
    summary = json.loads((prepared.paths.tables_dir / "eval_summary.json").read_text())
    assert set(summary) == set(E.enabled_parts(prepared))


def test_cli_rejects_an_unknown_part() -> None:
    from thor_synth.cli import app

    res = CliRunner().invoke(app, ["evaluate", "--only", "nonsense"])
    assert res.exit_code != 0
    assert "unknown parts" in res.output
