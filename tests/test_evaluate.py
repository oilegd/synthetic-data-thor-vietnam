"""thor evaluate: metrics on known values, baselines, conformal sets, SDMetrics, end to end.

The generator is the ``FakeGenerator`` of ``test_synth_fill`` (it resamples training rows):
the tests check the bookkeeping and the metrics, not the quality of MOSTLY AI.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import polars as pl
import pytest
from test_synth_fill import FakeGenerator
from typer.testing import CliRunner

from thor_synth import evaluate as E
from thor_synth import fill, ml, synth
from thor_synth.config import ImputationTask, Settings
from thor_synth.io import ID_COL
from thor_synth.synth import LATLON, SOURCE_ID, to_model_frame


# =========================================================================== fixtures
@pytest.fixture(scope="module")
def prepared(ingested: Settings) -> Settings:
    """Fixture store with an ml model, a train/holdout split, a 'synthetic' sample, a fill."""
    cfg = ingested
    ml.run(cfg)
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
    assert set(latlon["method"]) == {"mode", "hot_deck", "lightgbm", "mice", "mostly_ai"}
    mice_cat = t.filter((pl.col("method") == "mice") & (pl.col("task") != LATLON))
    assert mice_cat["note"].str.contains("categorical").all()
    assert res["figure"].exists()


def test_imputation_without_generator_skips_only_mostly_ai(prepared: Settings) -> None:
    t = E.imputation(prepared, None)["table"]
    mostly = t.filter(pl.col("method") == "mostly_ai")
    assert mostly["note"].str.contains("generator").all()
    assert t.filter(pl.col("method") == "lightgbm")["accuracy"].drop_nulls().len() > 0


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


def test_conformal_part_on_fixture(prepared: Settings) -> None:
    # The fixture is so small that the ml sample takes nearly every row; a smaller sample
    # leaves rows to calibrate on (in the real run the calibration rows are new to the model).
    cfg = prepared.model_copy(
        update={"ml": prepared.ml.model_copy(update={"sample_size": 500})}, deep=True
    )
    res = E.conformal(cfg)
    o = res["overall"]
    cc = cfg.evaluate.conformal
    assert o.height == 2 * len(cc.scores) * len(cc.confidence_levels)
    assert o["coverage"].is_between(0, 1).all()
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
        "conformal": res["conformal"]["status"],  # the fixture may lack calibration rows
        "spatial_cv": "done",
        "sdmetrics": "done",
        "conformance": "done",
        "integrity": "done",
    }
    assert res["conformal"]["status"] in ("done", "skipped")
    for p in E.outputs(prepared):
        assert p.exists()
    summary = json.loads((prepared.paths.tables_dir / "eval_summary.json").read_text())
    assert set(summary) == set(E.PARTS)
    text = (prepared.paths.reports_dir / "evaluation.md").read_text(encoding="utf-8")
    for heading in ("## Imputation", "## Spatial cross-validation", "## SDMetrics",
                    "## Conformance", "## Filled-store integrity", "unexploded-ordnance"):  # fmt: skip
        assert heading in text
    assert (prepared.paths.tables_dir / "eval_imputation.csv").exists()
    # up to date: a second run is skipped
    assert E.run(prepared) is None
    # --only reruns one part and keeps the others' last results in the report
    part = E.run(prepared, parts=["integrity"])
    assert part is not None and set(part) == set(E.PARTS)
    assert part["integrity"].get("cached") is None
    assert part["imputation"]["cached"] is True
    text = (prepared.paths.reports_dir / "evaluation.md").read_text(encoding="utf-8")
    assert "## Imputation" in text and "kept from an earlier run" in text
    summary = json.loads((prepared.paths.tables_dir / "eval_summary.json").read_text())
    assert set(summary) == set(E.PARTS)


def test_cli_rejects_an_unknown_part() -> None:
    from thor_synth.cli import app

    res = CliRunner().invoke(app, ["evaluate", "--only", "nonsense"])
    assert res.exit_code != 0
    assert "unknown parts" in res.output
