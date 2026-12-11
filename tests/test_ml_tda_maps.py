from __future__ import annotations

import datetime as dt
import json

import joblib
import numpy as np
import pandas as pd
import polars as pl
import pytest

from thor_synth import ml, tda
from thor_synth.ml import OTHER, build_xy


# --------------------------------------------------------------------------- ML
def test_ml_stage(trained) -> None:
    ingested = trained
    metrics = json.loads((ingested.paths.tables_dir / "ml_metrics.json").read_text())
    for split in ("time_split_test", "random_split_test"):
        assert 0.0 <= metrics[split]["macro_f1"] <= 1.0
        assert 0.0 <= metrics[split]["balanced_accuracy"] <= 1.0
    assert metrics["split_sizes"]["train"] > 0 and metrics["split_sizes"]["test"] > 0
    bundle = joblib.load(ml.model_path(ingested))
    assert set(bundle) >= {"model", "spec", "params", "class_weights"}
    assert (ingested.paths.figures_dir / "ml_shap_summary.png").exists()
    # every weighting is tried, one fit leaves the added features out, one row is the scored model
    mc = ingested.ml
    rows = metrics["ablation"]
    assert metrics["class_weights"] == bundle["class_weights"]
    assert metrics["class_weights"] in mc.class_weights
    assert len(rows) == len(mc.class_weights) + 2
    assert rows[0]["features"] == len(metrics["features"]) - len(mc.ablation_features)
    scored = [r for r in rows if r["scored"]]
    assert len(scored) == 1 and scored[0]["class_weights"] == metrics["class_weights"]
    assert scored[0]["valid_macro_f1"] is None  # the validation year is part of its training rows
    assert scored[0]["test_macro_f1"] == metrics["time_split_test"]["macro_f1"]
    best = max(r["valid_macro_f1"] for r in rows[1:-1])
    assert metrics["time_split_valid"]["macro_f1"] == best
    assert scored[0]["trees"] == metrics["trees"] > 0
    # the three added features are in the model, the coordinate columns are still the only masked ones
    spec = bundle["spec"]
    assert {"NUMWEAPONSDELIVERED", "MFUNC_DESC", "SOURCERECORD"} <= set(spec.features)
    assert spec.coordinates == ["TGTLATDD_DDD_WGS84", "TGTLONDDD_DDD_WGS84"]
    shares = pl.read_csv(ingested.paths.tables_dir / "ml_source_by_split.csv")
    totals = shares.group_by("split").agg(pl.col("share").sum())["share"].to_list()
    assert totals == pytest.approx([1.0, 1.0, 1.0], abs=1e-3)  # the table is written rounded
    report = (ingested.paths.reports_dir / "ml.md").read_text(encoding="utf-8")
    assert "## What moved the result" in report
    assert "## The time split is nearly a split by source system" in report


def test_class_weights_on_known_counts() -> None:
    y = np.array([0] * 8 + [1] * 2)
    assert ml.class_weights(y, 3, "none") is None
    # two classes present: n / (2 * n_class); the absent class takes the largest weight
    assert ml.class_weights(y, 3, "balanced").tolist() == pytest.approx([0.625, 2.5, 2.5])
    assert ml.class_weights(y, 3, "sqrt").tolist() == pytest.approx(
        [0.625**0.5, 2.5**0.5, 2.5**0.5]
    )
    w = ml.class_weights(y, 3, "balanced")
    assert w[y].sum() == pytest.approx(len(y))  # balanced weights leave the total unchanged
    assert w[y][y == 0].sum() == pytest.approx(w[y][y == 1].sum())  # and give classes equal mass


def test_weights_help_the_rare_class() -> None:
    rng = np.random.default_rng(0)
    n = 6000
    x = rng.normal(size=n)
    rare = (x > 1.2) & (rng.random(n) < 0.35)  # rare, and never the likelier class anywhere
    X = pd.DataFrame({"x": x.astype("float32"), "noise": rng.normal(size=n).astype("float32")})
    y = rare.astype(np.int32)
    params = {"objective": "multiclass", "num_class": 2, "verbose": -1, "seed": 0}
    a, b, c = slice(0, 3000), slice(3000, 4500), slice(4500, n)
    recall = {}
    for scheme in ("none", "balanced"):
        m = ml.fit(X[a], y[a], X[b], y[b], params, 200, 20, ml.class_weights(y[a], 2, scheme))
        trees = m.best_iteration or 50
        full = ml.refit(X[:4500], y[:4500], params, trees, ml.class_weights(y[:4500], 2, scheme))
        assert full.current_iteration() == trees
        pred = ml.predict(full, X[c])
        recall[scheme] = float((pred[y[c] == 1] == 1).mean())
    assert recall["balanced"] > recall["none"]


def test_search_result_is_stored_and_used_again(
    trained, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = trained
    bundle = joblib.load(ml.model_path(cfg))
    spec = bundle["spec"]
    stored = json.loads(ml.params_path(cfg).read_text())
    assert set(stored) == {"signature", "params", "best_value", "trials"}
    assert stored["signature"]["features"] == spec.features
    assert {k: bundle["params"][k] for k in stored["params"]} == stored["params"]

    monkeypatch.setattr(ml, "params_path", lambda cfg: tmp_path / "ml_best_params.json")
    calls = []

    def fake_tune(X_tr, y_tr, X_va, y_va, params, cfg):
        calls.append(1)
        trials = pd.DataFrame({"number": [0], "value": [0.5]})
        return {"num_leaves": 17 + len(calls)}, 0.5, trials

    monkeypatch.setattr(ml, "tune", fake_tune)
    y = np.zeros(10, dtype=np.int32)
    args = (spec, None, y, None, y[:4], {"seed": 1})
    best, info = ml.tuned_params(cfg, *args)
    assert (best, info["reused"], len(calls)) == ({"seed": 1, "num_leaves": 18}, False, 1)
    assert (tmp_path / "ml_optuna_trials.csv").exists()
    best, info = ml.tuned_params(cfg, *args)  # same setup: the file answers
    assert (best, info["reused"], info["trials"], len(calls)) == (
        {"seed": 1, "num_leaves": 18},
        True,
        1,
        1,
    )
    # another setup (here: other rows) or reuse switched off: search again
    best, info = ml.tuned_params(cfg, spec, None, y[:7], None, y[:4], {"seed": 1})
    assert (best["num_leaves"], info["reused"], len(calls)) == (19, False, 2)
    off = cfg.model_copy(
        update={
            "ml": cfg.ml.model_copy(
                update={"optuna": cfg.ml.optuna.model_copy(update={"reuse": False})}
            )
        }
    )
    best, info = ml.tuned_params(off, spec, None, y[:7], None, y[:4], {"seed": 1})
    assert (best["num_leaves"], info["reused"], len(calls)) == (20, False, 3)


def test_build_xy_handles_unseen_levels(trained) -> None:
    spec = joblib.load(ml.model_path(trained))["spec"]
    df = pl.DataFrame(
        {
            "MSNDATE": [dt.date(1972, 5, 1)],
            "year": [1972],
            "month": [5],
            "is_valid_coord": [False],
            "TGTLATDD_DDD_WGS84": [16.0],
            "TGTLONDDD_DDD_WGS84": [106.0],
            "campaign_phase": ["freedom_train_linebacker_i"],
            "TGTCOUNTRY": ["ATLANTIS"],  # unseen level
            "TGTTYPE": [None],
            "AIRCRAFT_ROOT": ["F4"],
            "MILSERVICE": ["USAF"],
            "PERIODOFDAY": ["D"],
            "NUMWEAPONSDELIVERED": [4],
            spec.target: ["NOT_A_CLASS"],
        }
    )
    X, y = build_xy(df, spec)
    assert list(X.columns) == spec.features
    assert X["TGTCOUNTRY"].iloc[0] == OTHER
    assert np.isnan(X["TGTLATDD_DDD_WGS84"].iloc[0])  # invalid coordinate masked
    assert X["NUMWEAPONSDELIVERED"].iloc[0] == 4  # other numbers are not coordinates
    assert X["MFUNC_DESC"].isna().iloc[0]  # a feature the frame lacks is missing, not an error
    old = joblib.load(ml.model_path(trained))["spec"]
    del old.__dict__["coordinates"]  # a spec saved before the field existed masks every number
    assert np.isnan(build_xy(df, old)[0]["NUMWEAPONSDELIVERED"].iloc[0])
    assert y is not None and (
        y[0] == spec.classes.index(OTHER) if OTHER in spec.classes else y[0] == -1
    )


# --------------------------------------------------------------------------- TDA
def test_farthest_point_sampling_is_spread_and_deterministic() -> None:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (500, 2)), rng.normal(10, 0.1, (500, 2))])
    a = tda.farthest_point_sampling(X, 10, seed=1)
    b = tda.farthest_point_sampling(X, 10, seed=1)
    assert (a == b).all() and len(set(a.tolist())) == 10
    # both distant clusters must be represented
    assert (X[a, 0] < 5).any() and (X[a, 0] > 5).any()


def test_persistence_detects_a_ring() -> None:
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    ring = np.c_[50 * np.cos(t), 50 * np.sin(t)]  # radius 50 km
    dgms = tda.compute_persistence(ring, thresh=200)
    feats = tda.diagram_features(dgms, thresh=200, sig=25)
    assert feats["h1_n_significant"] == 1
    assert feats["h0_clusters_at_sig"] == 1
    assert feats["h1_max_lifetime"] > 50


def test_giotto_features_match_numpy_definitions() -> None:
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 100, (300, 2))
    dgms = tda.compute_persistence(X, thresh=100)
    dg = tda.to_giotto(dgms, 100)
    feats = tda.diagram_features(dgms, 100, 25)
    assert feats["h0_entropy"] == pytest.approx(tda.entropy_np(dg, 0), rel=1e-6)
    assert feats["h1_amp_wasserstein"] == pytest.approx(
        tda.wasserstein_amplitude_np(dg, 1), rel=1e-6
    )


def test_tda_stage(ingested) -> None:
    tda.run(ingested, force=True)
    df = pl.read_csv(ingested.paths.tables_dir / "tda_monthly_features.csv")
    assert {"h0_entropy", "h1_n_significant", "fps_cover_km"} <= set(df.columns)
    assert (ingested.paths.maps_dir / "tda_mapper.html").stat().st_size > 1000


# --------------------------------------------------------------------------- maps
def test_map_stage(ingested) -> None:
    import geopandas as gpd

    from thor_synth import maps
    from thor_synth.io import scan_thor

    maps.run(ingested, force=True)
    html = (ingested.paths.maps_dir / "targets_all_years.html").read_text(encoding="utf-8")
    assert "IntRangeSlider" in html and "DirectionalLink" in html
    g = gpd.read_parquet(ingested.paths.processed_dir / "geo" / "thor_targets.parquet")
    n_valid = scan_thor(ingested).filter(pl.col("is_valid_coord")).select(pl.len()).collect().item()
    assert len(g) == n_valid
    assert g.crs.to_string() == "OGC:CRS84"
    assert (ingested.paths.figures_dir / "density_by_phase.png").exists()
