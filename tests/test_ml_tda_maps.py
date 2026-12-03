from __future__ import annotations

import datetime as dt
import json

import joblib
import numpy as np
import polars as pl
import pytest

from thor_synth import ml, tda
from thor_synth.ml import OTHER, build_xy


# --------------------------------------------------------------------------- ML
def test_ml_stage(ingested) -> None:
    ml.run(ingested, force=True)
    metrics = json.loads((ingested.paths.tables_dir / "ml_metrics.json").read_text())
    for split in ("time_split_test", "random_split_test"):
        assert 0.0 <= metrics[split]["macro_f1"] <= 1.0
        assert 0.0 <= metrics[split]["balanced_accuracy"] <= 1.0
    assert metrics["split_sizes"]["train"] > 0 and metrics["split_sizes"]["test"] > 0
    bundle = joblib.load(ml.model_path(ingested))
    assert set(bundle) >= {"model", "spec", "params"}
    assert (ingested.paths.figures_dir / "ml_shap_summary.png").exists()


def test_build_xy_handles_unseen_levels(ingested) -> None:
    spec = joblib.load(ml.model_path(ingested))["spec"]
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
            spec.target: ["NOT_A_CLASS"],
        }
    )
    X, y = build_xy(df, spec)
    assert list(X.columns) == spec.features
    assert X["TGTCOUNTRY"].iloc[0] == OTHER
    assert np.isnan(X["TGTLATDD_DDD_WGS84"].iloc[0])  # invalid coordinate masked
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
    if tda.FEATURE_BACKEND != "giotto-tda":
        pytest.skip("giotto-tda not available")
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
