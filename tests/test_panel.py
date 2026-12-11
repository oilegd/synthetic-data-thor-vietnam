"""thor panel: PRIO-GRID and H3 cells, Gi* hotspots, Moran's I, forecast benchmark, stage."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import polars_h3 as plh3
import pytest

from thor_synth import panel as P
from thor_synth.config import PanelForecastCfg, Settings


def lattice(rows: int, cols: int, r0: int = 200, c0: int = 500) -> np.ndarray:
    """PRIO-GRID ids of a rows x cols block (row-major, south to north)."""
    return np.array(
        [(r0 + r) * P.PRIO_COLS + (c0 + c) + 1 for r in range(rows) for c in range(cols)]
    )


# --------------------------------------------------------------------------- grids
def test_prio_gid_known_values() -> None:
    df = pl.DataFrame(
        {
            "lat": [-89.75, -89.75, 89.75, 0.0, 21.0285],
            "lon": [-179.75, 179.75, 179.75, 0.0, 105.8542],  # last: Hanoi
        }
    )
    gid = df.select(P.prio_gid(pl.col("lat"), pl.col("lon")).alias("g"))["g"].to_list()
    # gid 1 is the south-west corner, 720 per row, 259,200 cells in all (PRIO-GRID v2)
    assert gid == [1, 720, 259_200, 180 * 720 + 360 + 1, 222 * 720 + 571 + 1]
    lat, lon = P.gid_centroid(np.array(gid))
    assert (lat[-1], lon[-1]) == (21.25, 105.75)
    assert (lat[0], lon[0]) == (-89.75, -179.75)


def test_prio_neighbors_queen() -> None:
    cells = lattice(3, 3)
    nb = P.prio_neighbors(cells)
    assert len(nb[4]) == 8  # centre
    assert len(nb[0]) == 3  # corner
    assert all(i in nb[j] for i, js in nb.items() for j in js)  # symmetric


def test_h3_cells_and_neighbours() -> None:
    hanoi = (
        pl.DataFrame({"lat": [21.0285], "lon": [105.8542]})
        .select(plh3.latlng_to_cell("lat", "lon", 5).alias("c"))
        .select(plh3.int_to_str("c"))
        .item()
    )
    assert hanoi == "85415cb7fffffff"
    centre = pl.DataFrame({"c": [plh3_cell(21.0, 105.8, 4)]}, schema={"c": pl.UInt64})
    disk = np.sort(centre.select(plh3.grid_disk("c", 2)).explode("c")["c"].to_numpy())
    nb = P.h3_neighbors(disk)
    i = int(np.searchsorted(disk, centre["c"][0]))
    assert len(disk) == 19 and len(nb[i]) == 6
    assert min(len(v) for v in nb.values()) == 3  # outer ring of a radius-2 disk
    assert all(i in nb[j] for i, js in nb.items() for j in js)


def plh3_cell(lat: float, lon: float, res: int) -> int:
    df = pl.DataFrame({"lat": [lat], "lon": [lon]})
    return int(df.select(plh3.latlng_to_cell("lat", "lon", res)).item())


# --------------------------------------------------------------------------- statistics
def test_gi_star_finds_a_planted_hotspot() -> None:
    rng = np.random.default_rng(0)
    n = 15
    cells = lattice(n, n)
    y = np.log1p(rng.poisson(1.0, n * n).astype(float))
    block = [(r, c) for r in range(6, 9) for c in range(6, 9)]
    for r, c in block:
        y[r * n + c] = np.log1p(40)
    w = P.weights(P.prio_neighbors(cells))
    gs = P.gi_star(y, w, permutations=9999, alpha=0.05, seed=1)
    hot = {(i // n, i % n) for i in np.flatnonzero(gs["cls"] == "hot")}
    near = {(r + dr, c + dc) for r, c in block for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
    assert (7, 7) in hot
    assert hot <= near, f"hot cells outside the planted block and its ring: {hot - near}"
    assert P.hot_regions(gs["cls"], w) == 1


def test_gi_star_no_cold_spots_from_ties_on_a_sparse_surface() -> None:
    """Zero cells among zero neighbours tie with most permutations: not significant."""
    rng = np.random.default_rng(4)
    cells = lattice(18, 18)
    y = np.zeros(len(cells))
    y[rng.choice(len(cells), 7, replace=False)] = np.log1p(rng.integers(1, 5, 7))
    gs = P.gi_star(y, P.weights(P.prio_neighbors(cells)), 999, 0.05, 0)
    assert (gs["cls"] == "cold").sum() == 0
    assert gs["p"][y == 0].min() > 0.05


def test_gi_star_skips_a_constant_surface() -> None:
    cells = lattice(4, 4)
    with pytest.raises(P.Skip):
        P.gi_star(np.zeros(16), P.weights(P.prio_neighbors(cells)), 99, 0.05, 0)


def test_moran_random_vs_smooth() -> None:
    n = 20
    w = P.weights(P.prio_neighbors(lattice(n, n)))
    rnd = P.moran(np.random.default_rng(1).normal(size=n * n), w, 999, 0)
    smooth = P.moran(np.repeat(np.arange(n, dtype=float), n), w, 999, 0)  # north-south gradient
    assert abs(rnd["I"]) < 0.1 and rnd["p_sim"] > 0.01
    assert smooth["I"] > 0.8 and smooth["p_sim"] <= 0.01


def test_partial_spearman_removes_a_common_driver() -> None:
    rng = np.random.default_rng(2)
    z = rng.normal(size=300)
    x, y = z + 0.3 * rng.normal(size=300), z + 0.3 * rng.normal(size=300)
    from scipy.stats import spearmanr

    assert spearmanr(x, y)[0] > 0.8
    r, p = P.partial_spearman(x, y, z)
    assert abs(r) < 0.2 and p > 0.01


def test_precision_at_k() -> None:
    y = np.array([5.0, 4.0, 3.0, 0.0, 9.0, 0.0])
    yhat = np.array([5.0, 0.0, 4.0, 3.0, 1.0, 2.0])
    g = np.array([1, 1, 1, 1, 2, 2])
    # month 1: true top-2 {0, 1}, predicted {0, 2} -> 0.5
    # month 2: one active cell (k shrinks to 1), predicted the inactive one -> 0
    assert P.precision_at_k(y, yhat, g, 2) == pytest.approx(0.25)
    assert P.precision_at_k(y, y, g, 2) == pytest.approx(1.0)


# --------------------------------------------------------------------------- forecast
def test_forecast_beats_persistence_on_an_autoregressive_panel(cfg: Settings) -> None:
    rng = np.random.default_rng(3)
    side, T = 8, 132  # 1965-01 .. 1975-12
    cells = lattice(side, side)
    base = rng.gamma(2.0, 2.0, side * side)
    season = 1 + 0.4 * np.sin(2 * np.pi * np.arange(T) / 12)
    Y = np.zeros((side * side, T))
    lam = base.copy()
    for t in range(T):
        lam = 0.6 * lam + 0.4 * base * season[t]
        Y[:, t] = rng.poisson(lam)
    c = cfg.model_copy(
        update={
            "panel": cfg.panel.model_copy(
                update={"forecast": PanelForecastCfg(rounds=400, early_stopping=30, top_k=10)}
            )
        },
        deep=True,
    )
    w = P.weights(P.prio_neighbors(cells))
    fc = P.forecast(c, Y, 1965 * 12, cells, w)
    m = {r["method"]: r for r in fc["table"].to_dicts()}
    assert set(m) == set(P.METHODS)
    assert m["lightgbm"]["mae"] < m["persistence"]["mae"]
    assert m["lightgbm"]["mae"] < m["seasonal"]["mae"]
    assert fc["rows"]["test"] == side * side * 48
    assert set(fc["by_year"]["year"].to_list()) == {1972, 1973, 1974, 1975}
    assert fc["unrecorded_months"] == []
    assert fc["records_by_test_year"][1972] == int(Y[:, 84:96].sum())

    # months without a single record are gaps in the record: not trained on, not scored
    Z = Y.copy()
    Z[:, 100:] = 0  # the record stops in 1973-05
    Z[:, 30] = 0  # and one month is lost in 1967
    fz = P.forecast(c, Z, 1965 * 12, cells, w)
    assert fz["rows"]["test"] == side * side * (100 - 84)
    assert fz["test_months"] == 16
    assert fz["unrecorded_months"][0] == "1967-07"
    assert fz["unrecorded_months"][1:] == [
        f"{1965 + m // 12}-{m % 12 + 1:02d}" for m in range(100, T)
    ]
    assert fz["rows"]["train"] == side * side * (72 - 12 - 1)  # 1966-1970, minus 1967-07
    assert set(fz["by_year"]["year"].to_list()) == {1972, 1973}
    assert fz["records_by_test_year"][1974] == 0
    assert P._month_list(fz["unrecorded_months"]) == "1967-07, 1973-05 to 1975-12"


def test_poisson_scores_on_known_values() -> None:
    from scipy.stats import poisson

    y = np.array([0.0, 3.0, 10.0, 2.0, 0.0])
    mu = np.array([0.4, 2.5, 4.0, 0.0, 0.0])
    # CRPS from its definition: sum over k of (F(k) - 1[k >= y])^2
    ks = np.arange(0, 400)
    by_hand = [
        float(np.sum((poisson.cdf(ks, m) - (ks >= v)) ** 2)) if m > 0 else abs(v)
        for v, m in zip(y, mu, strict=True)
    ]
    assert P.poisson_crps(y, mu) == pytest.approx(by_hand, abs=1e-9)
    assert P.poisson_crps(y, mu)[3] == 2.0  # no spread: the absolute error
    # the median of a small mean is 0; a mean of 0 is a forecast of exactly nothing
    assert P.poisson_quantile(np.array([0.4, 2.5, 0.0]), 0.5).tolist() == [0.0, 2.0, 0.0]
    lo, hi = np.array([1.0, 1.0, 1.0]), np.array([5.0, 5.0, 5.0])
    got = P.interval_score(np.array([3.0, 0.0, 7.0]), lo, hi, level=0.9)
    assert got.tolist() == pytest.approx([4.0, 4.0 + 20 * 1, 4.0 + 20 * 2])

    m = P.forecast_metrics(y, mu, np.zeros(5, dtype=int), k=2)
    assert m["mae"] == pytest.approx(np.mean(np.abs(y - np.array([0, 2, 4, 0, 0]))))
    assert m["mae_of_mean"] == pytest.approx(np.mean(np.abs(y - mu)))
    assert m["crps"] == pytest.approx(np.mean(by_hand))
    assert 0 <= m["interval_coverage"] <= 1
    # a sparse panel: the mean loses on absolute error to the same forecast's median
    rng = np.random.default_rng(0)
    truth = rng.poisson(0.3, 5000).astype(float)
    flat = np.full(5000, 0.3)
    s = P.forecast_metrics(truth, flat, np.zeros(5000, dtype=int), k=5)
    assert s["mae"] < s["mae_of_mean"]
    assert s["interval_coverage"] > 0.9 and s["crps"] < s["mae"]


def test_forecast_frame_uses_only_the_past() -> None:
    Y = np.arange(2 * 30, dtype=float).reshape(2, 30)
    w = P.weights({0: [1], 1: [0]}).sparse.tocsr().astype(float)
    F = P.forecast_frame(Y, 1965 * 12, w, [1, 12], np.zeros(2), np.zeros(2))
    X, names = F["X"], F["names"]
    first = (F["t"] == 12) & (F["cell"] == 0)
    row = X[first][0]
    assert row[names.index("lag1")] == Y[0, 11]
    assert row[names.index("lag12")] == Y[0, 0]
    assert row[names.index("splag1")] == Y[1, 11]
    assert row[names.index("past_mean")] == pytest.approx(Y[0, :12].mean())
    assert F["y"][first][0] == Y[0, 12]


def test_forecast_config_rejects_a_bad_split() -> None:
    with pytest.raises(ValueError, match="train_end_year"):
        PanelForecastCfg(train_end_year=1972, valid_year=1971)


# --------------------------------------------------------------------------- stage
def test_stage_end_to_end(ingested: Settings) -> None:
    res = P.run(ingested, force=True)
    assert res is not None
    for path in P.outputs(ingested):
        assert path.exists(), path
    prio = pl.read_parquet(ingested.paths.panel_dir / "prio_grid_month.parquet")
    h3 = pl.read_parquet(ingested.paths.panel_dir / "h3_month.parquet")
    n_valid = (
        pl.scan_parquet(ingested.paths.thor_dir, hive_partitioning=True)
        .filter(pl.col("is_valid_coord"))
        .select(pl.len())
        .collect()
        .item()
    )
    dropped = res["panels"]["duplicates_dropped"]
    assert prio["records"].sum() == h3["records"].sum() == n_valid - dropped
    lat, lon = P.gid_centroid(prio["gid"].to_numpy())
    assert np.allclose(lat, prio["lat"].to_numpy()) and np.allclose(lon, prio["lon"].to_numpy())
    summary = json.loads((ingested.paths.tables_dir / "panel_summary.json").read_text())
    assert {"panels", "hotspots", "moran", "tda_correlations", "forecast"} <= set(summary)
    assert {r["phase"] for r in summary["hotspots"]} == {p.id for p in ingested.phases.phases}
    text = (ingested.paths.reports_dir / "panel.md").read_text(encoding="utf-8")
    assert "unexploded-ordnance" in text and "## Hotspots per campaign phase" in text
    assert "Users" not in text  # no local paths in the report
    assert P.run(ingested) is None  # up to date
