"""Stage 4 - topological data analysis of where the bombs fell.

For every month the valid target coordinates are projected to UTM 48N (metres -> km),
de-duplicated on a grid, subsampled to at most ``tda.max_points`` with farthest-point
(maxmin) sampling and turned into a Vietoris-Rips filtration (giotto-ph ``ripser_parallel``
with edge collapse). H0 and H1 persistence diagrams are summarised as features:

* number of clusters at the significance scale (H0 bars that survive ``significance_km``),
* persistence entropy (H0, H1),
* Wasserstein and landscape amplitudes (H0, H1),
* number / total persistence of significant H1 loops (lifetime >= ``significance_km``).

Interpretation: H0 measures how *fragmented* the target set is (many separate clusters vs
one contiguous zone); H1 picks up rings and corridors that enclose empty space, e.g. the
road network of the Ho Chi Minh Trail bending around the Annamite range.

A Mapper graph (giotto-tda Mapper) is built on a sample with engineered features and
exported as interactive HTML. Optionally, a tiny LightGBM regression checks whether the
monthly topological features add predictive signal beyond simple counts.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from loguru import logger
from pyproj import Transformer
from scipy.stats import entropy as _entropy

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.io import (
    list_partitions,
    mark_stage,
    progress,
    rel,
    scan_partition,
    stage_done,
    stratified_sample,
    write_json,
    write_table,
)

STAGE = "tda"

# --------------------------------------------------------------------------- backends
try:  # giotto-ph: fast, multi-threaded Ripser with edge collapse (AGPLv3)
    from gph import ripser_parallel as _ripser_parallel

    PH_BACKEND = "giotto-ph"
except ImportError:  # pragma: no cover - fallback documented in docs/methodology.md
    _ripser_parallel = None
    PH_BACKEND = "ripser"

try:
    from gtda.diagrams import Amplitude, PersistenceEntropy

    FEATURE_BACKEND = "giotto-tda"
except Exception:  # pragma: no cover
    Amplitude = PersistenceEntropy = None
    FEATURE_BACKEND = "numpy"


def compute_persistence(X: np.ndarray, thresh: float, n_threads: int = -1) -> list[np.ndarray]:
    """Vietoris-Rips persistence (H0, H1) as a list of (n, 2) [birth, death] arrays."""
    if _ripser_parallel is not None:
        res = _ripser_parallel(X, maxdim=1, thresh=thresh, collapse_edges=True, n_threads=n_threads)
    else:  # pragma: no cover
        from ripser import ripser

        res = ripser(X, maxdim=1, thresh=thresh)
    return [np.asarray(d, dtype=float) for d in res["dgms"]]


def to_giotto(dgms: list[np.ndarray], infinity: float) -> np.ndarray:
    """giotto-tda layout: (1, n_points, 3) with columns [birth, death, dim]; inf -> ``infinity``."""
    rows = []
    for dim, d in enumerate(dgms):
        d = d.copy()
        d[~np.isfinite(d[:, 1]), 1] = infinity
        if len(d) == 0:  # keep the dimension present with one trivial point
            d = np.zeros((1, 2))
        rows.append(np.c_[d, np.full(len(d), dim)])
    return np.vstack(rows)[None]


def entropy_np(dg: np.ndarray, dim: int) -> float:
    life = dg[0][dg[0][:, 2] == dim]
    life = life[:, 1] - life[:, 0]
    return float(_entropy(life, base=2)) if life.sum() > 0 else -1.0


def wasserstein_amplitude_np(dg: np.ndarray, dim: int, p: float = 2.0) -> float:
    d = dg[0][dg[0][:, 2] == dim]
    return float(np.linalg.norm((d[:, 1] - d[:, 0]) / 2.0, ord=p))


def diagram_features(dgms: list[np.ndarray], thresh: float, sig: float) -> dict[str, float]:
    dg = to_giotto(dgms, thresh)
    out: dict[str, float] = {}
    if FEATURE_BACKEND == "giotto-tda":
        pe = PersistenceEntropy(nan_fill_value=-1.0).fit_transform(dg)[0]
        aw = Amplitude(metric="wasserstein", metric_params={"p": 2}).fit_transform(dg)[0]
        al = Amplitude(
            metric="landscape", metric_params={"p": 2, "n_layers": 1, "n_bins": 200}
        ).fit_transform(dg)[0]
    else:  # pragma: no cover
        pe = [entropy_np(dg, 0), entropy_np(dg, 1)]
        aw = [wasserstein_amplitude_np(dg, 0), wasserstein_amplitude_np(dg, 1)]
        al = [np.nan, np.nan]
    h0, h1 = dgms[0], dgms[1]
    death1 = np.where(np.isfinite(h1[:, 1]), h1[:, 1], thresh) if len(h1) else np.array([])
    life1 = (death1 - h1[:, 0]) if len(h1) else np.array([])
    death0 = np.where(np.isfinite(h0[:, 1]), h0[:, 1], np.inf)
    out.update(
        h0_entropy=float(pe[0]),
        h1_entropy=float(pe[1]),
        h0_amp_wasserstein=float(aw[0]),
        h1_amp_wasserstein=float(aw[1]),
        h0_amp_landscape=float(al[0]),
        h1_amp_landscape=float(al[1]),
        h0_clusters_at_sig=int((death0 > sig).sum()),  # components still separate at `sig` km
        h1_n_features=len(h1),
        h1_n_significant=int((life1 >= sig).sum()),
        h1_max_lifetime=float(life1.max()) if len(life1) else 0.0,
        h1_total_persistence=float(life1.sum()) if len(life1) else 0.0,
    )
    return out


# --------------------------------------------------------------------------- point clouds
_transformers: dict[str, Transformer] = {}


def project_km(lon: np.ndarray, lat: np.ndarray, crs: str) -> np.ndarray:
    tr = _transformers.setdefault(crs, Transformer.from_crs("EPSG:4326", crs, always_xy=True))
    x, y = tr.transform(lon, lat)
    return np.c_[np.asarray(x), np.asarray(y)] / 1000.0


def dedup_grid(X: np.ndarray, grid_km: float) -> np.ndarray:
    if grid_km <= 0 or len(X) == 0:
        return X
    keys = np.round(X / grid_km).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return X[np.sort(idx)]


def farthest_point_sampling(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Greedy maxmin landmark selection (deterministic given ``seed``); returns indices."""
    n = len(X)
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    idx = np.empty(k, dtype=np.int64)
    idx[0] = rng.integers(n)
    d = np.linalg.norm(X - X[idx[0]], axis=1)
    for i in range(1, k):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(X - X[idx[i]], axis=1))
    return idx


def month_cloud(cfg: Settings, lf: pl.LazyFrame, seed: int) -> tuple[np.ndarray, int, int, float]:
    """Projected, de-duplicated, subsampled point cloud of one month.

    Returns ``(points_km, n_valid_records, n_distinct_points, cover_km)`` where ``cover_km``
    is the covering radius of the sample (max distance from any distinct point to its
    nearest sampled point): the spatial resolution below which features are not reliable.
    """
    from scipy.spatial import cKDTree

    ic = cfg.ingest
    pts = lf.filter(pl.col("is_valid_coord")).select(ic.lon_column, ic.lat_column).collect()
    n_raw = pts.height
    if n_raw == 0:
        return np.empty((0, 2)), 0, 0, float("nan")
    A = project_km(pts[ic.lon_column].to_numpy(), pts[ic.lat_column].to_numpy(), cfg.tda.crs)
    A = dedup_grid(A, cfg.tda.dedup_grid_m / 1000.0)
    if cfg.tda.sampling == "fps":
        X = A[farthest_point_sampling(A, cfg.tda.max_points, seed)]
    elif len(A) > cfg.tda.max_points:
        X = A[np.random.default_rng(seed).choice(len(A), cfg.tda.max_points, replace=False)]
    else:
        X = A
    cover = float(cKDTree(X).query(A)[0].max())
    return X, n_raw, len(A), cover


def monthly_features(
    cfg: Settings,
) -> tuple[pl.DataFrame, dict[str, tuple[np.ndarray, list[np.ndarray]]]]:
    t = cfg.tda
    rows, keep = [], {}
    parts = list_partitions(cfg.paths.thor_dir)
    with progress() as prog:
        task = prog.add_task("monthly persistence", total=len(parts))
        for y, m, pdir in parts:
            prog.advance(task)
            X, n_raw, n_distinct, cover = month_cloud(
                cfg, scan_partition(pdir, y, m), cfg.seed + y * 100 + m
            )
            base = {
                "year": y,
                "month": m,
                "n_valid_records": n_raw,
                "n_distinct_points": n_distinct,
                "n_sampled": len(X),
                "fps_cover_km": cover,
            }
            if len(X) < t.min_points:
                rows.append(base)
                continue
            dgms = compute_persistence(X, t.max_edge_length_km, t.n_threads)
            rows.append({**base, **diagram_features(dgms, t.max_edge_length_km, t.significance_km)})
            keep[f"{y}-{m:02d}"] = (X, dgms)
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.date(pl.col("year"), pl.col("month"), 15).alias("date")
    )
    return df, keep


# --------------------------------------------------------------------------- figures
def fig_timeseries(df: pl.DataFrame, cfg: Settings, path: Path) -> Path:
    panels = [
        ("h0_clusters_at_sig", f"Clusters still separate at {cfg.tda.significance_km:g} km (H0)"),
        ("h0_entropy", "H0 persistence entropy (bits)"),
        ("h1_n_significant", f"Significant loops, lifetime >= {cfg.tda.significance_km:g} km (H1)"),
        ("h1_amp_wasserstein", "H1 Wasserstein amplitude (km)"),
    ]
    d = df.drop_nulls("h0_entropy").sort("date")
    dates = d["date"].to_list()
    lo, hi = min(dates) - dt.timedelta(days=20), max(dates) + dt.timedelta(days=20)
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(11, 10), sharex=True, gridspec_kw={"hspace": 0.38}
    )
    for ax, (col, title) in zip(axes, panels, strict=True):
        plotting.shade_phases(ax, cfg.phases, xmin=lo, xmax=hi, label=ax is axes[0])
        ax.plot(dates, d[col].to_list(), color=plotting.REAL_COLOR, lw=1.5, zorder=3)
        ax.scatter(dates, d[col].to_list(), s=8, color=plotting.REAL_COLOR, zorder=3)
        ax.set_title(title, fontsize=10.5, pad=24 if ax is axes[0] else 6)
        ax.set_xlim(lo, hi)
    y0, y1 = axes[0].get_ylim()
    axes[0].set_ylim(y0, y1 + 0.8 * (y1 - y0))  # headroom: phase labels sit above the line
    plotting.date_axis(axes[-1])
    fig.suptitle(
        "The shape of the target set, month by month",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="semibold",
        color=plotting.INK,
    )
    fig.text(
        0.01,
        0.945,
        f"Vietoris-Rips persistence on <= {cfg.tda.max_points:,} farthest-point samples of valid targets per month (UTM 48N)",
        color=plotting.INK2,
        fontsize=8.5,
    )
    return plotting.finish(fig, path)


def fig_examples(
    keep: dict[str, tuple[np.ndarray, list[np.ndarray]]],
    df: pl.DataFrame,
    cfg: Settings,
    path: Path,
) -> Path | None:
    if not keep:
        return None
    # densest month of each of the three longest phases: shows how the geography shifted
    d = df.drop_nulls("h1_n_significant").with_columns(
        pl.col("date")
        .map_elements(
            lambda x: next((p.id for p in cfg.phases.phases if p.start <= x <= p.end), None),
            return_dtype=pl.String,
        )
        .alias("phase")
    )
    longest = sorted(cfg.phases.phases, key=lambda p: (p.end - p.start).days, reverse=True)[:3]
    picks: list[str] = []
    for ph in sorted(longest, key=lambda p: p.start):
        sub = d.filter(pl.col("phase") == ph.id).sort("n_distinct_points", descending=True)
        for r in sub.iter_rows(named=True):
            k = f"{r['year']}-{r['month']:02d}"
            if k in keep:
                picks.append(k)
                break
    if not picks:
        return None
    fig, axes = plt.subplots(
        2, len(picks), figsize=(4.2 * len(picks), 8.4), gridspec_kw={"hspace": 0.35, "wspace": 0.3}
    )
    axes = np.atleast_2d(axes).reshape(2, len(picks))
    thr, sig = cfg.tda.max_edge_length_km, cfg.tda.significance_km
    for j, k in enumerate(picks):
        X, dgms = keep[k]
        ax = axes[0, j]
        ax.scatter(X[:, 0], X[:, 1], s=2, color=plotting.REAL_COLOR, alpha=0.7, linewidths=0)
        ax.set_aspect("equal")
        ax.grid(False)
        ph = next(
            (
                p.label
                for p in cfg.phases.phases
                if p.start <= dt.date(int(k[:4]), int(k[5:]), 15) <= p.end
            ),
            "",
        )
        ax.set_title(f"{k} ({ph}): {len(X):,} points", fontsize=10)
        ax.set_xlabel("UTM 48N easting (km)")
        ax.set_ylabel("northing (km)")
        ax = axes[1, j]
        for dim, color, lab in [(0, plotting.PALETTE[0], "H0"), (1, plotting.PALETTE[1], "H1")]:
            dg = dgms[dim].copy()
            dg[~np.isfinite(dg[:, 1]), 1] = thr
            ax.scatter(
                dg[:, 0], dg[:, 1], s=10, color=color, label=lab, alpha=0.8, linewidths=0, zorder=3
            )
        ax.plot([0, thr], [0, thr], color=plotting.AXIS, lw=0.8)
        ax.plot(
            [0, thr - sig],
            [sig, thr],
            color=plotting.INK2,
            lw=0.8,
            ls=(0, (3, 3)),
            label=f"lifetime = {sig:g} km",
        )
        ax.set_xlim(0, thr)
        ax.set_ylim(0, thr * 1.02)
        ax.set_xlabel("birth (km)")
        ax.set_ylabel("death (km)")
        ax.set_title("persistence diagram", fontsize=10)
        if j == len(picks) - 1:
            ax.legend(loc="lower right")
    fig.suptitle(
        "Example months: point cloud and persistence diagram",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="semibold",
        color=plotting.INK,
    )
    return plotting.finish(fig, path)


# --------------------------------------------------------------------------- Mapper
def _patch_giotto_mapper() -> None:
    """Make giotto-tda 0.6.2's Mapper work with scikit-learn >= 1.4.

    ``ListFeatureUnion.fit_transform`` calls ``FeatureUnion._parallel_func`` with the
    pre-1.4 signature ``(X, y, fit_params, func)``; scikit-learn now expects
    ``(X, y, func, routed_params)``. We supply empty routed params (we never pass fit
    params through the Mapper pipeline). See docs/methodology.md.
    """
    from gtda.mapper.utils import _list_feature_union as lfu
    from sklearn.pipeline import _fit_transform_one
    from sklearn.utils import Bunch

    if getattr(lfu.ListFeatureUnion.fit_transform, "_thor_patched", False):
        return

    def fit_transform(self, X, y=None, **fit_params):
        routed = {
            name: Bunch(fit_transform={}, fit={}, transform={}) for name, _, _ in self._iter()
        }
        results = self._parallel_func(X, y, _fit_transform_one, routed)
        if not results:
            return np.zeros((X.shape[0], 0))
        Xt, transformers = zip(*results, strict=True)
        self._update_transformer_list(transformers)
        return list(Xt)

    fit_transform._thor_patched = True  # type: ignore[attr-defined]
    lfu.ListFeatureUnion.fit_transform = fit_transform


def lens_time_northing(Z: np.ndarray) -> np.ndarray:
    """Mapper lens: standardised (time, northing) -> how activity moves north/south over time."""
    return Z[:, [2, 1]]


def mapper_graph(cfg: Settings) -> dict[str, Any]:
    import igraph as ig
    import plotly.graph_objects as go
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    _patch_giotto_mapper()
    from gtda.mapper import CubicalCover, make_mapper_pipeline

    mc = cfg.tda.mapper
    ic = cfg.ingest
    cols = [
        "MSNDATE",
        ic.lat_column,
        ic.lon_column,
        "campaign_phase",
        "TGTCOUNTRY",
        "WEAPONTYPECLASS",
        "NUMWEAPONSDELIVERED",
        "PERIODOFDAY",
    ]
    df = stratified_sample(
        cfg, mc.sample_size, columns=cols, where=pl.col("is_valid_coord"), seed=cfg.seed + 7
    )
    xy = project_km(df[ic.lon_column].to_numpy(), df[ic.lat_column].to_numpy(), cfg.tda.crs)
    t = (
        df.select(pl.col("MSNDATE").dt.year() + (pl.col("MSNDATE").dt.ordinal_day() - 1) / 365.25)
        .to_series()
        .to_numpy()
    )
    night = (df["PERIODOFDAY"] == "N").fill_null(False).to_numpy().astype(float)
    wpn = np.log1p(df["NUMWEAPONSDELIVERED"].fill_null(0).to_numpy().astype(float))
    feats = np.c_[xy[:, 0], xy[:, 1], t, wpn, night]
    Z = StandardScaler().fit_transform(feats)
    pipe = make_mapper_pipeline(
        filter_func=FunctionTransformer(lens_time_northing),  # lens = (time, northing)
        cover=CubicalCover(n_intervals=mc.n_intervals, overlap_frac=mc.overlap_frac),
        clusterer=DBSCAN(eps=mc.eps, min_samples=mc.min_samples),
        n_jobs=1,
    )
    g = pipe.fit_transform(Z)
    phase_idx = {p: i for i, p in enumerate(cfg.phases.ids)}
    ph = np.array([phase_idx.get(p, -1) for p in df["campaign_phase"].to_list()], dtype=float)
    countries = df["TGTCOUNTRY"].fill_null("?").to_numpy()
    wclass = df["WEAPONTYPECLASS"].fill_null("?").to_numpy()
    nodes = []
    for v in g.vs:
        el = np.asarray(v["node_elements"])
        vals, cnt = np.unique(countries[el], return_counts=True)
        wv, wc = np.unique(wclass[el], return_counts=True)
        nodes.append(
            {
                "size": len(el),
                "mean_phase": float(np.mean(ph[el])),
                "mean_year": float(np.mean(t[el])),
                "country": str(vals[cnt.argmax()]),
                "weapon": str(wv[wc.argmax()]),
                "lat": float(df[ic.lat_column].to_numpy()[el].mean()),
                "lon": float(df[ic.lon_column].to_numpy()[el].mean()),
            }
        )
    layout = (
        g.layout_fruchterman_reingold(
            seed=np.random.default_rng(cfg.seed).random((g.vcount(), 2)).tolist(), niter=1000
        )
        if g.vcount()
        else ig.Layout([])
    )
    pos = np.asarray(layout.coords) if g.vcount() else np.zeros((0, 2))
    labels = [cfg.phases.labels[p] for p in cfg.phases.ids]

    # interactive HTML (plotly): nodes coloured by mean campaign phase (ordinal -> sequential ramp)
    ex, ey = [], []
    for e in g.es:
        a, b = e.tuple
        ex += [pos[a, 0], pos[b, 0], None]
        ey += [pos[a, 1], pos[b, 1], None]
    colorscale = [[i / (len(plotting.SEQ_BLUE) - 1), c] for i, c in enumerate(plotting.SEQ_BLUE)]
    hover = [
        f"members: {n['size']}<br>mean date: {n['mean_year']:.2f}<br>phase: {labels[min(len(labels) - 1, max(0, round(n['mean_phase'])))]}<br>top country: {n['country']}<br>top weapon class: {n['weapon']}<br>centroid: {n['lat']:.2f}N {n['lon']:.2f}E"
        for n in nodes
    ]
    fig = go.Figure(
        [
            go.Scatter(
                x=ex,
                y=ey,
                mode="lines",
                line={"color": plotting.AXIS, "width": 1},
                hoverinfo="skip",
            ),
            go.Scatter(
                x=pos[:, 0],
                y=pos[:, 1],
                mode="markers",
                text=hover,
                hoverinfo="text",
                marker={
                    "size": [6 + 2.5 * math.sqrt(n["size"]) for n in nodes],
                    "color": [n["mean_phase"] for n in nodes],
                    "colorscale": colorscale,
                    "cmin": 0,
                    "cmax": len(labels) - 1,
                    "line": {"color": "white", "width": 1},
                    "colorbar": {
                        "title": "campaign phase",
                        "tickvals": list(range(len(labels))),
                        "ticktext": labels,
                    },
                },
            ),
        ]
    )
    fig.update_layout(
        title={
            "text": "Mapper graph of THOR targets (lens: time x northing; clusters: DBSCAN on space, time, load, night)",
            "x": 0.01,
        },
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis={"visible": False},
        yaxis={"visible": False},
        font={"family": "Segoe UI, system-ui, sans-serif", "color": plotting.INK},
        width=1100,
        height=800,
    )
    html = cfg.paths.maps_dir / "tda_mapper.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(html, include_plotlyjs="cdn")

    # static PNG for the README
    figm, ax = plt.subplots(figsize=(9, 7))
    for e in g.es:
        a, b = e.tuple
        ax.plot(pos[[a, b], 0], pos[[a, b], 1], color=plotting.AXIS, lw=0.8, zorder=1)
    sc = ax.scatter(
        pos[:, 0],
        pos[:, 1],
        s=[8 + 3 * n["size"] ** 0.75 for n in nodes],
        c=[n["mean_phase"] for n in nodes],
        cmap=plotting.SEQ_CMAP,
        vmin=-1,
        vmax=len(labels) - 1,
        edgecolors="white",
        linewidths=0.8,
        zorder=2,
    )
    ax.set_axis_off()
    cb = figm.colorbar(sc, ax=ax, fraction=0.035, pad=0.01, ticks=range(len(labels)))
    cb.ax.set_yticklabels(labels, fontsize=7.5)
    cb.outline.set_visible(False)
    ax.set_title("Mapper graph of target records, coloured by campaign phase", pad=16)
    png = plotting.finish(figm, cfg.paths.figures_dir / "tda_mapper.png")
    stats = {
        "nodes": g.vcount(),
        "edges": g.ecount(),
        "components": len(g.connected_components()) if g.vcount() else 0,
        "sample": df.height,
    }
    logger.info(
        f"mapper: {stats['nodes']} nodes, {stats['edges']} edges, {stats['components']} components"
    )
    return {"html": html, "png": png, **stats}


# --------------------------------------------------------------------------- does topology help?
def topology_regression(df: pl.DataFrame, cfg: Settings) -> dict[str, Any]:
    """Predict next month's log record count from (a) counts only, (b) counts + TDA features.

    ~120 monthly observations: this is a sanity check, not a forecasting model.
    """
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import TimeSeriesSplit

    tda_cols = [
        "h0_entropy",
        "h1_entropy",
        "h0_amp_wasserstein",
        "h1_amp_wasserstein",
        "h0_clusters_at_sig",
        "h1_n_significant",
        "h1_total_persistence",
    ]
    d = (
        df.sort("year", "month")
        .with_columns(
            pl.col("n_valid_records").log1p().alias("log_n"),
            pl.col("n_distinct_points").log1p().alias("log_distinct"),
        )
        .with_columns(
            pl.col("log_n").shift(-1).alias("target"),
            pl.col("log_n").shift(1).alias("log_n_lag1"),
        )
        .drop_nulls(["target", "log_n_lag1", *tda_cols])
    )
    base = ["log_n", "log_n_lag1", "log_distinct", "month"]
    y = d["target"].to_numpy()
    n_splits = min(cfg.tda.regression.n_splits, max(2, len(d) // 12))
    if len(d) < 24:
        return {"skipped": f"only {len(d)} usable months"}
    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 7,
        "min_child_samples": 5,
        "subsample": 0.8,
        "subsample_freq": 1,
        "random_state": cfg.seed,
        "verbose": -1,
    }
    res: dict[str, Any] = {"n_months": len(d), "n_splits": n_splits}
    for name, cols in [("counts_only", base), ("counts_plus_tda", base + tda_cols)]:
        X = d.select(cols).to_numpy()
        maes = []
        for tr, te in TimeSeriesSplit(n_splits=n_splits).split(X):
            m = lgb.LGBMRegressor(**params).fit(X[tr], y[tr])
            maes.append(mean_absolute_error(y[te], m.predict(X[te])))
        res[name] = {"mae_log": float(np.mean(maes)), "mae_log_per_fold": [float(v) for v in maes]}
    naive = []
    X0 = d["log_n"].to_numpy()
    for _, te in TimeSeriesSplit(n_splits=n_splits).split(X0):
        naive.append(mean_absolute_error(y[te], X0[te]))
    res["naive_last_month"] = {"mae_log": float(np.mean(naive))}
    logger.info(
        f"topology regression (MAE, log records): naive {res['naive_last_month']['mae_log']:.3f}, counts {res['counts_only']['mae_log']:.3f}, counts+TDA {res['counts_plus_tda']['mae_log']:.3f}"
    )
    return res


# --------------------------------------------------------------------------- driver
def outputs(cfg: Settings) -> list[Path]:
    return [
        cfg.paths.tables_dir / "tda_monthly_features.csv",
        cfg.paths.figures_dir / "tda_timeseries.png",
        cfg.paths.reports_dir / "tda.md",
    ]


def run(cfg: Settings, force: bool = False) -> None:
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return
    logger.info(f"TDA backends: persistence={PH_BACKEND}, features={FEATURE_BACKEND}")
    if PH_BACKEND != "giotto-ph":
        logger.warning(
            "giotto-ph unavailable: falling back to ripser (single-threaded, no edge collapse)"
        )
    df, keep = monthly_features(cfg)
    write_table(df, cfg.paths.tables_dir / "tda_monthly_features.csv")
    cfg.paths.tda_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cfg.paths.tda_dir / "monthly_features.parquet")
    np.savez_compressed(
        cfg.paths.tda_dir / "diagrams.npz",
        **{f"{k}_H{i}": d for k, (_, dg) in keep.items() for i, d in enumerate(dg)},
    )
    figs = {"ts": fig_timeseries(df, cfg, cfg.paths.figures_dir / "tda_timeseries.png")}
    ex = fig_examples(keep, df, cfg, cfg.paths.figures_dir / "tda_examples.png")
    if ex:
        figs["examples"] = ex
    mapper = mapper_graph(cfg)
    reg = topology_regression(df, cfg) if cfg.tda.regression.enabled else {"skipped": "disabled"}
    summary = {
        "backends": {"persistence": PH_BACKEND, "features": FEATURE_BACKEND},
        "months": df.height,
        "months_with_diagrams": len(keep),
        "mapper": {k: v for k, v in mapper.items() if k not in ("html", "png")},
        "regression": reg,
    }
    write_json(summary, cfg.paths.tables_dir / "tda_summary.json")
    _write_report(cfg, df, figs, mapper, reg)
    mark_stage(cfg, STAGE, ["tda"])
    logger.info(f"tda done: {len(keep)} monthly diagrams, Mapper {mapper['nodes']} nodes")


def _write_report(
    cfg: Settings,
    df: pl.DataFrame,
    figs: dict[str, Path],
    mapper: dict[str, Any],
    reg: dict[str, Any],
) -> None:
    rep = cfg.paths.reports_dir
    d = df.drop_nulls("h1_n_significant")
    top = (
        d.sort("h1_n_significant", descending=True)
        .head(5)
        .select(
            "year",
            "month",
            "n_valid_records",
            "h0_clusters_at_sig",
            "h1_n_significant",
            "h1_max_lifetime",
        )
    )
    lines = [
        "# Topological data analysis",
        "",
        f"Backends: persistence `{PH_BACKEND}`, features `{FEATURE_BACKEND}`. For each of {len(d)} months the valid target "
        f"coordinates were projected to {cfg.tda.crs}, snapped to a {cfg.tda.dedup_grid_m:g} m grid, reduced to at most "
        f"{cfg.tda.max_points:,} points by {cfg.tda.sampling.upper()} sampling and filtered with a Vietoris-Rips complex up to "
        f"{cfg.tda.max_edge_length_km:g} km (H0 and H1).",
        "",
        f"![timeseries]({rel(figs['ts'], rep)})",
        "",
        "How to read it: **H0 clusters** count groups of targets that stay separate at the significance scale "
        f"({cfg.tda.significance_km:g} km). High values mean bombing was spread over many disconnected areas; low values mean one or a few contiguous zones. "
        "**H1 loops** are rings of targets around empty space, such as corridors along road networks (the Ho Chi Minh Trail in Laos) "
        "bending around terrain. Entropy summarises how evenly the persistence is spread across features.",
        "",
        "Months with the most significant loops:",
        "",
        "| year | month | valid records | H0 clusters | significant H1 | longest H1 (km) |",
        "|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {r[0]} | {r[1]} | {r[2]:,} | {r[3]} | {r[4]} | {r[5]:.1f} |"
            for r in top.iter_rows()
        ],
        "",
    ]
    if "examples" in figs:
        lines += [f"![examples]({rel(figs['examples'], rep)})", ""]
    lines += [
        "## Mapper",
        "",
        f"Interactive graph: [`{rel(mapper['html'], rep)}`]({rel(mapper['html'], rep)}) ({mapper['nodes']} nodes, {mapper['edges']} edges, "
        f"{mapper['components']} connected components, {mapper['sample']:,} sampled records). Lens = (time, northing); "
        "clusters = DBSCAN on standardised (easting, northing, time, log weapons, night flag).",
        "",
        f"![mapper]({rel(mapper['png'], rep)})",
        "",
        "## Does topology add signal beyond counts?",
        "",
    ]
    if "skipped" in reg:
        lines.append(f"Skipped: {reg['skipped']}.")
    else:
        lines += [
            f"Target: next month's log record count; {reg['n_months']} months, {reg['n_splits']}-fold time-series CV (MAE on log scale, lower is better).",
            "",
            "| model | MAE |",
            "|---|---:|",
            f"| naive (next = this month) | {reg['naive_last_month']['mae_log']:.3f} |",
            f"| LightGBM, counts only | {reg['counts_only']['mae_log']:.3f} |",
            f"| LightGBM, counts + TDA features | {reg['counts_plus_tda']['mae_log']:.3f} |",
            "",
            "With roughly a hundred monthly observations the difference between the two LightGBM rows is within "
            "fold-to-fold noise unless it is large; treat this as a sanity check, not evidence that topology forecasts activity.",
        ]
    (rep / "tda.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
