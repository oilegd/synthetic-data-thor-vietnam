"""Cell-month panels, hotspots, spatial autocorrelation and a forecast benchmark.

``thor panel`` turns the record-level store into gridded panels and asks four questions:

* **Panels.** Valid target coordinates are counted per PRIO-GRID cell (0.5 degree, the
  ``gid`` numbering of Tollefsen, Strand & Buhaug 2012: row-major from the south-west corner
  of the globe, 720 columns) and per H3 cell (resolution ``panel.h3_resolution``) for every
  month, with records and tonnage. Copies flagged by ``thor quality`` (rule
  ``panel.drop_duplicates_rule``) are dropped first. Both panels are written to
  ``data/processed/panel/`` so they can be joined to PRIO-GRID covariates or other H3 data.
* **Hotspots.** Getis-Ord Gi* per campaign phase on log1p(activity) over the cells that were
  ever active, queen contiguity, two-sided conditional-permutation p-values and a
  Benjamini-Hochberg false-discovery-rate cut.
* **Moran's I.** Global Moran's I per phase on both grids (a check on the modifiable areal
  unit problem: does the clustering survive a change of zoning?) and per month on PRIO-GRID.
  The monthly Moran's I and the number of separate Gi* hotspot regions are set against the
  monthly topological features of ``thor tda``: two ways of asking how clustered the bombing
  was should broadly agree, and where they do not, the difference is informative.
* **Forecast benchmark.** Next-month records per PRIO-GRID cell with a LightGBM Poisson model
  (lags, rolling means, spatial lag, season) against persistence, seasonal and cell-mean
  baselines, scored on later years than it was trained on.

Historical analysis only: none of this is fit for unexploded-ordnance (UXO) clearance or any
real-world targeting or safety decision. Source: USAF THOR (data.mil).
"""

from __future__ import annotations

import datetime as dt
import math
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import polars_h3 as plh3
from loguru import logger
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import sparse
from scipy.stats import rankdata, spearmanr
from scipy.stats import t as student_t

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.describe import tonnage_expr
from thor_synth.io import ID_COL, mark_stage, rel, scan_thor, stage_done, write_json, write_table
from thor_synth.stages import Skip

STAGE = "panel"
PRIO_RES = 0.5
PRIO_COLS = 720  # 360 degrees / 0.5
HOT, COLD, NS = plotting.PALETTE[7], plotting.PALETTE[0], "#e4e4e4"
METHODS = ("lightgbm", "persistence", "roll3", "seasonal", "cell_mean", "zero")
METHOD_LABELS = {
    "lightgbm": "LightGBM (Poisson)",
    "persistence": "Persistence (last month)",
    "roll3": "Mean of the last 3 months",
    "seasonal": "Seasonal (same month last year)",
    "cell_mean": "Cell mean (training years)",
    "zero": "Always zero",
}
INTERVAL = 0.9  # central prediction interval scored by the interval score
DISCLAIMER = (
    "> **Not for operational use.** These panels, hotspots and forecasts describe a historical "
    "record with known errors. They must not be used for unexploded-ordnance (UXO) clearance or "
    "any real-world targeting or safety decision. Data: USAF Theater History of Operations "
    "(THOR), data.mil."
)


# --------------------------------------------------------------------------- grids
def prio_gid(lat: pl.Expr, lon: pl.Expr) -> pl.Expr:
    """PRIO-GRID cell id: 1 at the south-west corner (-90, -180), row-major, 720 columns."""
    row = ((lat + 90.0) / PRIO_RES).floor().cast(pl.Int64)
    col = ((lon + 180.0) / PRIO_RES).floor().cast(pl.Int64)
    return row * PRIO_COLS + col + 1


def gid_rowcol(gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(gid, dtype=np.int64) - 1
    return g // PRIO_COLS, g % PRIO_COLS


def gid_centroid(gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, c = gid_rowcol(gid)
    return -90.0 + (r + 0.5) * PRIO_RES, -180.0 + (c + 0.5) * PRIO_RES


def prio_neighbors(gids: np.ndarray) -> dict[int, list[int]]:
    """Queen contiguity among the given cells (positions into ``gids``)."""
    r, c = gid_rowcol(gids)
    index = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(r, c, strict=True))}
    out: dict[int, list[int]] = {}
    for i, (a, b) in enumerate(zip(r, c, strict=True)):
        out[i] = [
            index[(int(a) + dr, int(b) + dc)]
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr or dc) and (int(a) + dr, int(b) + dc) in index
        ]
    return out


def h3_neighbors(cells: np.ndarray) -> dict[int, list[int]]:
    """Ring-1 neighbours among the given H3 cells (positions into ``cells``)."""
    df = pl.DataFrame({"h3": pl.Series(cells, dtype=pl.UInt64)}).with_row_index("i")
    pairs = (
        df.with_columns(plh3.grid_disk("h3", 1).alias("nb"))
        .explode("nb")
        .filter(pl.col("nb") != pl.col("h3"))
        .join(df.rename({"h3": "nb", "i": "j"}), on="nb")
        .select("i", "j")
    )
    out: dict[int, list[int]] = {i: [] for i in range(len(cells))}
    for i, j in pairs.iter_rows():
        out[int(i)].append(int(j))
    return out


def weights(neighbors: dict[int, list[int]]) -> Any:
    from libpysal.weights import W

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # islands (isolated cells) are expected
        return W(neighbors, silence_warnings=True)


# --------------------------------------------------------------------------- statistics
def gi_star(y: np.ndarray, w: Any, permutations: int, alpha: float, seed: int) -> dict[str, Any]:
    """Getis-Ord Gi* with tie-aware two-sided permutation p-values and a Benjamini-Hochberg cut.

    The conditional permutations come from esda, the p-values are computed here from the
    kept simulations: p = 2 * min(P(sim >= obs), P(sim <= obs)), each with the usual +1.
    esda's folded p-value counts ties on one side only, so a cell of zeros surrounded by zeros
    (which ties with most permutations in a sparse month) came out as a significant cold spot;
    its ``alternative="two-sided"`` gave p = 0.007 to a planted hotspot with z = 11.5 (esda 2.10).
    """
    from esda import fdr
    from esda.getisord import G_Local

    if len(y) < 3 or float(np.std(y)) == 0.0:
        raise Skip("constant or too few values")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = G_Local(
            y.astype(float),
            w,
            transform="B",
            star=True,
            permutations=permutations,
            keep_simulations=True,
            n_jobs=1,
            seed=seed,
        )
    obs = np.asarray(g.Gs, dtype=float)[:, None]
    sims = np.asarray(g.rGs, dtype=float)
    eps = 1e-9 * np.maximum(np.abs(obs), 1e-12)  # the two code paths round differently
    hi = ((sims >= obs - eps).sum(axis=1) + 1) / (permutations + 1)
    lo = ((sims <= obs + eps).sum(axis=1) + 1) / (permutations + 1)
    p = np.minimum(1.0, 2.0 * np.minimum(hi, lo))
    z = np.asarray(g.Zs, dtype=float)
    thr = float(fdr(p, alpha))
    sig = p < thr
    cls = np.where(sig & (z > 0), "hot", np.where(sig & (z < 0), "cold", "ns"))
    return {"z": z, "p": p, "cls": cls, "fdr_p": thr if sig.any() else None}


def moran(y: np.ndarray, w: Any, permutations: int, seed: int) -> dict[str, float]:
    from esda.moran import Moran

    if len(y) < 3 or float(np.std(y)) == 0.0:
        return {"I": math.nan, "EI": math.nan, "z": math.nan, "p_sim": math.nan}
    np.random.seed(seed)  # noqa: NPY002 - esda.Moran draws its permutations from the global RNG
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Moran(y.astype(float), w, transformation="r", permutations=permutations)
    return {"I": float(m.I), "EI": float(m.EI), "z": float(m.z_sim), "p_sim": float(m.p_sim)}


def hot_regions(cls: np.ndarray, w: Any) -> int:
    """Connected groups of hot cells (queen/ring-1 contiguity)."""
    from scipy.sparse.csgraph import connected_components

    hot = np.flatnonzero(cls == "hot")
    if len(hot) == 0:
        return 0
    A = w.sparse.tocsr()[hot][:, hot]
    return int(connected_components(A, directed=False)[0])


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Spearman correlation of x and y with the ranks of z partialled out (t-test, n-3 df)."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0:
        return math.nan, math.nan
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = len(x) - 3
    if df < 1 or abs(r) >= 1:
        return r, math.nan
    t = r * math.sqrt(df / (1 - r * r))
    return r, float(2 * student_t.sf(abs(t), df))


# --------------------------------------------------------------------------- panels
def valid_records(cfg: Settings, rule: str | None) -> tuple[pl.LazyFrame, dict[str, Any]]:
    """Records with valid coordinates, minus the copies flagged by duplicate ``rule``.

    Shared with ``thor site``. Returns the lazy frame (all columns) and what was dropped.
    """
    lf = scan_thor(cfg).filter(pl.col("is_valid_coord"))
    info: dict[str, Any] = {"duplicates_rule": rule, "duplicates_dropped": 0}
    if rule:
        path = cfg.paths.quality_dir / "duplicates.parquet"
        if path.exists():
            dup = (
                pl.scan_parquet(path)
                .filter((pl.col("rule") == rule) & (pl.col("rank") > 1))
                .select(pl.col(ID_COL).cast(pl.Int64))
                .unique()
            )
            info["duplicates_dropped"] = int(
                lf.join(dup, on=ID_COL, how="semi").select(pl.len()).collect().item()
            )
            lf = lf.join(dup, on=ID_COL, how="anti")
        else:
            info["duplicates_rule"] = None
            logger.warning(
                f"{rel(path, cfg.paths.reports_dir)} not found (run `thor quality`); counting every record"
            )
    return lf, info


def _records(cfg: Settings) -> tuple[pl.LazyFrame, dict[str, Any]]:
    ic, pc = cfg.ingest, cfg.panel
    lf, info = valid_records(cfg, pc.drop_duplicates_rule)
    lat, lon = pl.col(ic.lat_column), pl.col(ic.lon_column)
    lf = lf.select(
        pl.col("year").cast(pl.Int32),
        pl.col("month").cast(pl.Int32),
        pl.col("campaign_phase"),
        prio_gid(lat, lon).alias("gid"),
        plh3.latlng_to_cell(ic.lat_column, ic.lon_column, pc.h3_resolution).alias("h3"),
        tonnage_expr(cfg),
    )
    return lf, info


def build(cfg: Settings) -> dict[str, Any]:
    """Aggregate the store once to (gid, h3, month, phase) and derive every panel from it."""
    lf, info = _records(cfg)
    base = (
        lf.group_by("gid", "h3", "year", "month", "campaign_phase")
        .agg(pl.len().alias("records"), pl.col("tons").sum().alias("tons"))
        .collect(engine="streaming")
    )
    if base.is_empty():
        raise Skip("no records with valid coordinates")
    agg = [pl.col("records").sum(), pl.col("tons").sum()]
    out: dict[str, Any] = {"info": info | {"records": int(base["records"].sum())}}
    for key in ("gid", "h3"):
        out[f"{key}_month"] = (
            base.group_by(key, "year", "month").agg(agg).sort(key, "year", "month")
        )
        out[f"{key}_phase"] = base.group_by(key, "campaign_phase").agg(agg)
        out[f"{key}_cells"] = np.sort(base[key].unique().to_numpy())
    ym = base.select((pl.col("year") * 12 + pl.col("month") - 1).alias("t"))["t"]
    out["t0"], out["T"] = int(ym.min()), int(ym.max() - ym.min() + 1)
    return out


def dense(
    sparse_df: pl.DataFrame, key: str, cells: np.ndarray, t0: int, T: int, value: str
) -> np.ndarray:
    """(cells x months) matrix with zeros where a cell had no records."""
    Y = np.zeros((len(cells), T))
    ci = np.searchsorted(cells, sparse_df[key].to_numpy())
    ti = (sparse_df["year"].to_numpy() * 12 + sparse_df["month"].to_numpy() - 1) - t0
    np.add.at(Y, (ci, ti), sparse_df[value].to_numpy().astype(float))
    return Y


def write_panels(cfg: Settings, p: dict[str, Any]) -> list[Path]:
    d = cfg.paths.panel_dir
    d.mkdir(parents=True, exist_ok=True)
    g = p["gid_month"]
    lat, lon = gid_centroid(g["gid"].to_numpy())
    r, c = gid_rowcol(g["gid"].to_numpy())
    prio = g.with_columns(
        pl.Series("row", r, dtype=pl.Int32),
        pl.Series("col", c, dtype=pl.Int32),
        pl.Series("lat", lat),
        pl.Series("lon", lon),
    ).select("gid", "row", "col", "lat", "lon", "year", "month", "records", "tons")
    h = (
        p["h3_month"]
        .with_columns(
            plh3.int_to_str("h3").alias("h3_id"),
            plh3.cell_to_lat("h3").alias("lat"),
            plh3.cell_to_lng("h3").alias("lon"),
        )
        .select("h3", "h3_id", "lat", "lon", "year", "month", "records", "tons")
    )
    paths = [d / "prio_grid_month.parquet", d / "h3_month.parquet"]
    prio.write_parquet(paths[0])
    h.write_parquet(paths[1])
    return paths


# --------------------------------------------------------------------------- parts
def _phase_vector(p: dict[str, Any], key: str, phase: str, value: str) -> np.ndarray:
    cells = p[f"{key}_cells"]
    d = p[f"{key}_phase"].filter(pl.col("campaign_phase") == phase)
    y = np.zeros(len(cells))
    y[np.searchsorted(cells, d[key].to_numpy())] = d[value].to_numpy()
    return y


def phase_stats(cfg: Settings, p: dict[str, Any], w: dict[str, Any]) -> dict[str, Any]:
    """Gi* hotspots (PRIO-GRID) and global Moran's I (PRIO-GRID and H3) per campaign phase."""
    pc = cfg.panel
    rows, moran_rows, maps = [], [], {}
    for k, ph in enumerate(cfg.phases.phases):
        raw = _phase_vector(p, "gid", ph.id, pc.measure)
        if raw.sum() == 0:
            rows.append({"phase": ph.id, "label": ph.label, "records": 0, "note": "no records"})
            continue
        y = np.log1p(raw)
        row: dict[str, Any] = {
            "phase": ph.id,
            "label": ph.label,
            "records": int(_phase_vector(p, "gid", ph.id, "records").sum()),
            "cells": len(y),
            "active_cells": int((raw > 0).sum()),
        }
        try:
            gs = gi_star(y, w["gid"], pc.permutations, pc.fdr_alpha, cfg.seed + k)
            hot = gs["cls"] == "hot"
            row |= {
                "hot_cells": int(hot.sum()),
                "cold_cells": int((gs["cls"] == "cold").sum()),
                "hot_regions": hot_regions(gs["cls"], w["gid"]),
                "fdr_p": gs["fdr_p"],
                "share_in_hot": float(raw[hot].sum() / raw.sum()),
                "hot_share_of_active": float(hot.sum() / max(1, (raw > 0).sum())),
            }
            maps[ph.id] = gs["cls"]
        except Skip as e:
            row["note"] = str(e)
        rows.append(row)
        for key in ("gid", "h3"):
            yk = np.log1p(_phase_vector(p, key, ph.id, pc.measure))
            m = moran(yk, w[key], pc.moran_permutations, cfg.seed + k)
            moran_rows.append(
                {"phase": ph.id, "grid": "prio_grid" if key == "gid" else f"h3_r{pc.h3_resolution}"}
                | {"cells": len(yk)}
                | m
            )
    return {
        "hotspots": pl.DataFrame(rows, infer_schema_length=None),
        "moran": pl.DataFrame(moran_rows, infer_schema_length=None),
        "maps": maps,
    }


def monthly_stats(cfg: Settings, Y: np.ndarray, t0: int, w: Any) -> pl.DataFrame:
    """Moran's I, Gi* hot cells and hot regions for every month on PRIO-GRID."""
    pc = cfg.panel
    rows = []
    for t in range(Y.shape[1]):
        year, month = divmod(t0 + t, 12)
        raw = Y[:, t]
        row: dict[str, Any] = {
            "year": year,
            "month": month + 1,
            "records": float(raw.sum()),
            "active_cells": int((raw > 0).sum()),
        }
        if row["active_cells"] >= 5:
            y = np.log1p(raw)
            m = moran(y, w, pc.moran_permutations, cfg.seed + t)
            row |= {"moran_i": m["I"], "moran_p": m["p_sim"]}
            try:
                gs = gi_star(y, w, pc.permutations, pc.fdr_alpha, cfg.seed + t)
                row |= {
                    "hot_cells": int((gs["cls"] == "hot").sum()),
                    "hot_regions": hot_regions(gs["cls"], w),
                }
            except Skip:
                pass
        rows.append(row)
    return (
        pl.DataFrame(rows, infer_schema_length=None)
        .with_columns(pl.col("records").log1p().alias("log_records"))
        .with_columns(pl.date("year", "month", 15).alias("date"))
    )


def tda_correlations(cfg: Settings, monthly: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Spearman correlations between the grid statistics and the TDA monthly features."""
    path = cfg.paths.tda_dir / "monthly_features.parquet"
    if not path.exists():
        raise Skip(f"{rel(path, cfg.paths.reports_dir)} not found (run `thor tda`)")
    tda = pl.read_parquet(path)
    feats = [f for f in cfg.panel.tda_features if f in tda.columns]
    if not feats:
        raise Skip(f"none of {cfg.panel.tda_features} in the TDA features")
    stats = [s for s in ("moran_i", "hot_regions", "hot_cells") if s in monthly.columns]
    d = monthly.join(tda.select("year", "month", *feats), on=["year", "month"], how="inner")
    d = d.with_columns(pl.col(pl.Float64).fill_nan(None))
    rows = []
    for s in stats:
        for f in feats:
            sub = d.select(s, f, "log_records").drop_nulls()
            if sub.height < 8:
                continue
            x, y, z = (sub[c].to_numpy().astype(float) for c in (s, f, "log_records"))
            rho, pv = spearmanr(x, y)
            prho, ppv = partial_spearman(x, y, z)
            rows.append(
                {
                    "grid_stat": s,
                    "tda_feature": f,
                    "months": sub.height,
                    "spearman": float(rho),
                    "p": float(pv),
                    "partial_spearman": prho,
                    "partial_p": ppv,
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None), d


# --------------------------------------------------------------------------- forecast
FEATURES_BASE = ("roll3", "roll12", "past_mean", "since_active", "splag1", "splag_roll3")


def forecast_frame(
    Y: np.ndarray,
    t0: int,
    w_row: sparse.csr_matrix,
    lags: list[int],
    lat: np.ndarray,
    lon: np.ndarray,
) -> dict[str, Any]:
    """Rows = (cell, month t); features use months before t only.

    Returns ``X``, ``y``, ``year``, ``t`` (month position), ``cell`` (row of ``Y``) and the
    feature ``names``. Rows start at month 12 so that every lag and the 12-month mean exist.
    """
    n, T = Y.shape
    L = max(12, *lags)
    cap = 24
    since = np.full((n, T), cap, dtype=float)
    for t in range(1, T):
        since[:, t] = np.where(Y[:, t - 1] > 0, 1, np.minimum(since[:, t - 1] + 1, cap))
    csum = np.concatenate([np.zeros((n, 1)), np.cumsum(Y, axis=1)], axis=1)
    names = [f"lag{k}" for k in lags] + [
        *FEATURES_BASE,
        "theater_lag1",
        "month_of_year",
        "lat",
        "lon",
    ]
    Xs, ys, years, ts = [], [], [], []
    for t in range(L, T):
        roll3 = Y[:, t - 3 : t].mean(axis=1)
        cols = [Y[:, t - k] for k in lags] + [
            roll3,
            Y[:, t - 12 : t].mean(axis=1),
            csum[:, t] / t,
            since[:, t],
            w_row @ Y[:, t - 1],
            w_row @ roll3,
            np.full(n, math.log1p(Y[:, t - 1].sum())),
            np.full(n, (t0 + t) % 12 + 1, dtype=float),
            lat,
            lon,
        ]
        Xs.append(np.column_stack(cols))
        ys.append(Y[:, t])
        years.append(np.full(n, (t0 + t) // 12))
        ts.append(np.full(n, t))
    return {
        "X": np.vstack(Xs),
        "y": np.concatenate(ys),
        "year": np.concatenate(years),
        "t": np.concatenate(ts),
        "cell": np.tile(np.arange(n), T - L),
        "names": names,
    }


def precision_at_k(y: np.ndarray, yhat: np.ndarray, groups: np.ndarray, k: int) -> float:
    """Mean over months of |predicted top-k cells & actual top-k cells| / k (active cells only)."""
    vals = []
    for g in np.unique(groups):
        i = groups == g
        yt, yp = y[i], yhat[i]
        kk = min(k, int((yt > 0).sum()))
        if kk == 0:
            continue
        top_true = set(np.argsort(-yt, kind="stable")[:kk])
        top_pred = set(np.argsort(-yp, kind="stable")[:kk])
        vals.append(len(top_true & top_pred) / kk)
    return float(np.mean(vals)) if vals else math.nan


def poisson_quantile(mu: np.ndarray, q: float) -> np.ndarray:
    """The ``q`` quantile of Poisson(mu); 0 where mu is 0 (a forecast of exactly nothing)."""
    from scipy.stats import poisson

    mu = np.clip(np.asarray(mu, dtype=float), 0, None)
    out = np.zeros_like(mu)
    pos = mu > 0
    out[pos] = poisson.ppf(q, mu[pos])
    return out


def poisson_crps(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Continuous ranked probability score of the forecast Poisson(mu) for the count ``y``.

    Closed form (Wei and Held 2014). For mu = 0 the forecast has no spread and the score is
    the absolute error, so CRPS and MAE are on one scale.
    """
    from scipy.special import ive
    from scipy.stats import poisson

    y = np.asarray(y, dtype=float)
    mu = np.clip(np.asarray(mu, dtype=float), 0, None)
    out = np.abs(y)
    pos = mu > 0
    m, v = mu[pos], y[pos]
    out[pos] = (
        (v - m) * (2 * poisson.cdf(v, m) - 1)
        + 2 * m * poisson.pmf(np.floor(v), m)
        - m * (ive(0, 2 * m) + ive(1, 2 * m))  # ive(n, x) = exp(-x) I_n(x)
    )
    return out


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, level: float) -> np.ndarray:
    """Width of the interval plus a penalty of 2 / (1 - level) per unit the count lies outside."""
    pen = 2 / (1 - level)
    return (hi - lo) + pen * np.clip(lo - y, 0, None) + pen * np.clip(y - hi, 0, None)


def forecast_metrics(y: np.ndarray, yhat: np.ndarray, t: np.ndarray, k: int) -> dict[str, float]:
    """Scores of a count forecast read as Poisson(yhat), as the VIEWS challenge scores them.

    Each score is taken from the part of the distribution it rewards: the absolute error
    from the median, the squared error and the Poisson deviance from the mean, the CRPS from
    the whole distribution, the interval score from its central 90% interval.
    """
    yhat = np.clip(yhat, 0, None)
    mu = np.clip(yhat, 1e-9, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    rho = spearmanr(y, yhat)[0] if np.std(y) > 0 and np.std(yhat) > 0 else math.nan
    a = (1 - INTERVAL) / 2
    lo, hi = poisson_quantile(yhat, a), poisson_quantile(yhat, 1 - a)
    return {
        "rows": len(y),
        "mae": float(np.mean(np.abs(y - poisson_quantile(yhat, 0.5)))),
        "mae_of_mean": float(np.mean(np.abs(y - yhat))),
        "rmse": float(np.sqrt(np.mean((y - yhat) ** 2))),
        "poisson_deviance": float(2 * np.mean(term - (y - mu))),
        "crps": float(np.mean(poisson_crps(y, yhat))),
        "interval_score": float(np.mean(interval_score(y, lo, hi, INTERVAL))),
        "interval_coverage": float(np.mean((y >= lo) & (y <= hi))),
        "spearman": float(rho),
        f"precision_at_{k}": precision_at_k(y, yhat, t, k),
    }


def forecast(cfg: Settings, Y: np.ndarray, t0: int, cells: np.ndarray, w: Any) -> dict[str, Any]:
    """LightGBM Poisson against five rules (:data:`METHODS`), on a time-ordered split.

    Early stopping on the validation year fixes the number of trees; the scored model is
    then fitted again on the training and validation years together.
    """
    import lightgbm as lgb

    fc = cfg.panel.forecast
    w_row = w.sparse.tocsr().astype(float)
    deg = np.asarray(w_row.sum(axis=1)).ravel()
    w_row = sparse.diags(np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)) @ w_row
    lat, lon = gid_centroid(cells)
    F = forecast_frame(Y, t0, w_row, fc.lags, lat, lon)
    X, y, year, t, cell, names = (F[k] for k in ("X", "y", "year", "t", "cell", "names"))
    # A month without a single record anywhere in the theatre is a gap in the record (lost
    # source data, or the end of the coordinates in late 1973), not a month without bombing:
    # it is neither a training target nor scored.
    recorded = Y.sum(axis=0) > 0
    keep = recorded[t]
    tr = keep & (year <= fc.train_end_year)
    va = keep & (year == fc.valid_year)
    te = keep & (year >= fc.test_start_year)
    gaps = [f"{(t0 + m) // 12}-{(t0 + m) % 12 + 1:02d}" for m in np.unique(t[~keep])]
    if min(tr.sum(), va.sum(), te.sum()) == 0 or y[tr].sum() == 0:
        raise Skip(
            f"need data in train (<= {fc.train_end_year}), validation ({fc.valid_year}) and test (>= {fc.test_start_year})"
        )
    params = {
        "objective": "poisson",
        "learning_rate": fc.learning_rate,
        "num_leaves": fc.num_leaves,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": cfg.seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 0,
        "verbose": -1,
    }
    dtr = lgb.Dataset(X[tr], y[tr], feature_name=names, free_raw_data=False)
    dva = lgb.Dataset(X[va], y[va], reference=dtr)
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=fc.rounds,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(fc.early_stopping, verbose=False)],
    )
    best = booster.best_iteration or fc.rounds
    # the validation year only chose the number of trees: the scored model also learns from it
    fit = tr | va
    booster = lgb.train(
        params, lgb.Dataset(X[fit], y[fit], feature_name=names), num_boost_round=best
    )
    fit_t = np.unique(t[fit])
    cell_mean = Y[:, fit_t].mean(axis=1)  # mean over the recorded training and validation months
    preds = {
        "lightgbm": booster.predict(X[te]),
        "persistence": Y[cell[te], t[te] - 1],
        "roll3": X[te, names.index("roll3")],
        "seasonal": Y[cell[te], t[te] - 12],
        "cell_mean": cell_mean[cell[te]],
        "zero": np.zeros(int(te.sum())),
    }
    rows, by_year = [], []
    for name in METHODS:
        rows.append({"method": name} | forecast_metrics(y[te], preds[name], t[te], fc.top_k))
        for yr in np.unique(year[te]):
            i = year[te] == yr
            by_year.append(
                {"method": name, "year": int(yr)}
                | forecast_metrics(y[te][i], preds[name][i], t[te][i], fc.top_k)
            )
    gain = booster.feature_importance("gain")
    imp = sorted(zip(names, (gain / gain.sum()).tolist(), strict=True), key=lambda r: -r[1])
    logger.info(
        "panel forecast MAE: "
        + ", ".join(f"{r['method']} {r['mae']:.2f}" for r in rows)
        + f" ({int(te.sum()):,} test cell-months, {best} trees)"
    )
    return {
        "table": pl.DataFrame(rows),
        "by_year": pl.DataFrame(by_year),
        "trees": int(best),
        "rows": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())},
        "test_months": len(np.unique(t[te])),
        "records_by_test_year": {
            int(yr): int(Y[:, [m for m in range(Y.shape[1]) if (t0 + m) // 12 == yr]].sum())
            for yr in range((t0 + Y.shape[1] - 1) // 12 + 1)
            if yr >= fc.test_start_year
        },
        "unrecorded_months": gaps,
        "importance": [{"feature": f, "gain_share": round(g, 4)} for f, g in imp],
    }


def _month_list(months: list[str]) -> str:
    """'1965-07, 1965-08, ...' with runs of consecutive months collapsed ('1974-01 to 1975-03')."""
    if not months:
        return "none"
    idx = [int(m[:4]) * 12 + int(m[5:]) - 1 for m in months]
    runs, start = [], 0
    for i in range(1, len(idx) + 1):
        if i == len(idx) or idx[i] != idx[i - 1] + 1:
            a, b = months[start], months[i - 1]
            runs.append(a if a == b else f"{a} to {b}")
            start = i
    return ", ".join(runs)


# --------------------------------------------------------------------------- figures
def _boundaries(cfg: Settings) -> Any:
    """Country outlines if `thor quality` already cached them (never downloads here)."""
    path = cfg.paths.external_dir / cfg.quality.boundaries.file
    if not path.exists():
        return None
    try:
        import geopandas as gpd
        import shapely

        e = cfg.maps.extent
        gdf = gpd.read_file(path)
        return gdf.clip(shapely.box(e.lon_min - 1, e.lat_min - 1, e.lon_max + 1, e.lat_max + 1))
    except Exception as ex:  # optional decoration
        logger.debug(f"boundaries not drawn: {ex}")
        return None


def fig_hotspots(cfg: Settings, cells: np.ndarray, ph: dict[str, Any], path: Path) -> Path | None:
    maps = ph["maps"]
    if not maps:
        return None
    e = cfg.maps.extent
    r0, r1 = math.floor((e.lat_min + 90) / PRIO_RES), math.ceil((e.lat_max + 90) / PRIO_RES)
    c0, c1 = math.floor((e.lon_min + 180) / PRIO_RES), math.ceil((e.lon_max + 180) / PRIO_RES)
    lat_edges = -90 + np.arange(r0, r1 + 1) * PRIO_RES
    lon_edges = -180 + np.arange(c0, c1 + 1) * PRIO_RES
    r, c = gid_rowcol(cells)
    inside = (r >= r0) & (r < r1) & (c >= c0) & (c < c1)
    border = _boundaries(cfg)
    table = {row["phase"]: row for row in ph["hotspots"].to_dicts()}
    ids = [p.id for p in cfg.phases.phases if p.id in maps]
    ncols = min(4, len(ids))
    nrows = math.ceil(len(ids) / ncols)
    aspect = 1 / math.cos(math.radians((e.lat_min + e.lat_max) / 2))
    ratio = (e.lat_max - e.lat_min) * aspect / (e.lon_max - e.lon_min)
    panel_w = 2.9
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_w * ncols, (panel_w * ratio + 0.6) * nrows + 0.9),
        squeeze=False,
    )
    cmap = ListedColormap([NS, COLD, HOT])
    code = {"ns": 0, "cold": 1, "hot": 2}
    for ax, pid in zip(axes.flat, ids, strict=False):
        arr = np.full((r1 - r0, c1 - c0), np.nan)
        cls = maps[pid]
        arr[r[inside] - r0, c[inside] - c0] = [code[v] for v in cls[inside]]
        ax.pcolormesh(
            lon_edges,
            lat_edges,
            np.ma.masked_invalid(arr),
            cmap=cmap,
            vmin=-0.5,
            vmax=2.5,
            edgecolors=plotting.SURFACE,
            linewidth=0.3,
        )
        if border is not None:
            border.boundary.plot(ax=ax, color=plotting.INK2, linewidth=0.35, zorder=3)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xlim(e.lon_min, e.lon_max)
        ax.set_ylim(e.lat_min, e.lat_max)
        ax.set_aspect(aspect)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        row = table[pid]
        ax.set_title(row["label"], fontsize=9.5, pad=15)
        plotting.subtitle(
            ax, f"{row.get('hot_cells', 0)} hot, {row.get('cold_cells', 0)} cold cells"
        )
    for ax in axes.flat[len(ids) :]:
        ax.set_visible(False)
    fig.legend(
        handles=[
            Patch(color=HOT, label="Hot spot (Gi* > 0, FDR 5%)"),
            Patch(color=COLD, label="Cold spot (Gi* < 0, FDR 5%)"),
            Patch(color=NS, label="Not significant"),
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        f"Getis-Ord Gi* hotspots of log(1 + {cfg.panel.measure}) per 0.5° PRIO-GRID cell, by campaign phase",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="semibold",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return plotting.finish(fig, path)


def fig_moran_tda(
    cfg: Settings, monthly: pl.DataFrame, joined: pl.DataFrame | None, path: Path
) -> Path:
    has_tda = joined is not None and "h0_clusters_at_sig" in joined.columns
    fig = plt.figure(figsize=(13, 8.2 if has_tda else 4.4))
    grid = fig.add_gridspec(2 if has_tda else 1, 2, height_ratios=[1.15, 1] if has_tda else [1])
    ax = fig.add_subplot(grid[0, :])
    d = monthly.with_columns(pl.col("moran_i").fill_nan(None)).drop_nulls("moran_i")
    dates = d["date"].to_list()
    if dates:
        plotting.shade_phases(
            ax, cfg.phases, xmin=min(dates), xmax=max(dates) + dt.timedelta(days=16)
        )
    # break the line where months have no records (gaps in the record, not zero activity)
    xs, ys = [], []
    for i, (x, y) in enumerate(zip(dates, d["moran_i"].to_list(), strict=True)):
        if i and (x.year * 12 + x.month) - (dates[i - 1].year * 12 + dates[i - 1].month) > 1:
            xs.append(x)
            ys.append(math.nan)
        xs.append(x)
        ys.append(y)
    ax.plot(xs, ys, color=plotting.PALETTE[0], lw=1.6, zorder=3)
    ax.axhline(0, color=plotting.AXIS, lw=0.8)
    plotting.date_axis(ax)
    ax.set_ylabel("Moran's I")
    ax.set_title("Monthly global Moran's I (PRIO-GRID, log records)", pad=18)
    plotting.subtitle(ax, "months without any record are left blank")
    if has_tda:
        j = joined.with_columns(pl.col(pl.Float64).fill_nan(None))
        for col, ycol, ylabel in (
            (0, "hot_regions", "Gi* hotspot regions"),
            (1, "moran_i", "Moran's I"),
        ):
            ax2 = fig.add_subplot(grid[1, col])
            s = j.select("h0_clusters_at_sig", ycol).drop_nulls()
            ax2.scatter(
                s["h0_clusters_at_sig"],
                s[ycol],
                s=14,
                color=plotting.PALETTE[0],
                alpha=0.75,
                edgecolors=plotting.SURFACE,
                linewidths=0.5,
                zorder=3,
            )
            rho = spearmanr(s["h0_clusters_at_sig"], s[ycol])[0] if s.height > 3 else math.nan
            ax2.set_xlabel(f"TDA H0 clusters at {cfg.tda.significance_km:g} km")
            ax2.set_ylabel(ylabel)
            ax2.grid(axis="x")
            ax2.set_title(f"{ylabel} vs H0 clusters", fontsize=10.5, pad=18)
            plotting.subtitle(ax2, f"Spearman rho = {rho:.2f}, {s.height} months")
    fig.tight_layout()
    return plotting.finish(fig, path)


def fig_forecast(cfg: Settings, fc: dict[str, Any], path: Path) -> Path:
    k = cfg.panel.forecast.top_k
    by = fc["by_year"]
    years = list(range(int(by["year"].min()), int(by["year"].max()) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, col, title in (
        (axes[0], "mae", "Absolute error of the median (records per cell-month)"),
        (axes[1], "crps", "CRPS of the Poisson forecast"),
        (axes[2], f"precision_at_{k}", f"Precision@{k}: busiest cells found"),
    ):
        for i, m in enumerate(METHODS):
            vals = dict(by.filter(pl.col("method") == m).select("year", col).iter_rows())
            ax.plot(
                years,
                [vals.get(y, math.nan) for y in years],  # a year without scored months: a gap
                marker="o",
                ms=5,
                lw=2,
                color=plotting.PALETTE[i],
                label=METHOD_LABELS[m],
                markeredgecolor=plotting.SURFACE,
                markeredgewidth=1,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xticks(years)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[2].set_ylim(0, 1)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(
        f"Next-month activity per PRIO-GRID cell, test years >= {cfg.panel.forecast.test_start_year}",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="semibold",
    )
    fig.tight_layout()
    return plotting.finish(fig, path)


# --------------------------------------------------------------------------- driver
def outputs(cfg: Settings) -> list[Path]:
    return [
        cfg.paths.panel_dir / "prio_grid_month.parquet",
        cfg.paths.panel_dir / "h3_month.parquet",
        cfg.paths.tables_dir / "panel_summary.json",
        cfg.paths.reports_dir / "panel.md",
    ]


def run(cfg: Settings, force: bool = False) -> dict[str, Any] | None:
    if not cfg.panel.enabled:
        logger.info("panel disabled in the config")
        return None
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return None
    t_start = time.perf_counter()
    p = build(cfg)
    write_panels(cfg, p)
    nb = {"gid": prio_neighbors(p["gid_cells"]), "h3": h3_neighbors(p["h3_cells"])}
    w = {k: weights(v) for k, v in nb.items()}
    logger.info(
        f"panel: {len(p['gid_cells']):,} PRIO-GRID cells, {len(p['h3_cells']):,} H3 r{cfg.panel.h3_resolution} cells, "
        f"{p['T']} months, {p['info']['records']:,} records"
    )
    res: dict[str, Any] = {
        "panels": p["info"]
        | {
            "prio_cells": len(p["gid_cells"]),
            "h3_cells": len(p["h3_cells"]),
            "h3_resolution": cfg.panel.h3_resolution,
            "months": p["T"],
            "first_month": f"{p['t0'] // 12}-{p['t0'] % 12 + 1:02d}",
            "prio_islands": sum(1 for v in nb["gid"].values() if not v),
            "h3_islands": sum(1 for v in nb["h3"].values() if not v),
        }
    }
    ph = phase_stats(cfg, p, w)
    res["phases"] = ph
    Y = dense(p["gid_month"], "gid", p["gid_cells"], p["t0"], p["T"], cfg.panel.measure)
    Yrec = (
        Y
        if cfg.panel.measure == "records"
        else dense(p["gid_month"], "gid", p["gid_cells"], p["t0"], p["T"], "records")
    )
    monthly = monthly_stats(cfg, Y, p["t0"], w["gid"])
    res["monthly"] = monthly
    try:
        res["tda"], res["tda_joined"] = tda_correlations(cfg, monthly)
    except Skip as e:
        res["tda_skipped"] = str(e)
        logger.warning(f"panel: Moran/Gi* vs TDA skipped: {e}")
    if cfg.panel.forecast.enabled:
        try:
            res["forecast"] = forecast(cfg, Yrec, p["t0"], p["gid_cells"], w["gid"])
        except Skip as e:
            res["forecast_skipped"] = str(e)
            logger.warning(f"panel: forecast skipped: {e}")
    figs = {
        "hotspots": fig_hotspots(
            cfg, p["gid_cells"], ph, cfg.paths.figures_dir / "panel_hotspots.png"
        ),
        "moran_tda": fig_moran_tda(
            cfg, monthly, res.get("tda_joined"), cfg.paths.figures_dir / "panel_moran_tda.png"
        ),
    }
    if "forecast" in res:
        figs["forecast"] = fig_forecast(
            cfg, res["forecast"], cfg.paths.figures_dir / "panel_forecast.png"
        )
    res["seconds"] = round(time.perf_counter() - t_start, 1)
    write_outputs(cfg, res)
    write_report(cfg, res, {k: v for k, v in figs.items() if v is not None})
    mark_stage(cfg, STAGE, outputs(cfg))
    logger.info(f"panel done in {res['seconds']:.0f}s")
    return res


def write_outputs(cfg: Settings, res: dict[str, Any]) -> None:
    td = cfg.paths.tables_dir
    ph = res["phases"]
    write_table(ph["hotspots"], td / "panel_hotspots.csv")
    write_table(ph["moran"], td / "panel_moran.csv")
    write_table(res["monthly"].drop("date"), td / "panel_monthly.csv")
    summary: dict[str, Any] = {
        "panels": res["panels"],
        "hotspots": ph["hotspots"].to_dicts(),
        "moran": ph["moran"].to_dicts(),
        "seconds": res["seconds"],
    }
    if "tda" in res:
        write_table(res["tda"], td / "panel_moran_tda.csv")
        summary["tda_correlations"] = res["tda"].to_dicts()
    else:
        summary["tda_correlations"] = {"skipped": res.get("tda_skipped")}
    if "forecast" in res:
        fc = res["forecast"]
        write_table(fc["table"], td / "panel_forecast.csv")
        write_table(fc["by_year"], td / "panel_forecast_by_year.csv")
        summary["forecast"] = {
            "metrics": fc["table"].to_dicts(),
            "trees": fc["trees"],
            "rows": fc["rows"],
            "test_months": fc["test_months"],
            "unrecorded_months": fc["unrecorded_months"],
            "records_by_test_year": fc["records_by_test_year"],
            "importance": fc["importance"][:10],
        }
    else:
        summary["forecast"] = {"skipped": res.get("forecast_skipped", "disabled")}
    write_json(summary, td / "panel_summary.json")


# --------------------------------------------------------------------------- report
def _fmt(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _table(df: pl.DataFrame, cols: list[str], heads: list[str], nd: int = 3) -> list[str]:
    out = [
        "| " + " | ".join(heads) + " |",
        "|" + "|".join("---:" if i else "---" for i in range(len(heads))) + "|",
    ]
    for r in df.select([c for c in cols if c in df.columns]).iter_rows(named=True):
        out.append("| " + " | ".join(_fmt(r.get(c), nd) for c in cols) + " |")
    return out


def write_report(cfg: Settings, res: dict[str, Any], figs: dict[str, Path]) -> Path:
    rep = cfg.paths.reports_dir
    pc, pn = cfg.panel, res["panels"]
    ph = res["phases"]
    hs = ph["hotspots"]
    dup = (
        f"{pn['duplicates_dropped']:,} copies flagged by the `{pn['duplicates_rule']}` duplicate rule were dropped first"
        if pn["duplicates_rule"]
        else "no duplicate rule was applied"
    )
    lines = [
        "# Cell-month panels, hotspots and a forecast benchmark",
        "",
        DISCLAIMER,
        "",
        f"Generated by `thor panel` in {res['seconds']:.0f} s. Records with valid target coordinates were counted per "
        f"0.5° PRIO-GRID cell and per H3 resolution-{pc.h3_resolution} cell for every month ({dup}): "
        f"{pn['records']:,} records in {pn['prio_cells']:,} PRIO-GRID cells and {pn['h3_cells']:,} H3 cells over "
        f"{pn['months']} months from {pn['first_month']}. The panels are in `data/processed/panel/` "
        "(`prio_grid_month.parquet` with the PRIO-GRID `gid`, row, column and centroid; `h3_month.parquet` with the H3 index), "
        "so they join directly to PRIO-GRID covariates or any other H3 data. Only cells that were ever active enter the "
        f"statistics below; {pn['prio_islands']} PRIO-GRID and {pn['h3_islands']} H3 cells have no active neighbour (islands).",
        "",
        "## Hotspots per campaign phase (Getis-Ord Gi*)",
        "",
        f"Gi* compares each cell plus its eight neighbours with the whole study area, on log(1 + {pc.measure}) so that a "
        f"handful of huge cells do not decide everything. P-values come from {pc.permutations:,} conditional permutations "
        f"(two-sided, ties counted on both sides) and the cut-off controls the false-discovery rate at {pc.fdr_alpha:.0%} "
        "(Benjamini-Hochberg). Cold spots are cells whose neighbourhood is significantly quieter than the theatre as a whole.",
        "",
    ]
    if "hotspots" in figs:
        lines += [f"![hotspots]({rel(figs['hotspots'], rep)})", ""]
    lines += _table(
        hs,
        [
            "label",
            "records",
            "active_cells",
            "hot_cells",
            "hot_regions",
            "cold_cells",
            "share_in_hot",
            "fdr_p",
        ],
        [
            "phase",
            "records",
            "active cells",
            "hot cells",
            "hot regions",
            "cold cells",
            "share of activity in hot cells",
            "FDR p cut",
        ],
    )
    done = (
        hs.filter(pl.col("share_in_hot").is_not_null())
        if "share_in_hot" in hs.columns
        else hs.clear()
    )
    if done.height:
        top = done.sort("share_in_hot", descending=True).row(0, named=True)
        lines += [
            "",
            f"The most concentrated phase is *{top['label']}*: {top['hot_cells']} hot cells "
            f"({top['hot_share_of_active']:.0%} of its active cells) hold {top['share_in_hot']:.0%} of its {pc.measure}. "
            "'Hot regions' counts connected groups of hot cells; '–' in the FDR column means no cell passed.",
        ]
    mo = ph["moran"]
    if mo.height:
        wide = mo.pivot(on="grid", index="phase", values="I")
        grids = [c for c in wide.columns if c != "phase"]
        pw = mo.pivot(on="grid", index="phase", values="p_sim")
        wide = wide.join(pw.rename({g: f"{g}_p" for g in grids}), on="phase")
        lines += [
            "",
            "## Global Moran's I on two zonings",
            "",
            f"The same question asked of two different grids: 0.5° squares (about 55 km) and H3 resolution-{pc.h3_resolution} "
            "hexagons of similar area. If the clustering were an artefact of where the cell edges fall (the modifiable areal "
            "unit problem), the two would disagree.",
            "",
            *_table(
                wide,
                ["phase", *[x for g in grids for x in (g, f"{g}_p")]],
                ["phase", *[x for g in grids for x in (f"I {g}", "p")]],
            ),
        ]
        both = wide.drop_nulls()
        if both.height:
            same_sign = int(sum(1 for r in both.iter_rows() if (r[1] > 0) == (r[3] > 0)))
            gap = float(np.nanmax(np.abs(both[grids[0]].to_numpy() - both[grids[1]].to_numpy())))
            lines += [
                "",
                f"Moran's I has the same sign on both grids in {same_sign} of {both.height} phases; the largest gap between "
                f"the two zonings is {gap:.2f}.",
            ]
    lines += ["", "## Moran's I and Gi* against the topological features", ""]
    if "moran_tda" in figs:
        lines += [f"![moran vs tda]({rel(figs['moran_tda'], rep)})", ""]
    if "tda" in res and res["tda"].height:
        td = res["tda"]
        lines += [
            "Spearman correlations between monthly grid statistics and the monthly TDA features "
            "(`thor tda`); the partial column holds log monthly records fixed, because both kinds of statistic grow with "
            "the number of points.",
            "",
            *_table(
                td,
                [
                    "grid_stat",
                    "tda_feature",
                    "months",
                    "spearman",
                    "p",
                    "partial_spearman",
                    "partial_p",
                ],
                [
                    "grid statistic",
                    "TDA feature",
                    "months",
                    "Spearman",
                    "p",
                    "partial (log records fixed)",
                    "p",
                ],
            ),
        ]
        hr = td.filter(
            (pl.col("grid_stat") == "hot_regions") & (pl.col("tda_feature") == "h0_clusters_at_sig")
        )
        if hr.height:
            r = hr.row(0, named=True)
            lines += [
                "",
                f"The most direct pair is the number of separate Gi* hotspot regions against the number of H0 clusters that "
                f"survive at {cfg.tda.significance_km:g} km: Spearman {r['spearman']:.2f} (partial {_fmt(r['partial_spearman'], 2)}). "
                "Both count 'how many separate areas were bombed', but at different scales: Gi* works on 55 km cells and "
                "asks whether an area stands out against the theatre, while H0 counts gaps between individual targets.",
            ]
    else:
        lines += [f"Skipped: {res.get('tda_skipped', 'no TDA features')}."]
    lines += ["", "## Forecast benchmark: next-month records per cell", ""]
    if "forecast" in res:
        fc, f = res["forecast"], pc.forecast
        k = f.top_k
        tb = fc["table"].with_columns(pl.col("method").replace(METHOD_LABELS))
        by_method = {r["method"]: r for r in fc["table"].to_dicts()}

        def skill(metric: str) -> float:
            ours, ref = by_method["lightgbm"][metric], by_method["persistence"][metric]
            return 1 - ours / ref if ref else math.nan

        rivals = [m for m in METHODS if m != "lightgbm"]
        wins = {
            metric: [m for m in rivals if by_method["lightgbm"][metric] < by_method[m][metric]]
            for metric in ("mae", "crps", "interval_score", "poisson_deviance")
        }
        lines += [
            f"Each row is one cell and one month; the features use earlier months only (lags {f.lags}, 3- and 12-month "
            "means, the mean of all earlier months, months since the cell was last active, the same lags averaged over the "
            "neighbouring cells, theatre-wide activity last month, month of year and the cell centroid). LightGBM with a "
            f"Poisson objective trains on years <= {f.train_end_year}, stops early on {f.valid_year} ({fc['trees']} trees), "
            f"is fitted again with that many trees on all years <= {f.valid_year} "
            f"and is scored on years >= {f.test_start_year} ({fc['rows']['test']:,} cell-months in {fc['test_months']} months). "
            "The cell universe is every cell active at some point in the record, which is known in advance, not forecast. "
            f"Months without a single record in the theatre ({len(fc['unrecorded_months'])}: "
            f"{_month_list(fc['unrecorded_months'])}) are gaps in the record, not months without bombing, so they are "
            "neither training targets nor scored; they still enter the lag features as zeros.",
            "",
            *_table(
                tb,
                [
                    "method",
                    "mae",
                    "crps",
                    "interval_score",
                    "interval_coverage",
                    "poisson_deviance",
                    "rmse",
                    "spearman",
                    f"precision_at_{k}",
                ],
                [
                    "method",
                    "MAE",
                    "CRPS",
                    f"interval score ({INTERVAL:.0%})",
                    "coverage",
                    "Poisson deviance",
                    "RMSE",
                    "Spearman",
                    f"precision@{k}",
                ],
                nd=3,
            ),
            "",
            "How the scores are taken (as in the VIEWS prediction challenge, Hegre et al. 2024). Every "
            "forecast is read as the mean of a Poisson distribution, a rule's forecast as much as the "
            "model's. The absolute error is scored on the median of that distribution, which is the point "
            "that minimises it; a Poisson mean scored on absolute error is penalised for being a mean. "
            "The squared error and the deviance are scored on the mean. The CRPS scores the whole "
            "distribution and equals the absolute error for a forecast without spread, so the two are on "
            f"one scale. The interval score is the width of the central {INTERVAL:.0%} interval plus a "
            "penalty for counts outside it; `coverage` is the share of counts inside. Lower is better "
            "except for coverage, Spearman and precision.",
            "",
            f"Skill against persistence (1 - ratio): MAE {skill('mae'):+.1%}, CRPS {skill('crps'):+.1%}. "
            + " ".join(
                f"On {label} the model beats {len(wins[metric])} of the {len(rivals)} rules."
                for metric, label in (
                    ("mae", "MAE"),
                    ("crps", "CRPS"),
                    ("interval_score", "the interval score"),
                    ("poisson_deviance", "the deviance"),
                )
            )
            + " Top features by gain: "
            + ", ".join(f"`{r['feature']}` ({r['gain_share']:.0%})" for r in fc["importance"][:5])
            + ".",
        ]
        if "forecast" in figs:
            lines += ["", f"![forecast]({rel(figs['forecast'], rep)})"]
        lines += [
            "",
            "Records with valid coordinates per test year: "
            + ", ".join(f"{yr} {n:,}" for yr, n in fc["records_by_test_year"].items())
            + ". The scored months span the end of the US air war (1973), a fall in activity that no model "
            f"trained on years <= {f.train_end_year} has seen. The point of the benchmark is the comparison with "
            "simple rules, not the absolute numbers.",
        ]
    else:
        lines += [f"Skipped: {res.get('forecast_skipped', 'disabled in the config')}."]
    lines += [
        "",
        "## Files",
        "",
        "- `data/processed/panel/prio_grid_month.parquet`, `data/processed/panel/h3_month.parquet`: the panels (non-zero cell-months).",
        "- `reports/tables/panel_hotspots.csv`, `panel_moran.csv`, `panel_monthly.csv`"
        + (", `panel_moran_tda.csv`" if "tda" in res else "")
        + (", `panel_forecast.csv`, `panel_forecast_by_year.csv`" if "forecast" in res else "")
        + ", `panel_summary.json`.",
        "",
        "PRIO-GRID cell ids follow Tollefsen, Strand & Buhaug (2012), *PRIO-GRID: A unified spatial data structure*, "
        "Journal of Peace Research 49(2). H3 is Uber's hexagonal grid (h3geo.org).",
        "",
    ]
    path = rep / "panel.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
