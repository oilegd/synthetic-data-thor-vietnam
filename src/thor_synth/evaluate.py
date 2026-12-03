"""``thor evaluate``: how good are the imputations, the model and the synthetic data?

Six independent parts, each skipped (with a reason) when its inputs are missing:

* **imputation**: hide known values in the real holdout (rows the generator never saw), fill
  them with MOSTLY AI and with simple baselines (mode, stratified hot deck, LightGBM in the
  MissForest style, MICE for coordinates), and score each against the truth;
* **conformal**: MAPIE split-conformal prediction sets for the ``thor ml`` classifier,
  calibrated on the validation year and tested on later years, next to an exchangeable
  random split;
* **spatial_cv**: random K-fold vs spatial-block cross-validation of the same classifier;
* **sdmetrics**: SDMetrics quality, diagnostic and privacy metrics, a second opinion next to
  the mostlyai-qa report of ``thor synth``;
* **conformance**: the data-quality validity and consistency checks run on real and on
  synthetic rows;
* **integrity**: the filled-store invariants of ``thor fill``.

Nothing here makes the synthetic or filled data fit for unexploded-ordnance clearance or any
other real-world targeting or safety decision.
"""

from __future__ import annotations

import math
import pickle
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from loguru import logger
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from thor_synth import plotting
from thor_synth.config import ImputationTask, Settings
from thor_synth.io import (
    ID_COL,
    mark_stage,
    rel,
    stage_done,
    stratified_sample,
    timed,
    write_json,
    write_table,
)
from thor_synth.synth import (
    DATE_PARTS,
    LATLON,
    SOURCE_ID,
    SynthGenerator,
    model_columns,
    split_latlon,
    to_model_frame,
)

STAGE = "evaluate"
PARTS = ("imputation", "conformal", "spatial_cv", "sdmetrics", "conformance", "integrity")
OTHER = "__OTHER__"


class Skip(Exception):
    """A part cannot run because an input is missing (not an error)."""


# =========================================================================== metrics
def tvd(truth: pl.Series, pred: pl.Series) -> float:
    """Total variation distance between the value distributions of two series (nulls dropped)."""
    a = truth.drop_nulls().cast(pl.String).value_counts(normalize=True, name="p")
    b = pred.drop_nulls().cast(pl.String).value_counts(normalize=True, name="q")
    if a.height == 0 or b.height == 0:
        return float("nan")
    a, b = a.rename({a.columns[0]: "v"}), b.rename({b.columns[0]: "v"})
    j = a.join(b, on="v", how="full", coalesce=True).fill_null(0.0)
    return float(0.5 * (j["p"] - j["q"]).abs().sum())


def cat_metrics(truth: pl.Series, pred: pl.Series) -> dict[str, Any]:
    """Accuracy, macro-F1 over the true classes and distribution distance (TVD)."""
    t = truth.cast(pl.String).to_list()
    p = pred.cast(pl.String).to_list()
    pairs = [(a, b) for a, b in zip(t, p, strict=True) if a is not None]
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    y = [a for a, _ in pairs]
    yp = [b if b is not None else "__NONE__" for _, b in pairs]
    present = sorted(set(y))
    return {
        "n": n,
        "predicted_share": sum(b is not None for _, b in pairs) / n,
        "accuracy": float(accuracy_score(y, yp)),
        "macro_f1": float(f1_score(y, yp, labels=present, average="macro", zero_division=0)),
        "tvd": tvd(truth, pred),
    }


def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    r = math.pi / 180
    lat1, lon1, lat2, lon2 = (np.asarray(v, dtype=float) * r for v in (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def km_metrics(t_lat: Any, t_lon: Any, p_lat: Any, p_lon: Any, within_km: float) -> dict[str, Any]:
    """Distance between true and imputed coordinates (only rows with a prediction)."""
    d = haversine_km(t_lat, t_lon, p_lat, p_lon)
    n = len(d)
    ok = np.isfinite(d)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {"n": n, "predicted_share": float(ok.mean())}
    if ok.any():
        out |= {
            "median_km": float(np.median(d[ok])),
            "p90_km": float(np.quantile(d[ok], 0.9)),
            "share_within_km": float((d[ok] <= within_km).mean()),
        }
    return out


# =========================================================================== imputation
def _coords(df: pl.DataFrame, col: str = LATLON) -> tuple[np.ndarray, np.ndarray]:
    lat, lon = split_latlon(col)
    xy = df.select(lat.alias("lat"), lon.alias("lon"))
    return xy["lat"].to_numpy().astype(float), xy["lon"].to_numpy().astype(float)


def _numeric_targets(cfg: Settings) -> set[str]:
    return {*cfg.synth.numeric_columns, LATLON}


def impute_mode(
    train: pl.DataFrame, test: pl.DataFrame, task: ImputationTask, cfg: Settings
) -> pl.Series:
    """Most frequent value (median coordinates for LATLON) for every row."""
    c = task.column
    if c == LATLON:
        lat, lon = _coords(train.filter(pl.col(c).is_not_null()))
        value = f"{np.nanmedian(lat):.5f},{np.nanmedian(lon):.5f}"
        return pl.Series(c, [value] * test.height, dtype=pl.String)
    known = train[c].drop_nulls()
    if c in cfg.synth.numeric_columns:
        return pl.Series(c, [known.median()] * test.height).cast(train.schema[c])
    top = known.cast(pl.String).value_counts(sort=True).sort(["count", c], descending=[True, False])
    return pl.Series(c, [top[c][0]] * test.height, dtype=pl.String)


def impute_hot_deck(
    train: pl.DataFrame, test: pl.DataFrame, task: ImputationTask, cfg: Settings, seed: int
) -> pl.Series:
    """A random donor from the same stratum (finest first), else from all training rows."""
    c = task.column
    donors = train.filter(pl.col(c).is_not_null())
    rest = test.with_row_index("__i").drop([x for x in task.hidden if x in test.columns])
    found: list[pl.DataFrame] = []
    for keys in cfg.evaluate.imputation.hot_deck_strata:
        keys = [k for k in keys if k in donors.columns and k in rest.columns]
        if not keys or rest.height == 0:
            continue
        pool = donors.drop_nulls(keys).group_by(keys).agg(pl.col(c).alias("__pool"))
        got = rest.join(pool, on=keys, how="inner").select(
            "__i",
            pl.col("__pool")
            .list.sample(n=1, with_replacement=True, seed=seed)
            .list.first()
            .alias(c),
        )
        found.append(got)
        rest = rest.join(got.select("__i"), on="__i", how="anti")
    if rest.height:
        idx = np.random.default_rng(seed).integers(0, donors.height, rest.height)
        found.append(pl.DataFrame({"__i": rest["__i"], c: donors[c].gather(idx)}))
    return pl.concat(found, how="vertical_relaxed").sort("__i")[c].alias(c)


def _design(
    train: pl.DataFrame, test: pl.DataFrame, hidden: Sequence[str], cfg: Settings, one_hot: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature matrices from the model frame, without the hidden columns.

    Categoricals become pandas categories with the training levels (LightGBM), or one-hot
    columns when they have at most ``one_hot`` levels (MICE; larger ones are dropped).
    """
    s = cfg.synth
    cats = [c for c in s.categorical_columns if c not in DATE_PARTS and c not in hidden]
    nums = [c for c in s.numeric_columns if c not in hidden]

    def numeric(df: pl.DataFrame) -> dict[str, np.ndarray]:
        cols = {d: df[d].cast(pl.Float64, strict=False).to_numpy() for d in DATE_PARTS}
        cols |= {c: df[c].cast(pl.Float64, strict=False).to_numpy() for c in nums}
        if LATLON not in hidden:
            cols["lat"], cols["lon"] = _coords(df)
        return cols

    a, b = numeric(train), numeric(test)
    for c in cats:
        levels = train[c].drop_nulls().cast(pl.String).value_counts(sort=True)[c].to_list()
        if one_hot:
            if len(levels) > one_hot:
                continue
            for v in levels:
                a[f"{c}={v}"] = (train[c].cast(pl.String) == v).fill_null(False).to_numpy() * 1.0
                b[f"{c}={v}"] = (test[c].cast(pl.String) == v).fill_null(False).to_numpy() * 1.0
            continue
        levels = levels[:250]
        for d, df in ((a, train), (b, test)):
            v = df[c].cast(pl.String).to_pandas()
            d[c] = pd.Categorical(v.where(v.isin(levels) | v.isna(), None), categories=levels)
    return pd.DataFrame(a), pd.DataFrame(b)


def _lgb_params(cfg: Settings, **extra: Any) -> dict[str, Any]:
    return {
        "learning_rate": 0.1,
        "num_leaves": 63,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.9,
        "verbose": -1,
        "seed": cfg.seed,
        "deterministic": True,
        "num_threads": 0,
        **extra,
    }


def impute_lightgbm(
    train: pl.DataFrame, test: pl.DataFrame, task: ImputationTask, cfg: Settings
) -> pl.Series:
    """One gradient-boosted model per column (MissForest-style, a single pass)."""
    import lightgbm as lgb

    ec, c = cfg.evaluate.imputation, task.column
    tr = train.filter(pl.col(c).is_not_null())
    X_tr, X_te = _design(tr, test, task.hidden, cfg)
    if c == LATLON:
        out = []
        for y in _coords(tr):
            ok = np.isfinite(y)
            m = lgb.train(
                _lgb_params(cfg, objective="regression"),
                lgb.Dataset(X_tr[ok], y[ok]),
                num_boost_round=ec.lgbm_rounds,
            )
            out.append(np.asarray(m.predict(X_te)))
        return pl.Series(c, [f"{a:.5f},{b:.5f}" for a, b in zip(*out, strict=True)])
    if c in cfg.synth.numeric_columns:
        m = lgb.train(
            _lgb_params(cfg, objective="regression"),
            lgb.Dataset(X_tr, tr[c].cast(pl.Float64).to_numpy()),
            num_boost_round=ec.lgbm_rounds,
        )
        return pl.Series(c, np.asarray(m.predict(X_te))).cast(train.schema[c], strict=False)
    y_str = tr[c].cast(pl.String)
    classes = y_str.value_counts(sort=True)[c].head(ec.max_classes).to_list()
    labels = classes + ([OTHER] if y_str.n_unique() > len(classes) else [])
    code = {v: i for i, v in enumerate(labels)}
    y = np.array([code.get(v, code.get(OTHER, 0)) for v in y_str.to_list()], dtype=np.int32)
    if len(labels) == 1:
        return pl.Series(c, [labels[0]] * test.height, dtype=pl.String)
    m = lgb.train(
        _lgb_params(cfg, objective="multiclass", num_class=len(labels)),
        lgb.Dataset(X_tr, y),
        num_boost_round=ec.lgbm_rounds,
    )
    pred = np.asarray(m.predict(X_te)).argmax(axis=1)
    return pl.Series(c, [labels[i] for i in pred], dtype=pl.String)


def impute_mice(
    train: pl.DataFrame, test: pl.DataFrame, task: ImputationTask, cfg: Settings
) -> pl.Series | None:
    """Chained equations (IterativeImputer, Bayesian ridge); numeric targets only."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    ec, c = cfg.evaluate.imputation, task.column
    if c not in _numeric_targets(cfg):
        return None
    tr = train.filter(pl.col(c).is_not_null())
    X_tr, X_te = _design(tr, test, task.hidden, cfg, one_hot=ec.mice_max_levels)
    if c == LATLON:
        targets = dict(zip(("__lat", "__lon"), _coords(tr), strict=True))
    else:
        targets = {"__y": tr[c].cast(pl.Float64).to_numpy()}
    for k, v in targets.items():
        X_tr[k] = v
        X_te[k] = np.nan
    keep = [k for k in X_tr.columns if np.isfinite(X_tr[k].to_numpy(dtype=float)).any()]
    imp = IterativeImputer(max_iter=ec.mice_max_iter, random_state=cfg.seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings at a small max_iter
        imp.fit(X_tr[keep].to_numpy(dtype=float))
        out = pd.DataFrame(imp.transform(X_te[keep].to_numpy(dtype=float)), columns=keep)
    if c == LATLON:
        return pl.Series(
            c, [f"{a:.5f},{b:.5f}" for a, b in zip(out["__lat"], out["__lon"], strict=True)]
        )
    return pl.Series(c, out["__y"].to_numpy()).cast(train.schema[c], strict=False)


def impute_generator(gen: SynthGenerator, test: pl.DataFrame, task: ImputationTask) -> pl.Series:
    """Seeded generation: every column but the hidden ones is given; those are generated."""
    seed = test.select([c for c in test.columns if c != "__truth"])
    res = gen.conditional(seed, impute=task.hidden)
    got = seed.select(SOURCE_ID).join(
        res.select(SOURCE_ID, pl.col(task.column).alias("__pred")), on=SOURCE_ID, how="left"
    )
    return got["__pred"].alias(task.column)


def _score(task: ImputationTask, truth: pl.DataFrame, pred: pl.Series, cfg: Settings) -> dict:
    c = task.column
    if c == LATLON:
        t_lat, t_lon = _coords(truth, "__truth")
        p_lat, p_lon = _coords(pl.DataFrame({LATLON: pred.cast(pl.String)}))
        return km_metrics(t_lat, t_lon, p_lat, p_lon, cfg.evaluate.imputation.within_km)
    if c in cfg.synth.numeric_columns:
        t = truth["__truth"].cast(pl.Float64).to_numpy()
        p = pred.cast(pl.Float64, strict=False).to_numpy()
        ok = np.isfinite(p)
        err = np.abs(t[ok] - p[ok])
        return {
            "n": len(t),
            "predicted_share": float(ok.mean()) if len(t) else float("nan"),
            "median_abs_error": float(np.median(err)) if ok.any() else float("nan"),
            "exact_share": float((err == 0).mean()) if ok.any() else float("nan"),
        }
    return cat_metrics(truth["__truth"], pred)


def masked_rows(
    cfg: Settings, holdout_mf: pl.DataFrame, task: ImputationTask, seed: int
) -> pl.DataFrame:
    """Holdout rows where the scored column is known, with every hidden column set to null."""
    known = holdout_mf.filter(pl.col(task.column).is_not_null())
    n = min(cfg.evaluate.imputation.n_rows, known.height)
    rows = known.sample(n=n, seed=seed) if n else known
    hidden = [c for c in task.hidden if c in rows.columns]
    return rows.with_columns(pl.col(task.column).alias("__truth")).with_columns(
        pl.lit(None, rows.schema[c]).alias(c) for c in hidden
    )


def imputation(cfg: Settings, generator: SynthGenerator | None) -> dict[str, Any]:
    ec, d = cfg.evaluate.imputation, cfg.paths.synth_dir
    if not (d / "train.parquet").exists() or not (d / "holdout.parquet").exists():
        raise Skip("no train/holdout split: run `thor synth` first")
    cols = set(model_columns(cfg))
    train = to_model_frame(pl.read_parquet(d / "train.parquet"), cfg)
    train = train.sample(n=min(ec.train_rows, train.height), seed=cfg.seed)
    holdout = to_model_frame(
        pl.read_parquet(d / "holdout.parquet"), cfg, keep=[pl.col(ID_COL).alias(SOURCE_ID)]
    )
    methods: dict[str, Callable[..., pl.Series | None]] = {
        "mode": lambda tr, te, t: impute_mode(tr, te, t, cfg),
        "hot_deck": lambda tr, te, t: impute_hot_deck(tr, te, t, cfg, cfg.seed),
        "lightgbm": lambda tr, te, t: impute_lightgbm(tr, te, t, cfg),
        "mice": lambda tr, te, t: impute_mice(tr, te, t, cfg),
    }
    rows: list[dict[str, Any]] = []
    for k, task in enumerate(ec.tasks):
        unknown = [c for c in task.hidden if c not in cols]
        if unknown:
            raise ValueError(f"evaluate.imputation: {unknown} are not generator columns")
        test = masked_rows(cfg, holdout, task, cfg.seed + 61 + k)
        if test.height == 0:
            rows.append({"task": task.column, "note": "no holdout row with a known value"})
            continue
        for m in ec.methods:
            base = {"task": task.column, "hidden": "+".join(task.hidden), "method": m}
            t0 = time.perf_counter()
            if m == "mostly_ai":
                if generator is None:
                    rows.append({**base, "note": "no trained generator (run `thor synth`)"})
                    continue
                pred: pl.Series | None = impute_generator(generator, test, task)
            else:
                pred = methods[m](train, test.drop(["__truth", SOURCE_ID]), task)
            if pred is None:
                rows.append({**base, "note": "not applicable to a categorical column"})
                continue
            res = _score(task, test, pred, cfg)
            rows.append({**base, **res, "seconds": round(time.perf_counter() - t0, 2)})
            logger.info(f"imputation {task.column} / {m}: {_brief(res)}")
    table = pl.DataFrame(rows, infer_schema_length=None)
    fig = fig_imputation(table, cfg)
    return {"table": table, "figure": fig}


def _brief(res: dict[str, Any]) -> str:
    if "accuracy" in res:
        return f"accuracy {res['accuracy']:.3f}, TVD {res['tvd']:.3f} (n={res['n']:,})"
    if "median_km" in res:
        return f"median {res['median_km']:.1f} km, p90 {res['p90_km']:.1f} km (n={res['n']:,})"
    return str(res)


# =========================================================================== conformal
class BoosterClassifier(ClassifierMixin, BaseEstimator):
    """A trained LightGBM booster seen as a fitted scikit-learn classifier (for MAPIE)."""

    def __init__(self, booster: Any = None, n_classes: int = 0) -> None:
        self.booster = booster
        self.n_classes = n_classes

    @property
    def classes_(self) -> np.ndarray:
        return np.arange(self.n_classes)

    @property
    def n_features_in_(self) -> int:
        return int(self.booster.num_feature())

    def fit(self, X: Any, y: Any = None) -> BoosterClassifier:  # already trained
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        it = self.booster.best_iteration or None
        return np.asarray(self.booster.predict(X, num_iteration=it))

    def predict(self, X: Any) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def prediction_sets(
    est: BoosterClassifier,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    X_te: pd.DataFrame,
    levels: Sequence[float],
    score: str,
) -> np.ndarray:
    """Boolean sets of shape (n, n_classes, n_levels) from split-conformal calibration."""
    from mapie.classification import SplitConformalClassifier

    m = SplitConformalClassifier(
        est, confidence_level=list(levels), conformity_score=score, prefit=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.conformalize(X_cal, y_cal)
        _, sets = m.predict_set(X_te)
    return np.asarray(sets, dtype=bool)


def set_stats(sets: np.ndarray, y: np.ndarray, j: int) -> dict[str, float]:
    s = sets[:, :, j]
    size = s.sum(axis=1)
    return {
        "coverage": float(s[np.arange(len(y)), y].mean()) if len(y) else float("nan"),
        "mean_set_size": float(size.mean()) if len(y) else float("nan"),
        "empty_share": float((size == 0).mean()) if len(y) else float("nan"),
        "singleton_share": float((size == 1).mean()) if len(y) else float("nan"),
    }


def conformal(cfg: Settings) -> dict[str, Any]:
    import joblib

    from thor_synth import ml

    cc, sp = cfg.evaluate.conformal, cfg.ml.split
    if not ml.model_path(cfg).exists():
        raise Skip("no trained classifier: run `thor ml` first")
    bundle = joblib.load(ml.model_path(cfg))
    spec, booster = bundle["spec"], bundle["model"]
    # calibration rows must be new to the model: drop the rows `thor ml` sampled
    seen = ml.load_sample(cfg, spec)[ID_COL]
    where = (
        pl.col(spec.target).is_not_null()
        & (pl.col("year") >= sp.valid_year)
        & ~pl.col(ID_COL).is_in(seen.implode())
    )
    df = stratified_sample(
        cfg, cc.sample_size, columns=[*spec.source_columns, ID_COL], where=where, seed=cfg.seed + 41
    )
    if df.height == 0:
        raise Skip(f"no labelled rows from {sp.valid_year} on outside the ml sample")
    cal = df.filter(pl.col("year") == sp.valid_year)
    test = df.filter(pl.col("year") >= sp.test_start_year)
    if cal.height < 50 or test.height < 50:
        raise Skip(f"too few rows: {cal.height} for calibration, {test.height} for testing")
    est = BoosterClassifier(booster, len(spec.classes))
    X_cal, y_cal = ml.build_xy(cal, spec)
    X_te, y_te = ml.build_xy(test, spec)
    # exchangeable contrast: calibrate and test on a random half each of the same rows
    pool = pl.concat([cal, test]).sample(fraction=1.0, shuffle=True, seed=cfg.seed)
    half = pool.height // 2
    X_ra, y_ra = ml.build_xy(pool.head(half), spec)
    X_rb, y_rb = ml.build_xy(pool.slice(half), spec)
    assert y_cal is not None and y_te is not None and y_ra is not None and y_rb is not None
    levels = cc.confidence_levels
    years = test["year"].to_numpy()
    overall, by_year, by_class = [], [], []
    for score in cc.scores:
        for split, (Xc, yc, Xt, yt) in {
            f"time ({sp.valid_year} -> {sp.test_start_year}+)": (X_cal, y_cal, X_te, y_te),
            "random (same rows, shuffled)": (X_ra, y_ra, X_rb, y_rb),
        }.items():
            sets = prediction_sets(est, Xc, yc, Xt, levels, score)
            for j, lv in enumerate(levels):
                overall.append(
                    {
                        "split": split,
                        "score": score,
                        "confidence": lv,
                        "n": len(yt),
                        **set_stats(sets, yt, j),
                    }
                )
            if not split.startswith("time"):
                continue
            for j, lv in enumerate(levels):
                for yr in sorted(set(years.tolist())):
                    k = years == yr
                    by_year.append(
                        {
                            "score": score,
                            "confidence": lv,
                            "year": int(yr),
                            "n": int(k.sum()),
                            **set_stats(sets[k], yt[k], j),
                        }
                    )
            j = levels.index(0.9) if 0.9 in levels else len(levels) - 1
            for ci, name in enumerate(spec.classes):
                k = yt == ci
                if k.any():
                    by_class.append(
                        {
                            "score": score,
                            "confidence": levels[j],
                            "class": name,
                            "n": int(k.sum()),
                            **set_stats(sets[k], yt[k], j),
                        }
                    )
    point = float(
        f1_score(
            y_te,
            est.predict(X_te),
            average="macro",
            labels=sorted(set(y_te.tolist())),
            zero_division=0,
        )
    )
    res = {
        "overall": pl.DataFrame(overall),
        "by_year": pl.DataFrame(by_year),
        "by_class": pl.DataFrame(by_class),
        "rows": {
            "calibration": cal.height,
            "test": test.height,
            "random_halves": [half, pool.height - half],
        },
        "test_macro_f1": point,
    }
    res["figure"] = fig_conformal(res["by_year"], res["overall"], cfg)
    return res


# =========================================================================== spatial CV
def spatial_blocks(lat: np.ndarray, lon: np.ndarray, deg: float) -> np.ndarray:
    """Integer id of the ``deg`` x ``deg`` square each point falls in."""
    i = np.floor(np.asarray(lat, dtype=float) / deg).astype(np.int64)
    j = np.floor(np.asarray(lon, dtype=float) / deg).astype(np.int64)
    return i * 100_000 + j


def spatial_cv(cfg: Settings) -> dict[str, Any]:
    import joblib
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold, KFold

    from thor_synth import ml

    sc, ic = cfg.evaluate.spatial_cv, cfg.ingest
    spec = ml.make_spec(cfg)
    where = pl.col(spec.target).is_not_null() & pl.col("is_valid_coord")
    cols = [*spec.source_columns, ic.lat_column, ic.lon_column, ID_COL]
    df = stratified_sample(
        cfg, sc.sample_size, columns=list(dict.fromkeys(cols)), where=where, seed=cfg.seed + 51
    )
    if df.height < 10 * sc.n_splits:
        raise Skip(f"only {df.height} labelled rows with coordinates")
    params_from = "config defaults"
    tuned: dict[str, Any] = {}
    if ml.model_path(cfg).exists():
        bundle = joblib.load(ml.model_path(cfg))
        spec, tuned, params_from = bundle["spec"], bundle.get("params", {}), "thor ml (tuned)"
    else:
        spec = ml.fit_spec(spec, df, cfg)
    X, y = ml.build_xy(df, spec)
    assert y is not None
    params = ml.base_params(cfg, len(spec.classes))
    params.update({k: v for k, v in tuned.items() if k not in ("num_class", "num_threads")})
    params["verbose"] = -1
    groups = spatial_blocks(
        df[ic.lat_column].to_numpy(), df[ic.lon_column].to_numpy(), sc.block_deg
    )
    n_blocks = len(np.unique(groups))
    if n_blocks < sc.n_splits:
        raise Skip(f"only {n_blocks} spatial blocks for {sc.n_splits} folds")
    schemes = {
        "random K-fold": KFold(sc.n_splits, shuffle=True, random_state=cfg.seed).split(X, y),
        f"spatial blocks ({sc.block_deg:g} deg)": GroupKFold(sc.n_splits).split(X, y, groups),
    }
    rows = []
    for scheme, folds in schemes.items():
        for fold, (tr, te) in enumerate(folds):
            m = lgb.train(params, lgb.Dataset(X.iloc[tr], y[tr]), num_boost_round=sc.rounds)
            pred = np.asarray(m.predict(X.iloc[te])).argmax(axis=1)
            present = sorted(set(y[te].tolist()))
            rows.append(
                {
                    "scheme": scheme,
                    "fold": fold + 1,
                    "n_test": len(te),
                    "test_blocks": len(np.unique(groups[te])),
                    "macro_f1": float(
                        f1_score(y[te], pred, labels=present, average="macro", zero_division=0)
                    ),
                    "balanced_accuracy": float(balanced_accuracy_score(y[te], pred)),
                    "accuracy": float(accuracy_score(y[te], pred)),
                }
            )
    table = pl.DataFrame(rows)
    summary = table.group_by("scheme", maintain_order=True).agg(
        pl.col("macro_f1").mean().alias("macro_f1_mean"),
        pl.col("macro_f1").std().alias("macro_f1_sd"),
        pl.col("accuracy").mean().alias("accuracy_mean"),
    )
    return {
        "table": table,
        "summary": summary,
        "rows": df.height,
        "blocks": n_blocks,
        "params_from": params_from,
        "figure": fig_spatial_cv(table, cfg),
    }


# =========================================================================== SDMetrics
def _sd_frame(mf: pl.DataFrame, numeric: set[str]) -> pd.DataFrame:
    """Model frame -> pandas for SDMetrics: coordinates as two numbers, text as ``object``.

    Under pandas 3 text columns default to the ``str`` dtype, which some SDMetrics metrics
    (NewRowSynthesis builds a query string) do not quote; ``object`` keeps them working.
    """
    lat, lon = split_latlon()
    df = mf.with_columns(lat.alias("LAT"), lon.alias("LON")).drop(LATLON).to_pandas()
    for c in df.columns:
        if c not in numeric:
            df[c] = df[c].astype(object).where(df[c].notna(), None)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def sdmetrics_eval(cfg: Settings) -> dict[str, Any]:
    from sdmetrics.reports import DiagnosticReport, QualityReport

    sc, d = cfg.evaluate.sdmetrics, cfg.paths.synth_dir
    need = [d / f for f in ("train.parquet", "holdout.parquet", "synthetic.parquet")]
    if not all(p.exists() for p in need):
        raise Skip("no synthetic sample: run `thor synth` first")
    numeric = {*cfg.synth.numeric_columns, "LAT", "LON"}

    def load(name: str, model_frame: bool) -> pd.DataFrame:
        df = pl.read_parquet(d / name)
        df = df if model_frame else to_model_frame(df, cfg)
        df = df.sample(n=min(sc.n_rows, df.height), seed=cfg.seed)
        return _sd_frame(df, numeric)

    real, hold, syn = (
        load("train.parquet", False),
        load("holdout.parquet", False),
        load("synthetic.parquet", True),
    )
    cols = [c for c in real.columns if c in syn.columns]
    real, hold, syn = real[cols], hold[cols], syn[cols]
    meta = {
        "tables": {
            "thor": {
                "columns": {
                    c: {"sdtype": "numerical" if c in numeric else "categorical"} for c in cols
                }
            }
        }
    }
    out: dict[str, Any] = {"rows": {"real": len(real), "holdout": len(hold), "synthetic": len(syn)}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = QualityReport()
        q.generate({"thor": real}, {"thor": syn}, meta, verbose=False)
        diag = DiagnosticReport()
        diag.generate({"thor": real}, {"thor": syn}, meta, verbose=False)
    props = q.get_properties()
    out["quality_score"] = float(q.get_score())
    out["quality_properties"] = {r["Property"]: _num(r["Score"]) for _, r in props.iterrows()}
    out["diagnostic_score"] = float(diag.get_score())
    out["diagnostic_properties"] = {
        r["Property"]: _num(r["Score"]) for _, r in diag.get_properties().iterrows()
    }
    shapes = pl.from_pandas(q.get_details("Column Shapes")).drop("Table", strict=False)
    pairs = pl.from_pandas(q.get_details("Column Pair Trends")).drop("Table", strict=False)
    pairs = shared_bin_scores(pairs.filter(pl.col("Score").is_not_nan()), real, syn, numeric)
    out["pair_trends_shared_bins"] = float(pairs["Score (shared bins)"].mean())
    out["quality_score_shared_bins"] = float(
        np.mean([out["quality_properties"]["Column Shapes"], out["pair_trends_shared_bins"]])
    )
    out["columns"] = shapes.sort("Score")
    out["pairs"] = pairs.sort("Score (shared bins)").head(10)
    out["pairs_rebinned"] = int((pairs["Score (shared bins)"] != pairs["Score"]).sum())
    if sc.privacy:
        out["privacy"] = privacy_metrics(cfg, real, hold, syn, meta)
    return out


def shared_bin_scores(
    pairs: pl.DataFrame, real: pd.DataFrame, syn: pd.DataFrame, numeric: set[str]
) -> pl.DataFrame:
    """Re-score categorical x numerical pairs with bins taken from the real data.

    SDMetrics 0.33's quality report bins every numerical column separately in the real and in
    the synthetic table (equal-width ``np.histogram_bin_edges`` on each) and then compares bin
    numbers. A handful of synthetic outliers then shifts every synthetic bin, and the pair
    scores of coordinates collapse even when the joint distribution is close. The metric
    itself, called with ``continuous_column_names``, uses the real data's edges for both;
    that is the score reported next to the original. Numerical x numerical pairs are
    correlations and are left as they are.
    """
    from sdmetrics.column_pairs import ContingencySimilarity

    scores = []
    for r in pairs.iter_rows(named=True):
        a, b = r["Column 1"], r["Column 2"]
        cont = [c for c in (a, b) if c in numeric]
        if r["Metric"] != "ContingencySimilarity" or not cont:
            scores.append(r["Score"])
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores.append(
                float(
                    ContingencySimilarity.compute(
                        real[[a, b]], syn[[a, b]], continuous_column_names=cont
                    )
                )
            )
    out = pairs.with_columns(pl.Series("Score (shared bins)", scores, dtype=pl.Float64))
    cols = ["Column 1", "Column 2", "Metric", "Score", "Score (shared bins)"]
    return out.select(cols + [c for c in out.columns if c not in cols])


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def privacy_metrics(
    cfg: Settings, real: pd.DataFrame, hold: pd.DataFrame, syn: pd.DataFrame, meta: dict
) -> dict[str, Any]:
    """Distance- and disclosure-based privacy metrics (each one reported or its error)."""
    from sdmetrics.single_table import (
        DCRBaselineProtection,
        DCROverfittingProtection,
        DisclosureProtection,
        NewRowSynthesis,
    )

    sc = cfg.evaluate.sdmetrics
    k = min(sc.privacy_rows, len(syn))
    m = sc.privacy_reference_rows
    real = real.sample(n=min(m, len(real)), random_state=cfg.seed)
    hold = hold.sample(n=min(m, len(hold)), random_state=cfg.seed)
    syn = syn.sample(n=k, random_state=cfg.seed)
    known = [c for c in sc.known_columns if c in real.columns]
    sensitive = [c for c in sc.sensitive_columns if c in real.columns]
    jobs: dict[str, Callable[[], float]] = {
        "dcr_baseline_protection": lambda: DCRBaselineProtection.compute(
            real, syn, meta, "thor", num_rows_subsample=k
        ),
        "dcr_overfitting_protection": lambda: DCROverfittingProtection.compute(
            real, syn, hold, meta, "thor", num_rows_subsample=k
        ),
        "new_row_synthesis": lambda: NewRowSynthesis.compute(
            real, syn, meta, "thor", synthetic_sample_size=k
        ),
    }
    if known and sensitive:
        jobs["disclosure_protection"] = lambda: DisclosureProtection.compute(
            real, syn, known_column_names=known, sensitive_column_names=sensitive
        )
    res: dict[str, Any] = {
        "subsample": k,
        "reference_rows": len(real),
        "known": known,
        "sensitive": sensitive,
    }
    for name, job in jobs.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res[name] = float(job())
        except Exception as e:  # report and go on: one metric must not hide the others
            res[name] = None
            res[f"{name}_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
            logger.warning(f"SDMetrics {name} failed: {res[f'{name}_error']}")
    return res


# =========================================================================== conformance
def conformance(cfg: Settings) -> dict[str, Any]:
    """The validity and consistency checks of ``thor quality`` on real and synthetic rows."""
    from thor_synth import quality
    from thor_synth.synth import synthetic_as_processed

    d = cfg.paths.synth_dir
    if not (d / "synthetic.parquet").exists() or not (d / "train.parquet").exists():
        raise Skip("no synthetic sample: run `thor synth` first")
    syn = synthetic_as_processed(cfg).collect()
    real = pl.read_parquet(d / "train.parquet")
    common = [c for c in syn.columns if c in real.columns and c != ID_COL]
    frames = {
        "real": real.select(ID_COL, *common),
        "synthetic": syn.select(pl.int_range(pl.len(), dtype=pl.Int64).alias(ID_COL), *common),
    }
    found: dict[str, dict[str, quality.Check]] = {}
    for name, df in frames.items():
        ctx = quality.Ctx(cfg=cfg, lf=df.lazy(), names=df.columns, n=df.height)
        checks = quality.check_validity(ctx) + quality.check_consistency(ctx)
        found[name] = {c.id: c for c in checks}
    rows = []
    for cid in dict.fromkeys([*found["real"], *found["synthetic"]]):
        r, s = found["real"].get(cid), found["synthetic"].get(cid)
        if all(x is None or x.status == "skipped" for x in (r, s)):
            continue
        ref = r or s
        assert ref is not None
        rows.append(
            {
                "check": cid,
                "title": ref.title,
                "real_status": r.status if r else None,
                "real_share": r.share if r else None,
                "synthetic_status": s.status if s else None,
                "synthetic_share": s.share if s else None,
                "synthetic_observed": s.observed if s else None,
            }
        )
    table = pl.DataFrame(rows, infer_schema_length=None)
    worse = table.filter(
        pl.col("synthetic_share").fill_null(0) > pl.col("real_share").fill_null(0) + 0.005
    )
    return {"table": table, "rows": {k: v.height for k, v in frames.items()}, "worse": worse}


# =========================================================================== integrity
def integrity(cfg: Settings) -> dict[str, Any]:
    from thor_synth import fill

    if not cfg.paths.filled_dir.exists():
        raise Skip("no filled store: run `thor fill` first")
    try:
        return {"result": "pass", **fill.check_invariants(cfg)}
    except AssertionError as e:
        return {"result": "fail", "error": str(e)}


# =========================================================================== figures
def fig_imputation(table: pl.DataFrame, cfg: Settings) -> Path | None:
    if table.height == 0 or "method" not in table.columns:
        return None
    scored = table.filter(pl.col("n").is_not_null()) if "n" in table.columns else table
    tasks = [t for t in dict.fromkeys(scored["task"].to_list())]
    if not tasks:
        return None
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.3 * len(tasks) + 0.8, 3.2), squeeze=False)
    for ax, task in zip(axes[0], tasks, strict=True):
        sub = scored.filter(pl.col("task") == task)
        metric = "median_km" if task == LATLON else "accuracy"
        if metric not in sub.columns:
            ax.set_axis_off()
            continue
        sub = sub.filter(pl.col(metric).is_not_null())
        names = sub["method"].to_list()
        vals = sub[metric].to_list()
        colors = [plotting.SYNTH_COLOR if m == "mostly_ai" else plotting.REAL_COLOR for m in names]
        ypos = np.arange(len(names))[::-1]
        ax.barh(ypos, vals, color=colors, height=0.62)
        ax.set_yticks(ypos, names)
        top = max(vals) if vals else 1
        for yv, v in zip(ypos, vals, strict=True):
            ax.text(
                v + top * 0.02,
                yv,
                f"{v:.0f} km" if metric == "median_km" else f"{v:.2f}",
                va="center",
                fontsize=8,
                color=plotting.INK,
            )
        ax.set_xlim(0, top * 1.25 if metric == "median_km" else 1.12)
        ax.set_title(task, loc="left", fontsize=10)
        plotting.subtitle(
            ax,
            "median error, km (lower is better)"
            if metric == "median_km"
            else "accuracy (higher is better)",
        )
    fig.suptitle("Masked holdout values recovered by each method", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return plotting.finish(fig, cfg.paths.figures_dir / "eval_imputation.png")


def fig_conformal(by_year: pl.DataFrame, overall: pl.DataFrame, cfg: Settings) -> Path | None:
    if by_year.height == 0:
        return None
    lac = by_year.filter(pl.col("score") == by_year["score"][0])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, lv in enumerate(sorted(set(lac["confidence"].to_list()))):
        s = lac.filter(pl.col("confidence") == lv).sort("year")
        color = plotting.PALETTE[i]
        ax.plot(
            s["year"], s["coverage"], marker="o", color=color, lw=2, ms=6, label=f"{lv:.0%} target"
        )
        ax.axhline(lv, color=color, lw=1, ls=(0, (3, 3)), alpha=0.8)
    ax.set_ylim(min(0.5, float(lac["coverage"].min()) - 0.05), 1.0)
    ax.set_xlabel("test year")
    ax.set_ylabel("share of true classes inside the set")
    ax.set_xticks(sorted(set(lac["year"].to_list())))
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    rnd = overall.filter(
        pl.col("split").str.starts_with("random") & (pl.col("score") == lac["score"][0])
    )
    note = ", ".join(
        f"{r['confidence']:.0%}: {r['coverage']:.1%}" for r in rnd.iter_rows(named=True)
    )
    ax.set_title(
        f"Prediction-set coverage by year ({lac['score'][0].upper()} score)",
        loc="left",
        fontsize=11,
    )
    plotting.subtitle(
        ax, f"calibrated on {cfg.ml.split.valid_year}; dashed = target. Random split: {note}"
    )
    fig.tight_layout()
    return plotting.finish(fig, cfg.paths.figures_dir / "eval_conformal_coverage.png")


def fig_spatial_cv(table: pl.DataFrame, cfg: Settings) -> Path | None:
    if table.height == 0:
        return None
    schemes = list(dict.fromkeys(table["scheme"].to_list()))
    fig, ax = plt.subplots(figsize=(6.0, 1.0 + 0.9 * len(schemes)))
    for i, sch in enumerate(schemes):
        v = table.filter(pl.col("scheme") == sch)["macro_f1"].to_numpy()
        y = len(schemes) - 1 - i
        ax.scatter(
            v,
            np.full(len(v), y),
            s=42,
            color=plotting.PALETTE[i],
            zorder=3,
            edgecolor=plotting.SURFACE,
            linewidth=1.5,
        )
        ax.plot([v.mean(), v.mean()], [y - 0.28, y + 0.28], color=plotting.INK, lw=2)
        ax.text(
            v.mean(), y + 0.34, f"mean {v.mean():.3f}", ha="center", fontsize=8, color=plotting.INK
        )
    ax.set_yticks(range(len(schemes)), schemes[::-1])
    ax.set_ylim(-0.6, len(schemes) - 0.2)
    ax.set_xlabel("macro-F1 per fold")
    ax.set_title("Random vs spatial-block cross-validation", loc="left", fontsize=11)
    plotting.subtitle(
        ax, "same model and rounds; blocks keep nearby targets out of the training folds"
    )
    fig.tight_layout()
    return plotting.finish(fig, cfg.paths.figures_dir / "eval_spatial_cv.png")


# =========================================================================== driver
def enabled_parts(cfg: Settings) -> list[str]:
    e = cfg.evaluate
    flags = {
        "imputation": e.imputation.enabled,
        "conformal": e.conformal.enabled,
        "spatial_cv": e.spatial_cv.enabled,
        "sdmetrics": e.sdmetrics.enabled,
        "conformance": e.conformance,
        "integrity": e.integrity,
    }
    return [p for p in PARTS if flags[p]]


def outputs(cfg: Settings) -> list[Path]:
    return [cfg.paths.reports_dir / "evaluation.md", cfg.paths.tables_dir / "eval_summary.json"]


def _generator(cfg: Settings, quiet: bool) -> SynthGenerator | None:
    if "mostly_ai" not in cfg.evaluate.imputation.methods:
        return None
    if not (cfg.paths.synth_dir / "generator.zip").exists():
        return None
    from thor_synth.synth import load_generator

    return load_generator(cfg, quiet)


def run(
    cfg: Settings,
    force: bool = False,
    parts: Sequence[str] | None = None,
    generator: SynthGenerator | None = None,
    quiet: bool = False,
) -> dict[str, Any] | None:
    if parts is None and stage_done(cfg, STAGE, outputs(cfg), force):
        return None
    chosen = list(parts) if parts else enabled_parts(cfg)
    unknown = [p for p in chosen if p not in PARTS]
    if unknown:
        raise ValueError(f"unknown evaluate parts {unknown}; choose from {PARTS}")
    if "imputation" in chosen and generator is None:
        generator = _generator(cfg, quiet)
    jobs: dict[str, Callable[[], dict[str, Any]]] = {
        "imputation": lambda: imputation(cfg, generator),
        "conformal": lambda: conformal(cfg),
        "spatial_cv": lambda: spatial_cv(cfg),
        "sdmetrics": lambda: sdmetrics_eval(cfg),
        "conformance": lambda: conformance(cfg),
        "integrity": lambda: integrity(cfg),
    }
    results: dict[str, Any] = {}
    for part in chosen:
        with timed(f"evaluate: {part}") as t:
            try:
                results[part] = {"status": "done", **jobs[part]()}
            except Skip as e:
                logger.info(f"evaluate: {part} skipped: {e}")
                results[part] = {"status": "skipped", "reason": str(e)}
            except Exception as e:  # one broken part must not hide the others
                logger.exception(f"evaluate: {part} failed")
                results[part] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        results[part]["seconds"] = round(t["seconds"], 1)
        _cache(cfg, part, results[part])
    if parts:  # keep the last results of the parts not rerun, so the report stays whole
        cached = {p: _cached(cfg, p) for p in enabled_parts(cfg) if p not in results}
        results = {
            p: results.get(p) or cached[p]
            for p in PARTS
            if p in results or cached.get(p) is not None
        }
    write_outputs(cfg, results)
    if parts is None:
        mark_stage(cfg, STAGE, ["seed", "evaluate", "ml", "synth"])
    failed = [p for p, r in results.items() if r["status"] == "error"]
    if failed:
        raise RuntimeError(f"evaluate parts failed: {failed} (see the log and evaluation.md)")
    return results


def _cache_file(cfg: Settings, part: str) -> Path:
    return cfg.paths.processed_dir / "evaluate" / f"{part}.pkl"


def _cache(cfg: Settings, part: str, result: dict[str, Any]) -> None:
    """Keep each part's last result (git-ignored) so `--only` can rebuild the full report."""
    path = _cache_file(cfg, part)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(result, fh)


def _cached(cfg: Settings, part: str) -> dict[str, Any] | None:
    path = _cache_file(cfg, part)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            res = pickle.load(fh)  # written by _cache above, never downloaded
    except Exception as e:  # stale format: drop it
        logger.warning(f"ignoring cached {part} result: {e}")
        return None
    return {**res, "cached": True}


_TABLES = {
    ("imputation", "table"): "eval_imputation",
    ("conformal", "overall"): "eval_conformal",
    ("conformal", "by_year"): "eval_conformal_by_year",
    ("conformal", "by_class"): "eval_conformal_by_class",
    ("spatial_cv", "table"): "eval_spatial_cv",
    ("sdmetrics", "columns"): "eval_sdmetrics_columns",
    ("sdmetrics", "pairs"): "eval_sdmetrics_worst_pairs",
    ("conformance", "table"): "eval_conformance",
}


def write_outputs(cfg: Settings, results: dict[str, Any]) -> Path:
    t = cfg.paths.tables_dir
    summary: dict[str, Any] = {}
    for part, res in results.items():
        flat = {}
        for k, v in res.items():
            if isinstance(v, pl.DataFrame):
                name = _TABLES.get((part, k))
                if name and v.height:
                    write_table(v, t / f"{name}.csv")
                if k == "summary":
                    flat[k] = v.to_dicts()
                elif k == "worse":
                    flat["worse_checks"] = v["check"].to_list() if v.height else []
            elif isinstance(v, Path):
                flat[k] = rel(v, cfg.paths.reports_dir)
            else:
                flat[k] = v
        summary[part] = flat
    write_json(summary, t / "eval_summary.json")
    return write_report(cfg, results)


# =========================================================================== report
def _md_table(df: pl.DataFrame, cols: list[str] | None = None, n: int = 30) -> list[str]:
    if df is None or df.height == 0:
        return []
    df = df.select([c for c in (cols or df.columns) if c in df.columns])
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for r in df.head(n).iter_rows():
        cells = []
        for v in r:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                cells.append("")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}" if abs(v) < 100 else f"{v:,.0f}")
            elif isinstance(v, int) and not isinstance(v, bool):
                cells.append(f"{v:,}" if abs(v) >= 10_000 else str(v))
            else:
                cells.append(str(v).replace("|", "/"))
        out.append("| " + " | ".join(cells) + " |")
    return out


def _status(res: dict[str, Any]) -> list[str]:
    if res.get("cached"):
        note = ["", "*Result kept from an earlier run (this run used `--only` for other parts).*"]
        return note + _status({k: v for k, v in res.items() if k != "cached"})
    if res["status"] == "skipped":
        return ["", f"*Skipped: {res['reason']}.*"]
    if res["status"] == "error":
        return ["", f"**Failed:** `{res['error']}`"]
    return []


def write_report(cfg: Settings, results: dict[str, Any]) -> Path:
    rep = cfg.paths.reports_dir
    sp = cfg.ml.split
    lines = [
        "# Evaluation",
        "",
        "How well do the imputations recover hidden values, how honest are the classifier's "
        "uncertainty estimates, and how close are the synthetic rows to the real ones? "
        "Data: USAF Theater History of Operations Reports (THOR), Vietnam, published on "
        "data.mil. **The synthetic and filled data must not be used for unexploded-ordnance "
        "clearance or any real-world targeting or safety decision.**",
        "",
        "| part | status | seconds |",
        "|---|---|---|",
        *[f"| {p} | {r['status']} | {r['seconds']} |" for p, r in results.items()],
    ]
    r = results.get("imputation")
    if r:
        ec = cfg.evaluate.imputation
        lines += ["", "## Imputation: masked holdout values", *_status(r)]
        if r["status"] == "done":
            lines += [
                "",
                f"Real holdout rows (never seen by the generator) with a known value; the "
                f"hidden columns are set to null, imputed and compared with the truth "
                f"({ec.n_rows:,} rows per task; baselines learn from {ec.train_rows:,} training "
                "rows). Accuracy and macro-F1 score row-by-row recovery; TVD (total variation "
                "distance) scores whether the imputed values have the right *distribution*, "
                "which matters more for statistics on the filled data. A low TVD with a modest "
                "accuracy is what a good generative imputer should show: plausible values, not "
                "the single most likely one.",
                "",
                *_md_table(
                    r["table"],
                    [
                        "task",
                        "method",
                        "n",
                        "accuracy",
                        "macro_f1",
                        "tvd",
                        "median_km",
                        "p90_km",
                        "share_within_km",
                        "seconds",
                        "note",
                    ],
                ),
            ]
            if r.get("figure"):
                lines += ["", f"![Imputation accuracy]({rel(r['figure'], rep)})"]
            lines += [
                "",
                "Holdout values are missing *completely at random* here (we hid them); the "
                "values `thor fill` imputes are missing for a reason (a source system that "
                "did not record them), so these scores are an upper bound on the accuracy "
                f"there. Coordinates count as near within {ec.within_km:g} km.",
            ]
    r = results.get("conformal")
    if r:
        lines += ["", "## Conformal prediction sets (MAPIE)", *_status(r)]
        if r["status"] == "done":
            rows = r["rows"]
            lines += [
                "",
                f"The `thor ml` classifier ({cfg.ml.target}) gives a *set* of classes per row "
                f"that should contain the true class with the stated confidence. Calibrated "
                f"on {rows['calibration']:,} rows from {sp.valid_year} that the model never "
                f"saw, tested on {rows['test']:,} rows from {sp.test_start_year} on (point "
                f"macro-F1 {r['test_macro_f1']:.3f}). The random split shuffles the same rows, "
                "which makes calibration and test exchangeable, the assumption conformal "
                "guarantees rest on. The gap between the two rows is the cost of drift.",
                "",
                *_md_table(
                    r["overall"],
                    [
                        "split",
                        "score",
                        "confidence",
                        "n",
                        "coverage",
                        "mean_set_size",
                        "singleton_share",
                        "empty_share",
                    ],
                ),
            ]
            if r.get("figure"):
                lines += ["", f"![Coverage by year]({rel(r['figure'], rep)})"]
            lines += ["", "### Coverage by test year", "", *_md_table(r["by_year"], n=60)]
            lines += [
                "",
                "### Coverage by true class (time split)",
                "",
                *_md_table(r["by_class"], n=60),
            ]
    r = results.get("spatial_cv")
    if r:
        lines += ["", "## Spatial cross-validation", *_status(r)]
        if r["status"] == "done":
            sc = cfg.evaluate.spatial_cv
            lines += [
                "",
                f"{r['rows']:,} labelled rows with coordinates in {r['blocks']:,} blocks of "
                f"{sc.block_deg:g}° x {sc.block_deg:g}°; {sc.n_splits} folds, {sc.rounds} rounds, "
                f"parameters from {r['params_from']}. Random folds put neighbouring targets "
                "in both training and test data; block folds hold whole areas out. The gap "
                "between the two is how much of the score comes from spatial autocorrelation.",
                "",
                *_md_table(r["summary"]),
                "",
                *_md_table(r["table"]),
            ]
            if r.get("figure"):
                lines += ["", f"![Spatial CV]({rel(r['figure'], rep)})"]
    r = results.get("sdmetrics")
    if r:
        lines += ["", "## SDMetrics (second opinion on the synthetic sample)", *_status(r)]
        if r["status"] == "done":
            props = {**r["quality_properties"], **r["diagnostic_properties"]}
            lines += [
                "",
                f"Training rows vs synthetic rows ({r['rows']['real']:,} each; coordinates as two "
                f"numbers). Quality score {r['quality_score']:.3f} as reported, "
                f"{r.get('quality_score_shared_bins', r['quality_score']):.3f} with shared bins (below); "
                f"diagnostic score {r['diagnostic_score']:.3f}. Pairs whose real association is "
                "too weak to compare are left out.",
                "",
                "*Shared bins.* SDMetrics' quality report cuts every numerical column into ten "
                "equal-width bins separately in the real and in the synthetic table, then compares "
                "bin numbers. A few synthetic coordinates far outside the theatre stretch the "
                "synthetic bins, so bin 3 means different longitudes in the two tables. The "
                f"{r.get('pairs_rebinned', 0)} categorical x numerical pairs are therefore scored "
                "again with the real data's bin edges for both tables (the metric's own behaviour "
                f"when called directly): pair trends {props.get('Column Pair Trends') or 0:.3f} as "
                f"reported, {r.get('pair_trends_shared_bins', 0):.3f} with shared bins.",
                "",
                "| property | score |",
                "|---|---|",
                *[f"| {k} | {'' if v is None else f'{v:.3f}'} |" for k, v in props.items()],
                "",
                "### Columns, worst first",
                "",
                *_md_table(r["columns"]),
                "",
                "### Column pairs, worst first (by the shared-bin score)",
                "",
                *_md_table(r["pairs"]),
            ]
            pv = r.get("privacy")
            if pv:
                lines += [
                    "",
                    "### Privacy",
                    "",
                    f"{pv['subsample']:,} synthetic rows against {pv.get('reference_rows', pv['subsample']):,} "
                    "real (and holdout) rows. DCR = distance to the closest "
                    "record: *baseline protection* compares synthetic rows with random data "
                    "(1 = as far from the real rows as random data), *overfitting protection* "
                    "checks that synthetic rows are not closer to the training rows than to the "
                    "holdout. *New row synthesis* is the share of synthetic rows that copy no "
                    f"real row. *Disclosure protection* asks how well {', '.join(pv['known'])} "
                    f"reveal {', '.join(pv['sensitive'])}. THOR is public, non-personal "
                    "historical data; these numbers describe memorisation, not a privacy risk.",
                    "",
                    "| metric | score |",
                    "|---|---|",
                ]
                for k in (
                    "dcr_baseline_protection",
                    "dcr_overfitting_protection",
                    "new_row_synthesis",
                    "disclosure_protection",
                ):
                    if k in pv:
                        v = pv[k]
                        lines.append(
                            f"| {k} | {'' if v is None else f'{v:.3f}'}"
                            f"{' (' + pv[k + '_error'] + ')' if v is None else ''} |"
                        )
    r = results.get("conformance")
    if r:
        lines += ["", "## Conformance: data-quality checks on synthetic rows", *_status(r)]
        if r["status"] == "done":
            lines += [
                "",
                f"The validity and consistency checks of `thor quality`, run on "
                f"{r['rows']['real']:,} real training rows and {r['rows']['synthetic']:,} "
                "synthetic rows over the columns both have. A synthetic share well above the "
                "real one means the generator invents a defect; a lower one means it smooths a "
                f"real defect away. {r['worse'].height} checks are worse on synthetic rows.",
                "",
                *_md_table(
                    r["table"],
                    ["check", "real_status", "real_share", "synthetic_status", "synthetic_share"],
                    n=80,
                ),
            ]
    r = results.get("integrity")
    if r:
        lines += ["", "## Filled-store integrity", *_status(r)]
        if r["status"] == "done":
            lines += ["", f"Invariants: **{r['result']}**."]
            if "checks" in r:
                lines += ["", "| invariant | holds |", "|---|---|"]
                lines += [f"| {k} | {v} |" for k, v in r["checks"].items()]
                lines += ["", "| rows | count |", "|---|---|"]
                lines += [f"| {k} | {v:,} |" for k, v in r["rows"].items()]
            if "error" in r:
                lines += ["", f"`{r['error']}`"]
    out = rep / "evaluation.md"
    rep.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
