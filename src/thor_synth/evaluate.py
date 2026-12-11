"""``thor evaluate``: how good are the imputations, the model and the synthetic data?

Nine independent parts, each skipped (with a reason) when its inputs are missing:

* **imputation**: hide known values in the real holdout (rows the generator never saw), fill
  them with MOSTLY AI and with simple baselines (mode, stratified hot deck, LightGBM in the
  MissForest style, MICE for coordinates), and score each against the truth. Rows are masked
  at random and, for the columns ``thor fill`` imputes, so that they resemble the records
  that really lack the value. The generator is used as in the fill: several draws per row;
* **gap_backtest**: months the generator never saw are filled exactly as real gaps are, and
  compared with what was recorded, next to a bootstrap from the neighbouring months and the
  noise between two halves of the real month;
* **conformal**: split-conformal prediction sets for the ``thor ml`` classifier, calibrated
  on the validation year and tested on later years, next to an exchangeable random split;
  with one threshold for all classes (MAPIE) or one per class, and recalibrated month by
  month;
* **spatial_cv**: random K-fold vs spatial-block cross-validation of the same classifier;
* **sdmetrics**: SDMetrics quality, diagnostic and privacy metrics, a second opinion next to
  the mostlyai-qa report of ``thor synth``;
* **baselines**: two generators that learn almost nothing (independent columns; columns
  independent within a month and country), scored with the measures of the trained generator;
* **sampling** (off by default): the same measures for samples drawn at other sampling
  temperatures and top-p values;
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
from thor_synth.geo import Masks, haversine_km, haversine_km_expr
from thor_synth.io import (
    ID_COL,
    mark_stage,
    rel,
    scan_thor,
    stage_done,
    stratified_sample,
    timed,
    write_json,
    write_table,
)
from thor_synth.stages import Skip
from thor_synth.synth import (
    DATE_PARTS,
    DRAW,
    LATLON,
    SOURCE_ID,
    SynthGenerator,
    deriving,
    draw_many,
    model_columns,
    split_latlon,
    to_model_frame,
)

STAGE = "evaluate"
PARTS = (
    "imputation",
    "gap_backtest",
    "conformal",
    "spatial_cv",
    "sdmetrics",
    "baselines",
    "sampling",
    "conformance",
    "integrity",
)
BACKTEST_METHODS = ("generator", "adjacent_months", "split_half")
OTHER = "__OTHER__"
GENERATOR_METHODS = ("mostly_ai", "mostly_ai_consensus")
AGREEMENT_BINS = (0.2, 0.4, 0.6, 0.8)  # impute_agreement: [0, 0.2), ..., [0.8, 1]
SPREAD_BINS_KM = (10.0, 50.0, 150.0)  # impute_spread_km: < 10, 10-50, 50-150, 150 and more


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


LGB_HOLD = 0.1  # share of the baseline's training rows set aside to choose the rounds
LGB_PATIENCE = 20


def _lgb_params(cfg: Settings, **extra: Any) -> dict[str, Any]:
    return {
        "learning_rate": 0.1,
        "num_leaves": 63,
        "min_data_in_leaf": 20,
        # A floor under the leaf hessian and an L2 penalty keep the multiclass loss finite:
        # without them a leaf of rows the model is already sure about gets a huge value.
        "min_sum_hessian_in_leaf": 1.0,
        "lambda_l2": 1.0,
        "feature_fraction": 0.9,
        "verbose": -1,
        "seed": cfg.seed,
        "deterministic": True,
        "num_threads": 0,
        **extra,
    }


def _fit_lgb(params: dict[str, Any], X: pd.DataFrame, y: np.ndarray, rounds: int) -> Any:
    """Boost for at most ``rounds`` rounds; a tenth of the rows, set aside, chooses how many.

    A fixed number of rounds is not safe here. On the full file the 31-class model of the
    mission function diverged after about 45 rounds (training loss 0.36 -> 27) and then gave
    one class to 87% of the rows: a broken baseline, which flatters whatever it is compared
    with. The rows set aside stop the boosting where their loss is lowest, so a model that
    overfits or diverges is cut back to its best round. Too few rows to set any aside: all
    rows and all rounds.
    """
    import lightgbm as lgb

    hold = np.random.default_rng(params["seed"]).random(len(y)) < LGB_HOLD
    if hold.sum() < 20 or (~hold).sum() < 20:
        return lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds)
    return lgb.train(
        params,
        lgb.Dataset(X[~hold], y[~hold]),
        num_boost_round=rounds,
        valid_sets=[lgb.Dataset(X[hold], y[hold])],
        callbacks=[lgb.early_stopping(LGB_PATIENCE, verbose=False)],
    )


def impute_lightgbm(
    train: pl.DataFrame, test: pl.DataFrame, task: ImputationTask, cfg: Settings
) -> pl.Series:
    """One gradient-boosted model per column (MissForest-style, a single pass)."""
    ec, c = cfg.evaluate.imputation, task.column
    tr = train.filter(pl.col(c).is_not_null())
    X_tr, X_te = _design(tr, test, task.hidden, cfg)
    if c == LATLON:
        out = []
        for y in _coords(tr):
            ok = np.isfinite(y)
            params = _lgb_params(cfg, objective="regression")
            m = _fit_lgb(params, X_tr[ok].reset_index(drop=True), y[ok], ec.lgbm_rounds)
            out.append(np.asarray(m.predict(X_te)))
        return pl.Series(c, [f"{a:.5f},{b:.5f}" for a, b in zip(*out, strict=True)])
    if c in cfg.synth.numeric_columns:
        params = _lgb_params(cfg, objective="regression")
        m = _fit_lgb(params, X_tr, tr[c].cast(pl.Float64).to_numpy(), ec.lgbm_rounds)
        return pl.Series(c, np.asarray(m.predict(X_te))).cast(train.schema[c], strict=False)
    y_str = tr[c].cast(pl.String)
    classes = y_str.value_counts(sort=True)[c].head(ec.max_classes).to_list()
    labels = classes + ([OTHER] if y_str.n_unique() > len(classes) else [])
    code = {v: i for i, v in enumerate(labels)}
    y = np.array([code.get(v, code.get(OTHER, 0)) for v in y_str.to_list()], dtype=np.int32)
    if len(labels) == 1:
        return pl.Series(c, [labels[0]] * test.height, dtype=pl.String)
    params = _lgb_params(cfg, objective="multiclass", num_class=len(labels))
    m = _fit_lgb(params, X_tr, y, ec.lgbm_rounds)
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


def consensus(cfg: Settings, judged: pl.DataFrame, column: str) -> pl.DataFrame:
    """The centre of each record's draws (`fill.judge_draws` output), as ``__centre``.

    A categorical column: the value most draws gave (ties: the one drawn first). A numeric
    column: the median. Coordinates: the draw with the smallest total distance to the others,
    among the draws that fall in the stated country.
    """
    g = f"__gen_{column}"
    first = {"keep": "first", "maintain_order": True}
    if column == LATLON:
        lat, lon = split_latlon(g)
        pts = (
            judged.filter(pl.col("__ok"))
            .select(SOURCE_ID, DRAW, g, lat.alias("__lat"), lon.alias("__lon"))
            .drop_nulls(["__lat", "__lon"])
        )
        pairs = pts.join(
            pts.select(SOURCE_ID, pl.col("__lat").alias("__lat2"), pl.col("__lon").alias("__lon2")),
            on=SOURCE_ID,
        )
        far = haversine_km_expr(
            pl.col("__lat"), pl.col("__lon"), pl.col("__lat2"), pl.col("__lon2")
        ).sum()
        total = pairs.group_by(SOURCE_ID, DRAW, g).agg(far.alias("__far"))
        best = total.sort(SOURCE_ID, "__far", DRAW).unique(SOURCE_ID, **first)
        return best.select(SOURCE_ID, pl.col(g).alias("__centre"))
    counted = judged.filter(pl.col("__acc"))
    if column in cfg.synth.numeric_columns:
        return counted.group_by(SOURCE_ID).agg(
            pl.col(g).cast(pl.Float64, strict=False).median().alias("__centre")
        )
    votes = (
        counted.drop_nulls(g)
        .group_by(SOURCE_ID, g)
        .agg(pl.len().alias("__n"), pl.col(DRAW).min().alias("__first"))
    )
    best = votes.sort([SOURCE_ID, "__n", "__first"], descending=[False, True, False]).unique(
        SOURCE_ID, **first
    )
    return best.select(SOURCE_ID, pl.col(g).alias("__centre"))


def generator_draws(
    cfg: Settings,
    gen: SynthGenerator,
    test: pl.DataFrame,
    task: ImputationTask,
    masks: Masks | None,
) -> dict[str, Any]:
    """The generator used as `thor fill` uses it: `fill.impute.draws` generations per row.

    Every column but the hidden ones is given; those are generated. Returns the prediction
    of each generator method in the row order of ``test``, and ``records`` with the stored
    draw's agreement and spread (the per-record columns of the filled store).
    """
    from thor_synth import fill

    fc, c, hidden = cfg.fill.impute, task.column, task.hidden
    seed = test.select([x for x in test.columns if x != "__truth"])
    res = draw_many(gen, seed, hidden, fc.draws, fc.chunk_rows)
    draws = res.select(
        SOURCE_ID,
        DRAW,
        *[pl.col(x).alias(f"__gen_{x}") for x in hidden],
        *[pl.lit(True).alias(f"__null_{x}") for x in hidden],
    )
    if fill.COUNTRY in seed.columns and fill.COUNTRY not in hidden:
        stated = seed.select(SOURCE_ID, pl.col(fill.COUNTRY).cast(pl.String).alias("__country"))
        draws = draws.join(stated, on=SOURCE_ID)
    judged = fill.judge_draws(cfg, draws, hidden, masks)
    best = fill.summarise_draws(cfg, judged, hidden)
    # a coordinate that no draw could supply is not imputed by the fill: no prediction here
    stored = best.select(
        SOURCE_ID,
        pl.when(pl.col(f"__null_{c}")).then(pl.col(f"__gen_{c}")).alias("__stored"),
        "impute_draws",
        "impute_agreement",
        "impute_spread_km",
    )
    records = (
        seed.select(SOURCE_ID)
        .join(stored, on=SOURCE_ID, how="left", maintain_order="left")
        .join(consensus(cfg, judged, c), on=SOURCE_ID, how="left", maintain_order="left")
    )
    return {
        "mostly_ai": records["__stored"].alias(c),
        "mostly_ai_consensus": records["__centre"].alias(c),
        "records": records,
    }


def _bins(col: str, edges: Sequence[float], unit: str = "") -> pl.Expr:
    """Label each value of ``col`` with its interval between ``edges`` (upper end open)."""
    lo, expr = 0.0, pl.when(pl.col(col).is_null()).then(None)
    for hi in edges:
        expr = expr.when(pl.col(col) < hi).then(pl.lit(f"{lo:g}-{hi:g}{unit}"))
        lo = hi
    last = f"{lo:g}{unit} and more" if unit else f"{lo:g}-1"
    return expr.otherwise(pl.lit(last)).alias("bin")


def agreement_table(
    cfg: Settings, task: ImputationTask, test: pl.DataFrame, records: pl.DataFrame
) -> pl.DataFrame:
    """Is the stored draw right more often where the other draws agree with it?

    Rows of ``test`` grouped by the per-record measure of the filled store: for a categorical
    column `impute_agreement` against the accuracy of the stored draw, for coordinates
    `impute_spread_km` against its distance from the truth. Empty for a numeric column and
    when there is a single draw.
    """
    c = task.column
    if c in cfg.synth.numeric_columns:
        return pl.DataFrame()
    df = records.with_columns(test["__truth"])
    if c == LATLON:
        t_lat, t_lon = _coords(df, "__truth")
        p_lat, p_lon = _coords(df, "__stored")
        df = df.with_columns(pl.Series("__km", haversine_km(t_lat, t_lon, p_lat, p_lon)))
        df = df.filter(pl.col("__km").is_finite() & pl.col("impute_spread_km").is_not_null())
        out = (
            df.with_columns(_bins("impute_spread_km", SPREAD_BINS_KM, " km"))
            .group_by("bin")
            .agg(
                pl.col("impute_spread_km").min().alias("__order"),
                pl.len().alias("n"),
                pl.col("__km").median().alias("median_km"),
                (pl.col("__km") <= cfg.evaluate.imputation.within_km)
                .mean()
                .alias("share_within_km"),
            )
        )
        measure = "impute_spread_km"
    else:
        df = df.filter(pl.col("impute_agreement").is_not_null() & pl.col("__stored").is_not_null())
        hit = pl.col("__stored").cast(pl.String) == pl.col("__truth").cast(pl.String)
        out = (
            df.with_columns(_bins("impute_agreement", AGREEMENT_BINS))
            .group_by("bin")
            .agg(
                pl.col("impute_agreement").min().alias("__order"),
                pl.len().alias("n"),
                hit.mean().alias("accuracy"),
            )
        )
        measure = "impute_agreement"
    if out.height == 0:
        return pl.DataFrame()
    return out.sort("__order").select(
        pl.lit(c).alias("task"),
        pl.lit(measure).alias("measure"),
        "bin",
        "n",
        (pl.col("n") / pl.col("n").sum()).alias("share"),
        pl.exclude("__order", "bin", "n"),
    )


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


def fill_target(cfg: Settings, task: ImputationTask) -> tuple[str, pl.Expr] | None:
    """The `thor fill` target that imputes the task's column: its name and record filter."""
    from thor_synth.fill import with_dependants

    for t in cfg.fill.impute.targets:
        if task.column in with_dependants(cfg, t.columns):
            return t.name, pl.sql_expr(t.where)
    return None


def strata_shares(cfg: Settings, df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Share of the rows of a model frame in each stratum of `structured_strata`."""
    keys = [k for k in cfg.evaluate.imputation.structured_strata if k in model_columns(cfg)]
    out = df.lazy().group_by(keys).len().collect()
    return out.with_columns((pl.col("len") / pl.col("len").sum()).alias("share")).sort(keys)


def strata_distance(have: pl.DataFrame, want: pl.DataFrame) -> float:
    """Total variation distance between two `strata_shares` tables (0 = the same mix)."""
    keys = [c for c in want.columns if c not in ("len", "share")]
    j = have.select(*keys, pl.col("share").alias("a")).join(
        want.select(*keys, pl.col("share").alias("b")),
        on=keys,
        how="full",
        coalesce=True,
        nulls_equal=True,
    )
    return float(0.5 * (j["a"].fill_null(0) - j["b"].fill_null(0)).abs().sum())


def masked_rows(
    cfg: Settings,
    holdout_mf: pl.DataFrame,
    task: ImputationTask,
    seed: int,
    resemble: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Holdout rows where the scored column is known, with every hidden column set to null.

    ``resemble``: the `strata_shares` of a population. Rows are then drawn with a weight of
    that share over the stratum's share among the known rows, so the masked rows have the
    mix of sources, years and aircraft of that population, not of the rows where the value
    happens to be known. A stratum without a known holdout row cannot be drawn.
    """
    known = holdout_mf.filter(pl.col(task.column).is_not_null())
    n = min(cfg.evaluate.imputation.n_rows, known.height)
    if resemble is None or n == 0:
        rows = known.sample(n=n, seed=seed) if n else known
    else:
        keys = [c for c in resemble.columns if c not in ("len", "share")]
        have = strata_shares(cfg, known).select(*keys, pl.col("share").alias("__have"))
        want = resemble.select(*keys, pl.col("share").alias("__want"))
        opts: dict[str, Any] = {"on": keys, "how": "left", "nulls_equal": True}
        w = known.join(have, maintain_order="left", **opts).join(
            want, maintain_order="left", **opts
        )
        weight = (w["__want"].fill_null(0) / w["__have"]).to_numpy()
        n = min(n, int((weight > 0).sum()))
        if n == 0:
            rows = known.clear()
        else:
            pick = np.random.default_rng(seed).choice(
                known.height, size=n, replace=False, p=weight / weight.sum()
            )
            rows = known[np.sort(pick).tolist()]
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
    masks, no_test = None, "no trained generator"
    if generator is not None and any(t.column == LATLON for t in ec.tasks):
        from thor_synth.fill import country_test

        masks, no_test = country_test(cfg)
    rows: list[dict[str, Any]] = []
    designs: list[dict[str, Any]] = []
    agreement: list[pl.DataFrame] = []
    for k, task in enumerate(ec.tasks):
        unknown = [c for c in task.hidden if c not in cols]
        if unknown:
            raise ValueError(f"evaluate.imputation: {unknown} are not generator columns")
        # the records `thor fill` imputes this column for, and their mix of strata
        target, want = fill_target(cfg, task), None
        if target is not None:
            want = strata_shares(cfg, to_model_frame(scan_thor(cfg).filter(target[1]), cfg))
        for design in ec.designs:
            if design == "structured" and (want is None or want.height == 0):
                continue  # no fill target lists the column: nothing to resemble
            test = masked_rows(
                cfg, holdout, task, cfg.seed + 61 + k, want if design == "structured" else None
            )
            if test.height == 0:
                note = "no holdout row with a known value"
                rows.append({"task": task.column, "design": design, "note": note})
                continue
            info: dict[str, Any] = {"task": task.column, "design": design, "n": test.height}
            if want is not None and target is not None:
                known = strata_shares(cfg, holdout.filter(pl.col(task.column).is_not_null()))
                keys = [c for c in want.columns if c not in ("len", "share")]
                reach = want.join(known.select(keys), on=keys, how="semi", nulls_equal=True)
                info |= {
                    "fill_target": target[0],
                    # 0 = the masked rows have the mix of the records the fill imputes
                    "strata_distance": round(strata_distance(strata_shares(cfg, test), want), 4),
                    # share of those records in a stratum that has a known holdout row at all
                    "reachable_share": round(float(reach["share"].sum()), 4),
                }
            designs.append(info)
            drawn: dict[str, Any] | None = None
            draw_seconds = 0.0
            for m in ec.methods:
                base = {
                    "task": task.column,
                    "design": design,
                    "hidden": "+".join(task.hidden),
                    "method": m,
                }
                t0 = time.perf_counter()
                if m in GENERATOR_METHODS:
                    if generator is None:
                        rows.append({**base, "note": "no trained generator (run `thor synth`)"})
                        continue
                    if drawn is None:  # one set of draws serves both generator methods
                        drawn = generator_draws(cfg, generator, test, task, masks)
                        draw_seconds = time.perf_counter() - t0
                        t0 += draw_seconds
                        table_a = agreement_table(cfg, task, test, drawn["records"])
                        if table_a.height:
                            agreement.append(table_a.with_columns(pl.lit(design).alias("design")))
                    pred: pl.Series | None = drawn[m]
                else:
                    pred = methods[m](train, test.drop(["__truth", SOURCE_ID]), task)
                if pred is None:
                    rows.append({**base, "note": "not applicable to a categorical column"})
                    continue
                res = _score(task, test, pred, cfg)
                seconds = time.perf_counter() - t0 + (draw_seconds if m in GENERATOR_METHODS else 0)
                rows.append({**base, **res, "seconds": round(seconds, 2)})
                logger.info(f"imputation {task.column} / {design} / {m}: {_brief(res)}")
    table = pl.DataFrame(rows, infer_schema_length=None)
    fig = fig_imputation(table, cfg)
    return {
        "table": table,
        "designs": pl.DataFrame(designs, infer_schema_length=None),
        "agreement": pl.concat(agreement, how="diagonal_relaxed") if agreement else pl.DataFrame(),
        "draws": cfg.fill.impute.draws,
        "country_test": "applied" if masks is not None else f"not applied: {no_test}",
        "figure": fig,
    }


def _brief(res: dict[str, Any]) -> str:
    if "accuracy" in res:
        return f"accuracy {res['accuracy']:.3f}, TVD {res['tvd']:.3f} (n={res['n']:,})"
    if "median_km" in res:
        return f"median {res['median_km']:.1f} km, p90 {res['p90_km']:.1f} km (n={res['n']:,})"
    return str(res)


# =========================================================================== gap backtest
def binned_tvd(a: pl.Series, b: pl.Series, bins: int = 10) -> float:
    """TVD of two numeric samples over shared bins: the quantiles of ``b`` (nulls a bin too)."""
    ref = b.drop_nulls().cast(pl.Float64)
    if ref.len() == 0 or a.len() == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref.to_numpy(), np.linspace(0, 1, bins + 1)[1:-1]))

    def shares(s: pl.Series) -> np.ndarray:
        v = s.cast(pl.Float64).to_numpy()
        idx = np.where(np.isnan(v), len(edges) + 1, np.searchsorted(edges, v, side="right"))
        return np.bincount(idx.astype(np.int64), minlength=len(edges) + 2) / len(v)

    return float(0.5 * np.abs(shares(a) - shares(b)).sum())


def _cells(df: pl.DataFrame, cfg: Settings, deg: float) -> pl.DataFrame:
    ic = cfg.ingest
    return (
        df.filter(pl.col("is_valid_coord"))
        .select(
            (pl.col(ic.lat_column) / deg).floor().cast(pl.Int32).alias("iy"),
            (pl.col(ic.lon_column) / deg).floor().cast(pl.Int32).alias("ix"),
        )
        .group_by("iy", "ix")
        .len()
    )


def month_similarity(
    sample: pl.DataFrame, ref: pl.DataFrame, cfg: Settings, deg: float
) -> dict[str, float]:
    """How close a sample of records is to a reference sample of the same month.

    Processed-schema frames of the same size. Per-column TVD (numeric columns over the
    reference's deciles), the correlation of record counts per grid cell, the share of the
    sample's points in cells the reference uses, the share of valid coordinates and the
    tonnage per record.
    """
    from thor_synth.describe import tonnage_expr

    s = cfg.synth
    out: dict[str, float] = {}
    cats = [c for c in s.categorical_columns if c not in DATE_PARTS and c != "campaign_phase"]
    for c in cats:
        if c in sample.columns and c in ref.columns:
            # a missing value is a value here: a fill must also leave blank what records lack
            a, b = (x[c].cast(pl.String).fill_null("(missing)") for x in (sample, ref))
            out[f"tvd_{c}"] = tvd(a, b)
    for c in s.numeric_columns:
        if c in sample.columns and c in ref.columns:
            out[f"tvd_{c}"] = binned_tvd(sample[c], ref[c])
    tvds = [v for k, v in out.items() if k.startswith("tvd_") and math.isfinite(v)]
    out["tvd_mean"] = float(np.mean(tvds)) if tvds else float("nan")
    a, b = _cells(sample, cfg, deg), _cells(ref, cfg, deg)
    j = a.join(b, on=["iy", "ix"], how="full", coalesce=True, suffix="_ref").fill_null(0)
    if j.height > 1 and j["len"].std() and j["len_ref"].std():
        out["cell_correlation"] = float(
            np.corrcoef(j["len"].to_numpy(), j["len_ref"].to_numpy())[0, 1]
        )
    n_a = int(a["len"].sum()) if a.height else 0
    if n_a:
        shared = j.filter(pl.col("len_ref") > 0)["len"].sum()
        out["share_in_real_cells"] = float(shared / n_a)
    out["valid_coord_share"] = float(sample["is_valid_coord"].mean() or 0)
    need = {"NUMWEAPONSDELIVERED", "WEAPONTYPEWEIGHT", "WEAPONTYPECLASS"}
    if need <= set(sample.columns):
        out["tons_per_record"] = float(sample.select(tonnage_expr(cfg))["tons"].mean() or 0)
    return out


def gap_backtest(cfg: Settings, generator: SynthGenerator | None) -> dict[str, Any]:
    """Fill fully recorded months as if they were gaps and compare with what was recorded.

    The months of `synth.holdout_months` are kept out of the generator's training data. Here
    each is treated as lost: the gap detector estimates its volume from the neighbouring
    months, the fill plans and seeds it as it does a real gap (`fill.gap_plan`,
    `fill.generate_gaps`), and the generated records are compared with a sample of the real
    ones. Two yardsticks use the same reference sample: records drawn from the months before
    and after (the simplest fill there is), and a second, disjoint sample of the real month
    (the score a perfect fill would get at this sample size).
    """
    from thor_synth import fill
    from thor_synth.ingest import detect_gaps
    from thor_synth.synth import source_columns

    bc, d = cfg.evaluate.gap_backtest, cfg.paths.synth_dir
    months = cfg.synth.backtest_months()
    if not months:
        raise Skip("synth.holdout_months is empty")
    if generator is None:
        raise Skip("no trained generator: run `thor synth` first")
    if not (d / "train.parquet").exists():
        raise Skip("no train/holdout split: run `thor synth` first")
    ym = pl.col("year").cast(pl.Int32) * 100 + pl.col("month").cast(pl.Int32)
    seen = pl.read_parquet(d / "train.parquet", columns=["year", "month"]).filter(
        ym.is_in([y * 100 + m for y, m in months])
    )
    if seen.height:
        raise Skip("the generator was trained on the held-out months: run `thor synth` again")
    real_cov, real_gaps = detect_gaps(cfg, blank=())
    counts = {
        (int(r["year"]), int(r["month"])): r
        for r in real_cov.filter(pl.col("level") == "month").iter_rows(named=True)
    }
    coverage, _ = detect_gaps(cfg, blank=months)
    plan, _, _ = fill.gap_plan(cfg, coverage)
    lost = coverage.filter(pl.col("level") == "month")
    cols = [c for c in source_columns(cfg) if c in scan_thor(cfg).collect_schema().names()]
    extra = [c for c in ("campaign_phase",) if c not in cols]
    rng = np.random.default_rng(cfg.seed + 71)
    rows: list[dict[str, Any]] = []
    volume: list[dict[str, Any]] = []
    for y, m in months:
        label = f"{y}-{m:02d}"
        real_n = int(counts.get((y, m), {}).get("observed") or 0)
        if real_n < 2:
            volume.append({"month": label, "note": "no records in this month"})
            continue
        if counts[(y, m)]["flagged"]:
            volume.append({"month": label, "real": real_n, "note": "flagged as a gap itself"})
            continue
        this = lost.filter((pl.col("year") == y) & (pl.col("month") == m)).row(0, named=True)
        prev, nxt = divmod(y * 12 + m - 2, 12), divmod(y * 12 + m, 12)
        near = [(a, b + 1) for a, b in (prev, nxt)]
        near_n = [int(counts.get(k, {}).get("observed") or 0) for k in near]
        expected = float(this["expected"] or 0)
        adjacent = float(np.mean(near_n))
        volume.append(
            {
                "month": label,
                "real": real_n,
                "detected_as_gap": bool(this["flagged"]),
                "expected_by_detector": round(expected),
                "detector_error": round(expected / real_n - 1, 4),
                "adjacent_months_mean": round(adjacent),
                "adjacent_error": round(adjacent / real_n - 1, 4),
            }
        )
        p = plan.filter(
            (pl.col("level") == "month") & (pl.col("year") == y) & (pl.col("month") == m)
        )
        total = float(p["deficit"].sum()) if p.height else 0.0
        if total <= 0:
            rows.append({"month": label, "note": "the detector plans no records for this month"})
            continue
        n_gen = min(bc.max_rows_per_month, round(total), real_n // 2)
        p = fill.seedable(cfg, p).with_columns(
            (pl.col("deficit") * n_gen / total).round(0).cast(pl.Int64).alias("n")
        )
        with timed(f"gap backtest {label}: generating {int(p['n'].sum()):,} records"):
            made = fill.generate_gaps(cfg, generator, p)
        real = (
            scan_thor(cfg)
            .filter((pl.col("year") == y) & (pl.col("month") == m))
            .select(*cols, *extra)
            .collect()
        )
        near_rows = (
            scan_thor(cfg)
            .filter(ym.is_in([a * 100 + b for a, b in near]))
            .select(*cols, *extra)
            .collect()
        )
        n = min(made.height, real.height // 2)
        if n < 1:
            rows.append({"month": label, "note": "too few records to compare"})
            continue
        order = rng.permutation(real.height)
        ref, other_half = real[order[:n].tolist()], real[order[n : 2 * n].tolist()]
        samples = {
            "generator": made.sample(n=n, seed=cfg.seed + 72),
            "split_half": other_half,
        }
        if near_rows.height:
            pick = rng.integers(0, near_rows.height, n)
            samples["adjacent_months"] = near_rows[pick.tolist()]
        for method in BACKTEST_METHODS:
            if method in samples:
                res = month_similarity(samples[method], ref, cfg, bc.cell_deg)
                rows.append({"month": label, "method": method, "n": n, **res})
        ref_tons = month_similarity(ref, ref, cfg, bc.cell_deg).get("tons_per_record")
        rows.append(
            {
                "month": label,
                "method": "real (reference)",
                "n": n,
                "valid_coord_share": float(ref["is_valid_coord"].mean() or 0),
                "tons_per_record": ref_tons,
            }
        )
    table = pl.DataFrame(rows, infer_schema_length=None)
    vol = pl.DataFrame(volume, infer_schema_length=None)
    if "method" not in table.columns or table["method"].drop_nulls().len() == 0:
        raise Skip("no held-out month could be compared (see eval_gap_backtest_volume.csv)")
    metrics = [c for c in table.columns if c not in ("month", "method", "n", "note")]
    summary = (
        table.filter(pl.col("method").is_not_null())
        .group_by("method", maintain_order=True)
        .agg(pl.col("month").n_unique().alias("months"), *[pl.col(c).mean() for c in metrics])
    )
    return {
        "table": table,
        "volume": vol,
        "summary": summary,
        "months": [f"{y}-{m:02d}" for y, m in months],
        "real_gaps_flagged": real_gaps.height,
    }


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


ONE, PER_CLASS = "one for all classes", "one per class"


def lac_quantile(scores: np.ndarray, level: float) -> float:
    """Split-conformal threshold for the LAC score (1 - probability of the true class).

    The ceil((n + 1) * level)-th smallest calibration score. Infinity, which lets every class
    into the set, when there are too few rows to promise the level.
    """
    n = len(scores)
    k = math.ceil((n + 1) * level)
    return float(np.sort(scores)[k - 1]) if 0 < k <= n else math.inf


def lac_thresholds(
    proba: np.ndarray,
    y: np.ndarray,
    levels: Sequence[float],
    per_class: bool = False,
    min_rows: int = 50,
) -> np.ndarray:
    """Thresholds of shape (n_classes, n_levels) from calibration rows.

    One threshold for all classes promises the coverage on average over rows; a rare class
    can miss it entirely. One threshold per class (Mondrian conformal prediction) calibrates
    each class on its own rows and promises the coverage for each class. A class with fewer
    than ``min_rows`` calibration rows keeps the common threshold.
    """
    score = 1.0 - proba[np.arange(len(y)), y]
    common = np.array([lac_quantile(score, lv) for lv in levels])
    thr = np.tile(common, (proba.shape[1], 1))
    if per_class:
        for c in range(proba.shape[1]):
            own = score[y == c]
            if len(own) >= min_rows:
                thr[c] = [lac_quantile(own, lv) for lv in levels]
    return thr


def lac_sets(proba: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """Boolean sets (n, n_classes, n_levels): a class is in when its score is within its threshold."""
    return (1.0 - proba)[:, :, None] <= thr[None, :, :]


def rolling_sets(
    proba: np.ndarray,
    y: np.ndarray,
    month: np.ndarray,
    test: np.ndarray,
    levels: Sequence[float],
    window: int,
    per_class: bool,
    min_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sets for the test rows, each month calibrated on the ``window`` months before it.

    ``month`` counts months (year * 12 + month). In use this needs the labels of one month
    before the next is predicted. Returns the sets and which rows got one: a month with fewer
    than ``min_rows`` calibration rows before it is left out.
    """
    sets = np.zeros((len(y), proba.shape[1], len(levels)), dtype=bool)
    done = np.zeros(len(y), dtype=bool)
    for m in np.unique(month[test]):
        cal = (month >= m - window) & (month < m)
        if cal.sum() < min_rows:
            continue
        rows = test & (month == m)
        thr = lac_thresholds(proba[cal], y[cal], levels, per_class, min_rows)
        sets[rows] = lac_sets(proba[rows], thr)
        done[rows] = True
    return sets, done


def lowest_class_coverage(sets: np.ndarray, y: np.ndarray, j: int, min_rows: int) -> float:
    """Coverage of the worst-covered class among those with at least ``min_rows`` rows."""
    inside = sets[np.arange(len(y)), y, j]
    cov = [inside[y == c].mean() for c in np.unique(y) if (y == c).sum() >= min_rows]
    return float(min(cov)) if cov else float("nan")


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
    X, y = ml.build_xy(df, spec)
    assert y is not None
    known = y >= 0  # a class the model has no label for can be neither predicted nor covered
    if not known.all():
        df, X, y = df.filter(pl.Series(known)), X[known].reset_index(drop=True), y[known]
    year = df["year"].to_numpy().astype(np.int64)
    month = year * 12 + df["month"].to_numpy().astype(np.int64)
    is_cal, is_te = year == sp.valid_year, year >= sp.test_start_year
    if is_cal.sum() < 50 or is_te.sum() < 50:
        raise Skip(f"too few rows: {is_cal.sum()} for calibration, {is_te.sum()} for testing")
    est = BoosterClassifier(booster, len(spec.classes))
    proba = est.predict_proba(X)
    # exchangeable contrast: calibrate and test on a random half each of the same rows
    pool = np.random.default_rng(cfg.seed).permutation(np.flatnonzero(is_cal | is_te))
    half = len(pool) // 2
    ra, rb = pool[:half], pool[half:]
    levels = cc.confidence_levels
    t_label = f"time ({sp.valid_year} -> {sp.test_start_year}+)"
    r_label = "random (same rows, shuffled)"
    m_label = f"time, recalibrated monthly on the {cc.rolling_months} months before"
    kw = {"per_class": True, "min_rows": cc.min_class_rows}
    # (split, score, thresholds, sets, true classes, years of the rows or None)
    variants: list[tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray | None]] = []
    for score in cc.scores:  # MAPIE
        sets = prediction_sets(est, X[is_cal], y[is_cal], X[is_te], levels, score)
        variants.append((t_label, score, ONE, sets, y[is_te], year[is_te]))
        sets = prediction_sets(est, X.iloc[ra], y[ra], X.iloc[rb], levels, score)
        variants.append((r_label, score, ONE, sets, y[rb], None))
    thr = lac_thresholds(proba[is_cal], y[is_cal], levels, **kw)
    variants.append((t_label, "lac", PER_CLASS, lac_sets(proba[is_te], thr), y[is_te], year[is_te]))
    thr = lac_thresholds(proba[ra], y[ra], levels, **kw)
    variants.append((r_label, "lac", PER_CLASS, lac_sets(proba[rb], thr), y[rb], None))
    rolled = 0
    if cc.rolling_months > 0:
        for per_class in (False, True):
            sets, done = rolling_sets(
                proba, y, month, is_te, levels, cc.rolling_months, per_class, cc.min_class_rows
            )
            rolled = int(done.sum())
            if rolled:
                which = PER_CLASS if per_class else ONE
                variants.append((m_label, "lac", which, sets[done], y[done], year[done]))
    j90 = levels.index(0.9) if 0.9 in levels else len(levels) - 1
    overall, by_year, by_class = [], [], []
    for split, score, which, sets, yt, years in variants:
        head = {"split": split, "score": score, "thresholds": which}
        for j, lv in enumerate(levels):
            overall.append(
                {
                    **head,
                    "confidence": lv,
                    "n": len(yt),
                    **set_stats(sets, yt, j),
                    "lowest_class_coverage": lowest_class_coverage(sets, yt, j, cc.min_class_rows),
                }
            )
        if years is None:
            continue
        for j, lv in enumerate(levels):
            for yr in sorted(set(years.tolist())):
                k = years == yr
                by_year.append(
                    {
                        **head,
                        "confidence": lv,
                        "year": int(yr),
                        "n": int(k.sum()),
                        **set_stats(sets[k], yt[k], j),
                    }
                )
        for ci, name in enumerate(spec.classes):
            k = yt == ci
            if k.any():
                by_class.append(
                    {
                        **head,
                        "confidence": levels[j90],
                        "class": name,
                        "n": int(k.sum()),
                        **set_stats(sets[k], yt[k], j90),
                    }
                )
    cal_counts = np.bincount(y[is_cal], minlength=len(spec.classes))
    point = float(
        f1_score(
            y[is_te],
            proba[is_te].argmax(axis=1),
            average="macro",
            labels=sorted(set(y[is_te].tolist())),
            zero_division=0,
        )
    )
    res = {
        "overall": pl.DataFrame(overall),
        "by_year": pl.DataFrame(by_year),
        "by_class": pl.DataFrame(by_class),
        "rows": {
            "calibration": int(is_cal.sum()),
            "test": int(is_te.sum()),
            "random_halves": [half, len(pool) - half],
            "recalibrated_monthly": rolled,
        },
        "classes_with_own_threshold": [
            c for c, n in zip(spec.classes, cal_counts, strict=True) if n >= cc.min_class_rows
        ],
        "classes_on_common_threshold": [
            c for c, n in zip(spec.classes, cal_counts, strict=True) if n < cc.min_class_rows
        ],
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
    from sdmetrics.reports import DiagnosticReport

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
    meta = _sd_meta(cols, numeric)
    out: dict[str, Any] = {"rows": {"real": len(real), "holdout": len(hold), "synthetic": len(syn)}}
    out |= sd_quality(real, syn, meta, numeric)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diag = DiagnosticReport()
        diag.generate({"thor": real}, {"thor": syn}, meta, verbose=False)
    out["diagnostic_score"] = float(diag.get_score())
    out["diagnostic_properties"] = {
        r["Property"]: _num(r["Score"]) for _, r in diag.get_properties().iterrows()
    }
    if sc.privacy:
        out["privacy"] = privacy_metrics(cfg, real, hold, syn, meta)
    return out


def _sd_meta(cols: Sequence[str], numeric: set[str]) -> dict[str, Any]:
    kinds = {c: {"sdtype": "numerical" if c in numeric else "categorical"} for c in cols}
    return {"tables": {"thor": {"columns": kinds}}}


def sd_quality(
    real: pd.DataFrame, syn: pd.DataFrame, meta: dict[str, Any], numeric: set[str]
) -> dict[str, Any]:
    """SDMetrics quality report of ``syn`` against ``real``, with the shared-bin pair score."""
    from sdmetrics.reports import QualityReport

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = QualityReport()
        q.generate({"thor": real}, {"thor": syn}, meta, verbose=False)
    out: dict[str, Any] = {"quality_score": float(q.get_score())}
    props = q.get_properties()
    out["quality_properties"] = {r["Property"]: _num(r["Score"]) for _, r in props.iterrows()}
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


# =========================================================================== baselines
def quality_checks(cfg: Settings, df: pl.DataFrame) -> dict[str, Any]:
    """The validity and consistency checks of ``thor quality`` on a processed-schema frame."""
    from thor_synth import quality

    ctx = quality.Ctx(cfg=cfg, lf=df.lazy(), names=df.columns, n=df.height)
    return {c.id: c for c in quality.check_validity(ctx) + quality.check_consistency(ctx)}


def baseline_scores(cfg: Settings) -> dict[str, Any]:
    """The trained generator next to two generators that learn almost nothing.

    Every sample has the same number of rows and goes through the same functions: TSTR
    (`synth.tstr`), the SDMetrics quality score, two privacy measures, the quality checks
    of the conformance part and, when `synth.qa` is on, the mostlyai-qa accuracy.
    """
    from thor_synth import baselines

    bc, d = cfg.evaluate.baselines, cfg.paths.synth_dir
    if not (d / "synthetic.parquet").exists():
        raise Skip("no synthetic sample: run `thor synth` first")
    ref = scoring_reference(cfg, bc.n_rows)
    n, trn_mf = ref["rows"], ref["trn_mf"]
    generated = pl.read_parquet(d / "synthetic.parquet")
    samples = {
        "mostly_ai": generated.sample(n=min(n, generated.height), seed=cfg.seed),
        **{
            name: baselines.sample(name, trn_mf, cfg, n, seed=cfg.seed + 81 + i)
            for i, name in enumerate(baselines.NAMES)
        },
    }
    rows = []
    for name, mf in samples.items():
        with timed(f"baselines: scoring {name}"):
            qa = bc.qa and cfg.synth.qa.enabled
            rows.append({"generator": name, **score_sample(cfg, ref, mf, qa=qa)})
    return {"table": pl.DataFrame(rows, infer_schema_length=None), "rows": n}


def scoring_reference(cfg: Settings, n_rows: int) -> dict[str, Any]:
    """The real rows every scored sample is compared with (`score_sample`)."""
    sc, d = cfg.evaluate.sdmetrics, cfg.paths.synth_dir
    if not (d / "train.parquet").exists() or not (d / "holdout.parquet").exists():
        raise Skip("no train/holdout split: run `thor synth` first")
    train = pl.read_parquet(d / "train.parquet")
    holdout = pl.read_parquet(d / "holdout.parquet")
    n = min(n_rows, train.height)
    train = train.sample(n=n, seed=cfg.seed)
    trn_mf, hol_mf = to_model_frame(train, cfg), to_model_frame(holdout, cfg)
    numeric = {*cfg.synth.numeric_columns, "LAT", "LON"}
    k = min(sc.n_rows, n)
    return {
        "rows": n,
        "train": train,
        "holdout": holdout,
        "trn_mf": trn_mf,
        "hol_mf": hol_mf,
        "numeric": numeric,
        "k": k,
        "real_sd": _sd_frame(trn_mf.sample(n=k, seed=cfg.seed), numeric),
        "hold_sd": _sd_frame(hol_mf.sample(n=min(k, hol_mf.height), seed=cfg.seed), numeric),
        "real_checks": quality_checks(cfg, train),
    }


def score_sample(
    cfg: Settings, ref: dict[str, Any], mf: pl.DataFrame, qa: bool = False
) -> dict[str, Any]:
    """One synthetic sample (model frame) through the measures used for the generator."""
    import tempfile

    from thor_synth.synth import from_model_frame, run_qa, tstr

    numeric, k = ref["numeric"], ref["k"]
    syn = from_model_frame(mf, cfg)
    row: dict[str, Any] = {"rows": mf.height}
    res = tstr(cfg, ref["train"], ref["holdout"], syn)
    row |= {
        "tstr_macro_f1": res["TSTR"]["macro_f1"],
        "trtr_macro_f1": res["TRTR"]["macro_f1"],
        "macro_f1_ratio": res["macro_f1_ratio"],
    }
    syn_sd = _sd_frame(mf.sample(n=min(k, mf.height), seed=cfg.seed), numeric)
    cols = [c for c in ref["real_sd"].columns if c in syn_sd.columns]
    meta = _sd_meta(cols, numeric)
    q = sd_quality(ref["real_sd"][cols], syn_sd[cols], meta, numeric)
    row |= {
        "column_shapes": q["quality_properties"].get("Column Shapes"),
        "pair_trends": q["pair_trends_shared_bins"],
        "sd_quality": q["quality_score_shared_bins"],
    }
    if cfg.evaluate.sdmetrics.privacy:
        p = privacy_metrics(cfg, ref["real_sd"][cols], ref["hold_sd"][cols], syn_sd[cols], meta)
        row |= {m: p.get(m) for m in ("new_row_synthesis", "dcr_overfitting_protection")}
    if qa:
        learned = [c for c in ref["trn_mf"].columns if c not in cfg.synth.derived_columns]
        with tempfile.TemporaryDirectory() as tmp:  # the scores, not another HTML report
            out = run_qa(
                cfg,
                mf.select(learned),
                ref["trn_mf"].select(learned),
                ref["hol_mf"].select(learned),
                Path(tmp) / "qa.html",
            )
        row["qa_accuracy"] = (out.get("accuracy") or {}).get("overall")
    found = quality_checks(cfg, syn.with_row_index(ID_COL))
    worse = 0
    for cid, check in found.items():
        real = ref["real_checks"].get(cid)
        if check.status == "skipped" or check.share is None:
            continue
        worse += check.share > ((real.share or 0) if real else 0) + 0.005
    row["checks_worse_than_real"] = worse
    country = found.get("consistency.country_vs_coordinates")
    if country is not None and country.status != "skipped":
        row["outside_stated_country"] = country.share
    return row


def sampling_sensitivity(cfg: Settings, generator: SynthGenerator | None) -> dict[str, Any]:
    """The measures of `score_sample` for samples drawn at other sampling settings.

    A lower temperature (or top-p below 1) makes the generator prefer its most likely values:
    rows look more typical and rare values disappear. The pipeline samples at 1.0 / 1.0, the
    distribution the model learned; this part only shows what the other settings would cost.
    """
    sc = cfg.evaluate.sampling
    if generator is None:
        raise Skip("no trained generator: run `thor synth` first")
    ref = scoring_reference(cfg, sc.n_rows)
    rows = []
    for t in sc.temperatures:
        for p in sc.top_p:
            with timed(f"sampling: temperature {t}, top-p {p}"):
                try:
                    mf = generator.sample(ref["rows"], temperature=t, top_p=p)  # type: ignore[call-arg]
                except TypeError as e:
                    raise Skip(f"this generator has no sampling settings ({e})") from e
                row = {"temperature": t, "top_p": p, **score_sample(cfg, ref, mf)}
                for c in cfg.synth.derived_columns.values():
                    row[f"distinct_{c}"] = mf[c].n_unique()  # rare values go first
                rows.append(row)
    return {"table": pl.DataFrame(rows, infer_schema_length=None), "rows": ref["rows"]}


# =========================================================================== conformance
TONNAGE_GROUPS = ("AIRCRAFT_ROOT", "SOURCERECORD")
TONNAGE_TOP = 5


def tonnage_by_group(real: pl.DataFrame, syn: pl.DataFrame, cfg: Settings) -> pl.DataFrame | None:
    """The tonnage proxy of real and synthetic rows: in all, and where most of it lies.

    The proxy is the one of ``thor describe`` (count x unit weight of ordnance). A few kinds
    of record carry most of the tonnage, so a generator can match every column on its own
    and still lose a large part of it. The first row compares the two samples as a whole;
    the others take, for each column of ``TONNAGE_GROUPS``, the ``TONNAGE_TOP`` values with
    the most real tonnage. None when a column the proxy needs is missing.
    """
    from thor_synth.describe import tonnage_expr

    need = ("WEAPONTYPECLASS", "NUMWEAPONSDELIVERED", "WEAPONTYPEWEIGHT")
    if (
        real.height == 0
        or syn.height == 0
        or any(c not in f.columns for c in need for f in (real, syn))
    ):
        return None
    groups = [c for c in TONNAGE_GROUPS if c in real.columns and c in syn.columns]

    def totals(df: pl.DataFrame) -> pl.DataFrame:
        df = df.with_columns(tonnage_expr(cfg))
        stats = [pl.len().cast(pl.Int64).alias("records"), pl.col("tons").sum().alias("tons")]
        parts = [df.select(pl.lit("all records").alias("by"), pl.lit("").alias("value"), *stats)]
        for c in groups:
            value = pl.col(c).cast(pl.String).fill_null("(none)").alias("value")
            parts.append(
                df.group_by(value)
                .agg(stats)
                .select(pl.lit(c).alias("by"), "value", "records", "tons")
            )
        all_tons = float(df["tons"].sum())
        return pl.concat(parts).with_columns(
            (pl.col("records") / df.height).alias("record_share"),
            (pl.col("tons") / pl.col("records")).alias("tons_per_record"),
            (pl.col("tons") / all_tons if all_tons > 0 else pl.lit(None, pl.Float64)).alias(
                "tonnage_share"
            ),
        )

    measures = ["record_share", "tons_per_record", "tonnage_share"]
    r, s = totals(real), totals(syn)
    keep = pl.concat(
        [
            r.filter(pl.col("by") == b)
            .sort("tons", "value", descending=[True, False])
            .head(TONNAGE_TOP if b != "all records" else 1)
            for b in ["all records", *groups]
        ]
    )
    out = keep.select(
        "by",
        "value",
        pl.col("tons").alias("_order"),
        *[pl.col(m).alias(f"real_{m}") for m in measures],
    ).join(
        s.select("by", "value", *[pl.col(m).alias(f"synthetic_{m}") for m in measures]),
        on=["by", "value"],
        how="left",
    )
    # a kind of record the generator never produced: no records, no tonnage
    out = out.with_columns(
        pl.col("synthetic_record_share", "synthetic_tonnage_share").fill_null(0.0)
    )
    order = {b: i for i, b in enumerate(["all records", *groups])}
    cols = [f"{side}_{m}" for m in measures for side in ("real", "synthetic")]
    return (
        out.with_columns(pl.col("by").replace_strict(order, return_dtype=pl.Int64).alias("_by"))
        .sort("_by", "_order", "value", descending=[False, True, False])
        .select("by", "value", *[pl.col(c).round(4) for c in cols])
    )


def conformance(cfg: Settings) -> dict[str, Any]:
    """The validity and consistency checks of ``thor quality`` on real and synthetic rows."""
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
    found = {name: quality_checks(cfg, df) for name, df in frames.items()}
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
    res = {"table": table, "rows": {k: v.height for k, v in frames.items()}, "worse": worse}
    tonnage = tonnage_by_group(real, syn, cfg)
    if tonnage is not None:
        whole = tonnage.row(0, named=True)
        res["tonnage"] = tonnage
        res["tons_per_record"] = {k: whole[f"{k}_tons_per_record"] for k in ("real", "synthetic")}
    return res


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
    if "design" in scored.columns:  # one panel per task: the design every task has
        scored = scored.filter(pl.col("design") == scored["design"][0]) if scored.height else scored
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
        colors = [
            plotting.SYNTH_COLOR if m in GENERATOR_METHODS else plotting.REAL_COLOR for m in names
        ]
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
        ax.set_title(task, loc="left", fontsize=10, pad=18)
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
    """Coverage by test year: the fixed calibration, and per-class thresholds recalibrated monthly."""
    if by_year.height == 0:
        return None
    score = by_year["score"][0]
    fixed = by_year.filter(
        (pl.col("split") == by_year["split"][0])
        & (pl.col("score") == score)
        & (pl.col("thresholds") == ONE)
    )
    moving = by_year.filter(
        pl.col("split").str.contains("recalibrated") & (pl.col("thresholds") == PER_CLASS)
    )
    rnd = overall.filter(
        pl.col("split").str.starts_with("random")
        & (pl.col("score") == score)
        & (pl.col("thresholds") == ONE)
    )
    note = ", ".join(
        f"{r['confidence']:.0%}: {r['coverage']:.1%}" for r in rnd.iter_rows(named=True)
    )
    panels = [
        (
            fixed,
            f"One threshold, calibrated on {cfg.ml.split.valid_year} ({score.upper()} score)",
            f"dashed = target. Random split: {note}",
        )
    ]
    if moving.height:
        panels.append(
            (
                moving,
                "One threshold per class, recalibrated monthly",
                f"calibrated on the {cfg.evaluate.conformal.rolling_months} months before each test month",
            )
        )
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.4 * len(panels), 3.6), sharey=True, squeeze=False
    )
    low = min(float(d["coverage"].min()) for d, _, _ in panels)
    for ax, (d, title, sub) in zip(axes[0], panels, strict=True):
        for i, lv in enumerate(sorted(set(d["confidence"].to_list()))):
            one = d.filter(pl.col("confidence") == lv).sort("year")
            color = plotting.PALETTE[i]
            ax.plot(
                one["year"],
                one["coverage"],
                marker="o",
                color=color,
                lw=2,
                ms=6,
                label=f"{lv:.0%} target",
            )
            ax.axhline(lv, color=color, lw=1, ls=(0, (3, 3)), alpha=0.8)
        ax.set_ylim(min(0.5, low - 0.05), 1.0)
        ax.set_xlabel("test year")
        ax.set_xticks(sorted(set(d["year"].to_list())))
        ax.set_title(title, loc="left", fontsize=11, pad=20)
        plotting.subtitle(ax, sub)
    axes[0][0].set_ylabel("share of true classes inside the set")
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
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
    ax.set_title("Random vs spatial-block cross-validation", loc="left", fontsize=11, pad=20)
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
        "gap_backtest": e.gap_backtest.enabled,
        "conformal": e.conformal.enabled,
        "spatial_cv": e.spatial_cv.enabled,
        "sdmetrics": e.sdmetrics.enabled,
        "baselines": e.baselines.enabled,
        "sampling": e.sampling.enabled,
        "conformance": e.conformance,
        "integrity": e.integrity,
    }
    return [p for p in PARTS if flags[p]]


def outputs(cfg: Settings) -> list[Path]:
    return [cfg.paths.reports_dir / "evaluation.md", cfg.paths.tables_dir / "eval_summary.json"]


def _generator(cfg: Settings, quiet: bool) -> SynthGenerator | None:
    e = cfg.evaluate
    wanted = set(GENERATOR_METHODS) & set(e.imputation.methods)
    if not wanted and not e.gap_backtest.enabled and not e.sampling.enabled:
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
    if {"imputation", "gap_backtest", "sampling"} & set(chosen) and generator is None:
        generator = _generator(cfg, quiet)
    if generator is not None:
        generator = deriving(generator, cfg)
    jobs: dict[str, Callable[[], dict[str, Any]]] = {
        "imputation": lambda: imputation(cfg, generator),
        "gap_backtest": lambda: gap_backtest(cfg, generator),
        "conformal": lambda: conformal(cfg),
        "spatial_cv": lambda: spatial_cv(cfg),
        "sdmetrics": lambda: sdmetrics_eval(cfg),
        "baselines": lambda: baseline_scores(cfg),
        "sampling": lambda: sampling_sensitivity(cfg, generator),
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
    failed = [p for p, r in results.items() if r["status"] == "error"]
    if failed:  # not marked: the next run tries again
        raise RuntimeError(f"evaluate parts failed: {failed} (see the log and evaluation.md)")
    if parts is None:
        mark_stage(cfg, STAGE, outputs(cfg))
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
    ("imputation", "designs"): "eval_imputation_designs",
    ("imputation", "agreement"): "eval_imputation_agreement",
    ("gap_backtest", "table"): "eval_gap_backtest",
    ("gap_backtest", "volume"): "eval_gap_backtest_volume",
    ("gap_backtest", "summary"): "eval_gap_backtest_summary",
    ("conformal", "overall"): "eval_conformal",
    ("conformal", "by_year"): "eval_conformal_by_year",
    ("conformal", "by_class"): "eval_conformal_by_class",
    ("spatial_cv", "table"): "eval_spatial_cv",
    ("sdmetrics", "columns"): "eval_sdmetrics_columns",
    ("sdmetrics", "pairs"): "eval_sdmetrics_worst_pairs",
    ("baselines", "table"): "eval_baselines",
    ("sampling", "table"): "eval_sampling",
    ("conformance", "table"): "eval_conformance",
    ("conformance", "tonnage"): "eval_tonnage",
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


def _backtest_lines(cfg: Settings, r: dict[str, Any]) -> list[str]:
    bc = cfg.evaluate.gap_backtest
    s, lower = r["summary"], ("tvd_mean",)
    by = {row["method"]: row for row in s.to_dicts()}
    lines = [
        "",
        f"Can the fill restore a month it has never seen? {', '.join(r['months'])} are fully "
        "recorded, and no record of them was in the generator's training data "
        "(`synth.holdout_months`). Each is treated as lost: the gap detector estimates how many "
        "records are missing from the neighbouring months, and the fill seeds and generates "
        "them exactly as it does for a real gap. The generated records are then compared with a "
        "random sample of the records that exist.",
        "",
        "### Volume",
        "",
        "`expected_by_detector` is the volume the fill aims for (the centred rolling median "
        "without the month); `adjacent_months_mean` is the mean of the month before and after. "
        "The errors are relative to the real count.",
        "",
        *_md_table(
            r["volume"],
            [
                "month",
                "real",
                "detected_as_gap",
                "expected_by_detector",
                "detector_error",
                "adjacent_months_mean",
                "adjacent_error",
                "note",
            ],
        ),
        "",
        "### Content",
        "",
        "Three samples of the same size are compared with the same reference sample of the real "
        "month: `generator` (the fill), `adjacent_months` (real records drawn from the month "
        "before and after: the simplest fill there is) and `split_half` (a second, disjoint "
        "sample of the real month: what a perfect fill would score at this sample size). "
        "`tvd_mean` is the mean total variation distance over the generated columns (0 = same "
        "distribution; a missing value counts as a value). `cell_correlation` is the "
        f"correlation of record counts per {bc.cell_deg:g}-degree cell, `share_in_real_cells` "
        "the share of points in cells where the real month has records. Mean over the months:",
        "",
        *_md_table(
            s,
            [
                "method",
                "months",
                "tvd_mean",
                "cell_correlation",
                "share_in_real_cells",
                "valid_coord_share",
                "tons_per_record",
            ],
        ),
    ]
    g, a, h = by.get("generator"), by.get("adjacent_months"), by.get("split_half")
    if g and a and h:
        verdict = []
        for key, name in (("tvd_mean", "column distributions"), ("cell_correlation", "the map")):
            gv, av, hv = g.get(key), a.get(key), h.get(key)
            if None in (gv, av, hv):
                continue
            better = gv < av if key in lower else gv > av
            verdict.append(
                f"on {name} the generator is {'closer to' if better else 'further from'} the real "
                f"month than the neighbouring months are ({key} {gv:.3f} against {av:.3f}; "
                f"two halves of the real month score {hv:.3f})"
            )
        if verdict:
            lines += ["", "Read from the table: " + "; ".join(verdict) + "."]
    lines += [
        "",
        "Per month and column: `tables/eval_gap_backtest.csv`. A fill that scores like "
        "`adjacent_months` adds nothing over copying the neighbouring months; the distance to "
        "`split_half` is what no method can close. The real gaps are harder than these months "
        "in one respect: they were not lost at random.",
    ]
    return lines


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
                        "design",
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
                    n=80,
                ),
            ]
            if r.get("figure"):
                lines += ["", f"![Imputation accuracy]({rel(r['figure'], rep)})"]
            k = r.get("draws", 1)
            lines += [
                "",
                f"`mostly_ai` is the generator used as `thor fill` uses it: {k} "
                f"generation{'s' if k != 1 else ''} per row, of which one is kept (for coordinates "
                "the first that falls in the row's stated country; the country test was "
                f"{r.get('country_test', 'not applied')}). `mostly_ai_consensus` is the value most "
                "of those generations agree on (for coordinates the most central one): a better "
                "single guess, but a column filled with it loses the spread of the real values. "
                f"Coordinates count as near within {ec.within_km:g} km.",
            ]
            d = r.get("designs")
            if d is not None and d.height and "fill_target" in d.columns:
                lines += [
                    "",
                    "### Which rows are masked",
                    "",
                    "In the `random` design the masked rows are a random sample of the holdout "
                    "rows with a known value. The values `thor fill` imputes are missing for a "
                    "reason (a source system that did not record them), so the `structured` "
                    "design draws the masked rows to match the records the fill really imputes, "
                    f"by {', '.join(f'`{s}`' for s in ec.structured_strata)}. It is the design to "
                    "read for those columns. `strata_distance` is the total variation distance "
                    "between the masked rows and those records (0 = the same mix); "
                    "`reachable_share` is the share of those records in a stratum that has a "
                    "holdout row with a known value at all. Even the structured rows had a "
                    "recorded value, so what cannot be recorded stays out of reach of any masking "
                    "test.",
                    "",
                    *_md_table(
                        d,
                        [
                            "task",
                            "design",
                            "fill_target",
                            "n",
                            "strata_distance",
                            "reachable_share",
                        ],
                    ),
                ]
            else:
                lines += [
                    "",
                    "Holdout values are missing *completely at random* here (we hid them); the "
                    "values `thor fill` imputes are missing for a reason (a source system that "
                    "did not record them), so these scores are an upper bound on the accuracy "
                    "there.",
                ]
            a = r.get("agreement")
            if a is not None and a.height:
                lines += [
                    "",
                    "### Does the per-record agreement mean anything?",
                    "",
                    "Every imputed copy in the filled store carries `impute_agreement` (share of "
                    "the other generations with the same categorical values as the stored one) "
                    "and `impute_spread_km` (median distance of their coordinates from the stored "
                    "one). On the masked rows the truth is known, so the stored draw can be "
                    "scored within each band of those two measures:",
                    "",
                    *_md_table(
                        a,
                        [
                            "task",
                            "design",
                            "measure",
                            "bin",
                            "n",
                            "share",
                            "accuracy",
                            "median_km",
                            "share_within_km",
                        ],
                        n=80,
                    ),
                ]
    r = results.get("gap_backtest")
    if r:
        lines += ["", "## Gap filling: backtest on recorded months", *_status(r)]
        if r["status"] == "done":
            lines += _backtest_lines(cfg, r)
    r = results.get("conformal")
    if r:
        lines += ["", "## Conformal prediction sets", *_status(r)]
        if r["status"] == "done":
            rows, cc = r["rows"], cfg.evaluate.conformal
            common = r["classes_on_common_threshold"]
            lines += [
                "",
                f"The `thor ml` classifier ({cfg.ml.target}) gives a *set* of classes per row "
                f"that should contain the true class with the stated confidence. Calibrated "
                f"on {rows['calibration']:,} rows from {sp.valid_year} outside the sample the "
                f"model was trained on, tested on {rows['test']:,} rows from "
                f"{sp.test_start_year} on (point macro-F1 {r['test_macro_f1']:.3f}). The random "
                "split shuffles the same rows, which makes calibration and test exchangeable, "
                "the assumption conformal guarantees rest on. The gap between the two is the "
                "cost of drift.",
                "",
                "Three ways to calibrate are compared:",
                "",
                "* **one threshold for all classes** (MAPIE, scores `lac` and `aps`): the "
                "coverage holds on average over rows, so a rare class can be left out of every "
                "set while the average still looks right;",
                "* **one threshold per class** (LAC score, computed here): each class is "
                "calibrated on its own rows and the coverage holds for each class, at the price "
                f"of larger sets. A class with fewer than {cc.min_class_rows} calibration rows "
                "keeps the common threshold"
                + (f" (here: {', '.join(common)})" if common else " (here: none)")
                + ";",
                *(
                    [
                        f"* **recalibrated monthly**: the thresholds for a test month come from "
                        f"the {cc.rolling_months} months before it, which needs the labels of "
                        f"each month before the next is predicted ({rows['recalibrated_monthly']:,} "
                        "test rows have enough rows before them)."
                    ]
                    if rows.get("recalibrated_monthly")
                    else []
                ),
                "",
                f"`lowest_class_coverage` is the coverage of the worst-covered class among "
                f"those with at least {cc.min_class_rows} test rows.",
                "",
                *_md_table(
                    r["overall"],
                    [
                        "split",
                        "score",
                        "thresholds",
                        "confidence",
                        "n",
                        "coverage",
                        "lowest_class_coverage",
                        "mean_set_size",
                        "singleton_share",
                        "empty_share",
                    ],
                    n=60,
                ),
            ]
            if r.get("figure"):
                lines += ["", f"![Coverage by year]({rel(r['figure'], rep)})"]
            lines += ["", "### Coverage by test year", "", *_md_table(r["by_year"], n=120)]
            lines += [
                "",
                "### Coverage by true class (time splits)",
                "",
                *_md_table(r["by_class"], n=120),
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
    r = results.get("baselines")
    if r:
        lines += ["", "## What generators score that learn almost nothing", *_status(r)]
        if r["status"] == "done":
            strata = ", ".join(f"`{s}`" for s in cfg.evaluate.baselines.hot_deck_strata)
            lines += [
                "",
                "A fidelity score needs a floor. `independent` draws every column on its own "
                "from the training rows: each column has exactly the right distribution and no "
                f"relation to any other. `hot_deck` draws {strata} together as they occur and "
                "every other column on its own within that stratum: it knows when and where, "
                "nothing else. Neither is a model. Each sample, and the trained generator's "
                f"(`mostly_ai`), has {r['rows']:,} rows and goes through the same functions. What "
                "`mostly_ai` scores above the two is what the generator learned; a measure on "
                "which all three are close does not tell them apart.",
                "",
                *_md_table(
                    r["table"],
                    [
                        "generator",
                        "macro_f1_ratio",
                        "tstr_macro_f1",
                        "sd_quality",
                        "column_shapes",
                        "pair_trends",
                        "qa_accuracy",
                        "new_row_synthesis",
                        "dcr_overfitting_protection",
                        "outside_stated_country",
                        "checks_worse_than_real",
                    ],
                ),
                "",
                "`macro_f1_ratio`: a classifier trained on the sample against one trained on the "
                "real rows, both tested on the real holdout (TSTR / TRTR). `sd_quality`: SDMetrics "
                "column shapes and pair trends (shared bins). `qa_accuracy`: mostlyai-qa. "
                "`new_row_synthesis`: share of rows that copy no training row. "
                "`outside_stated_country`: share of coordinates outside the row's country. "
                "`checks_worse_than_real`: data-quality checks that fail more often than on the "
                "real rows.",
            ]
    r = results.get("sampling")
    if r:
        lines += ["", "## Sensitivity to the sampling settings", *_status(r)]
        if r["status"] == "done":
            lines += [
                "",
                "Every synthetic row of this project is drawn at temperature 1.0 and top-p 1.0: "
                "the distribution the generator learned. A lower temperature, or a top-p below "
                "1, makes it prefer its most likely values. The same measures as above for "
                f"{r['rows']:,} rows drawn at each setting (the `distinct_` columns count the "
                "values that still occur). This is a sensitivity table, not a tuning result: a "
                "setting chosen for its score here would be chosen on the data it is scored on.",
                "",
                *_md_table(
                    r["table"],
                    [
                        "temperature",
                        "top_p",
                        "macro_f1_ratio",
                        "sd_quality",
                        "column_shapes",
                        "pair_trends",
                        "new_row_synthesis",
                        "outside_stated_country",
                        "checks_worse_than_real",
                        *[c for c in r["table"].columns if c.startswith("distinct_")],
                    ],
                ),
            ]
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
            if r.get("tonnage") is not None:
                per = r["tons_per_record"]
                ratio = per["synthetic"] / per["real"] if per["real"] else math.nan
                lines += [
                    "",
                    "### Tonnage",
                    "",
                    "The tonnage proxy of `thor describe` (number of weapons x unit weight, "
                    "ordnance only), on the same two samples: "
                    f"**{per['synthetic']:.2f} short tons per synthetic record against "
                    f"{per['real']:.2f} per real record** ({ratio:.0%}). A few kinds of record "
                    "carry most of the tonnage, so a generator can match every column on its "
                    "own and still lose tonnage where it pairs them wrongly. The rows below "
                    f"are the {TONNAGE_TOP} values of each column with the most real tonnage: "
                    "`record_share` is the share of the sample's records, `tonnage_share` of "
                    "its tonnage. The same shortfall carries over to the records `thor fill` "
                    "generates for gaps: do not read tonnage off filled months.",
                    "",
                    *_md_table(r["tonnage"], n=40),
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
