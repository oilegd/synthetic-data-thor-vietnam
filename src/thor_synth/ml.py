"""Stage 3 - a small, honest LightGBM study.

Multiclass prediction of ``ml.target`` (default WEAPONTYPECLASS) from date, phase, location,
target, aircraft, service and period-of-day features.

* Stratified sample drawn partition by partition (bounded memory).
* **Time-based split** (train <= 1970, validate 1971, test >= 1972) is the headline result;
  a random split on the same sample is reported as a baseline to show how much an
  i.i.d. split flatters the model.
* LightGBM native categorical handling, early stopping, a small time-boxed Optuna search
  whose result is stored and used again for the same setup.
* Class weights are compared on the validation year; the scored model is then fitted again
  on the training and validation years with the number of trees early stopping found.
* Macro-F1, balanced accuracy, confusion matrix and SHAP (TreeExplainer on a subsample).

The feature builder (:func:`build_xy`) and trainer (:func:`fit`) are reused by the
synthetic-data stage for train-synthetic-test-real (TSTR).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import polars as pl
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.io import mark_stage, rel, stage_done, stratified_sample, write_json, write_table

STAGE = "ml"
OTHER = "__OTHER__"
SOURCE = "SOURCERECORD"


# --------------------------------------------------------------------------- features
@dataclass
class FeatureSpec:
    """Everything needed to turn a processed-schema frame into model inputs consistently."""

    target: str
    categorical: list[str]
    numeric: list[str]
    date: list[str]
    classes: list[str] = field(default_factory=list)
    levels: dict[str, list[str]] = field(default_factory=dict)
    # Numeric features that are a coordinate: blanked where the coordinate is invalid.
    # None (a spec saved before this field existed) means every numeric feature.
    coordinates: list[str] | None = None

    @property
    def features(self) -> list[str]:
        return [*self.date, *self.numeric, *self.categorical]

    @property
    def source_columns(self) -> list[str]:
        cols = {
            self.target,
            "MSNDATE",
            "year",
            "month",
            "is_valid_coord",
            *self.categorical,
            *self.numeric,
        }
        return sorted(cols - {"dayofweek"})


def make_spec(cfg: Settings) -> FeatureSpec:
    m = cfg.ml
    drop = {m.target}
    numeric = [c for c in m.numeric_features if c not in drop]
    return FeatureSpec(
        target=m.target,
        categorical=[c for c in m.categorical_features if c not in drop],
        numeric=numeric,
        date=[c for c in m.date_features if c not in drop],
        coordinates=[c for c in (cfg.ingest.lat_column, cfg.ingest.lon_column) if c in numeric],
    )


def _with_date_features(df: pl.DataFrame) -> pl.DataFrame:
    exprs = []
    if "year" not in df.columns:
        exprs.append(pl.col("MSNDATE").dt.year().cast(pl.Int16).alias("year"))
    if "month" not in df.columns:
        exprs.append(pl.col("MSNDATE").dt.month().cast(pl.Int8).alias("month"))
    exprs.append(pl.col("MSNDATE").dt.weekday().cast(pl.Int8).alias("dayofweek"))
    return df.with_columns(exprs)


def fit_spec(spec: FeatureSpec, df: pl.DataFrame, cfg: Settings) -> FeatureSpec:
    """Learn class list and categorical levels from (training) data."""
    vc = df[spec.target].drop_nulls().value_counts(sort=True)
    keep = vc.filter(pl.col("count") >= cfg.ml.min_class_count)[spec.target].to_list()[
        : cfg.ml.max_target_classes
    ]
    spec.classes = sorted(keep) + ([OTHER] if len(keep) < vc.height else [])
    for c in spec.categorical:
        lv = df[c].drop_nulls().cast(pl.String).value_counts(sort=True)[c].to_list()
        spec.levels[c] = [*lv[: cfg.ml.max_categories - 1], OTHER]
    return spec


def build_xy(df: pl.DataFrame, spec: FeatureSpec) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Model matrix (pandas, categorical dtypes with fixed levels) and encoded target."""
    df = _with_date_features(df)
    if "is_valid_coord" in df.columns:  # invalid coordinates carry no location signal
        coords = spec.numeric if spec.coordinates is None else spec.coordinates
        df = df.with_columns(
            [
                pl.when(pl.col("is_valid_coord")).then(pl.col(c)).alias(c)
                for c in coords
                if c in df.columns
            ]
        )
    cols: dict[str, Any] = {}
    for c in spec.date:
        cols[c] = df[c].cast(pl.Float32).to_numpy()
    for c in spec.numeric:
        cols[c] = (
            df[c].cast(pl.Float32).to_numpy()
            if c in df.columns
            else np.full(df.height, np.nan, dtype=np.float32)
        )
    for c in spec.categorical:
        lv = spec.levels[c]
        s = (
            df[c].cast(pl.String)
            if c in df.columns
            else pl.Series(c, [None] * df.height, dtype=pl.String)
        )
        s = s.to_pandas()
        s = s.where(s.isna() | s.isin(lv), OTHER)
        cols[c] = pd.Categorical(s, categories=lv)
    X = pd.DataFrame(cols)[spec.features]
    y = None
    if spec.target in df.columns:
        t = df[spec.target].cast(pl.String).to_pandas()
        t = t.where(t.isin(spec.classes), OTHER)
        y = pd.Categorical(t, categories=spec.classes).codes.astype(np.int32)
    return X, y


# --------------------------------------------------------------------------- training
def base_params(cfg: Settings, n_classes: int) -> dict[str, Any]:
    p = dict(cfg.ml.lgbm)
    p.pop("n_estimators", None)
    return {
        "objective": "multiclass",
        "num_class": n_classes,
        "metric": "multi_logloss",
        "seed": cfg.seed,
        "deterministic": True,
        "num_threads": os.cpu_count() or 4,
        **{
            k.replace("subsample_freq", "bagging_freq")
            .replace("subsample", "bagging_fraction")
            .replace("colsample_bytree", "feature_fraction"): v
            for k, v in p.items()
        },
    }


def fit(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    params: dict[str, Any],
    n_estimators: int,
    early_stopping: int,
    class_weight: np.ndarray | None = None,
) -> lgb.Booster:
    """Train with early stopping on the validation rows.

    With ``class_weight`` (one weight per class, see :func:`class_weights`) both folds are
    weighted, so the model stops on the loss it is trained on.
    """
    w_tr = w_va = None
    if class_weight is not None:
        scale = class_weight[
            y_tr
        ].mean()  # mean training weight 1: other parameters keep their meaning
        w_tr, w_va = class_weight[y_tr] / scale, class_weight[y_va] / scale
    dtr = lgb.Dataset(X_tr, y_tr, weight=w_tr, free_raw_data=False)
    dva = lgb.Dataset(X_va, y_va, weight=w_va, reference=dtr, free_raw_data=False)
    return lgb.train(
        params,
        dtr,
        num_boost_round=n_estimators,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(0)],
    )


def refit(
    X: pd.DataFrame,
    y: np.ndarray,
    params: dict[str, Any],
    rounds: int,
    class_weight: np.ndarray | None = None,
) -> lgb.Booster:
    """Train on every given row for a fixed number of trees (no rows held back to stop on)."""
    w = None if class_weight is None else class_weight[y] / class_weight[y].mean()
    return lgb.train(
        params, lgb.Dataset(X, y, weight=w, free_raw_data=False), num_boost_round=rounds
    )


def class_weights(y: np.ndarray, n_classes: int, scheme: str) -> np.ndarray | None:
    """One weight per class: ``(n / (k * n_class)) ** p`` over the ``k`` classes present.

    ``balanced`` (p = 1) makes every class count the same in the loss, ``sqrt`` (p = 0.5) goes
    half way, ``none`` returns None. A class without rows gets the largest weight; that only
    matters when the weights of one fold are applied to another.
    """
    if scheme == "none":
        return None
    counts = np.bincount(y, minlength=n_classes).astype(float)
    present = counts > 0
    w = np.zeros(n_classes)
    w[present] = (len(y) / (present.sum() * counts[present])) ** (0.5 if scheme == "sqrt" else 1.0)
    w[~present] = w[present].max()
    return w


def predict(model: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(X, num_iteration=model.best_iteration)).argmax(axis=1)


def evaluate(
    model: lgb.Booster, X: pd.DataFrame, y: np.ndarray, classes: list[str]
) -> dict[str, Any]:
    pred = predict(model, X)
    present = sorted(set(y.tolist()))
    return {
        "n": len(y),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=present, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "best_iteration": int(model.best_iteration or model.current_iteration()),
        "per_class": classification_report(
            y,
            pred,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
        "classes_absent_from_eval": [classes[i] for i in range(len(classes)) if i not in present],
    }


def tune(
    X_tr, y_tr, X_va, y_va, params: dict[str, Any], cfg: Settings
) -> tuple[dict[str, Any], float, pd.DataFrame]:
    """Optuna search: the parameters found, their validation macro-F1 and the trial table."""
    o = cfg.ml.optuna
    present = sorted(set(y_va.tolist()))

    def objective(trial: optuna.Trial) -> float:
        p = {
            **params,
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 50.0, log=True),
        }
        m = fit(
            X_tr, y_tr, X_va, y_va, p, o.n_estimators, max(10, cfg.ml.early_stopping_rounds // 2)
        )
        return float(
            f1_score(y_va, predict(m, X_va), average="macro", labels=present, zero_division=0)
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.seed)
    )
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=o.n_trials, timeout=o.timeout_seconds)
    trials = study.trials_dataframe(attrs=("number", "value", "params", "duration", "state"))
    logger.info(
        f"optuna: {len(study.trials)} trials in {time.perf_counter() - t0:.0f}s, best validation macro-F1 {study.best_value:.4f}"
    )
    return dict(study.best_params), float(study.best_value), trials


def params_path(cfg: Settings) -> Path:
    return cfg.paths.tables_dir / "ml_best_params.json"


def search_signature(
    cfg: Settings, spec: FeatureSpec, n_train: int, n_valid: int
) -> dict[str, Any]:
    """Everything a search result depends on; a stored result is used only for the same."""
    m = cfg.ml
    sig = {
        "target": spec.target,
        "features": spec.features,
        "classes": spec.classes,
        "split": m.split.model_dump(),
        "rows": {"train": n_train, "valid": n_valid},
        "seed": cfg.seed,
        "lgbm": dict(m.lgbm),
        "search_trees": m.optuna.n_estimators,
        "early_stopping_rounds": m.early_stopping_rounds,
    }
    return json.loads(json.dumps(sig, sort_keys=True, default=str))


def tuned_params(
    cfg: Settings, spec: FeatureSpec, X_tr, y_tr, X_va, y_va, params: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Tuned parameters and where they come from: a stored search or a new one.

    The search is limited by wall-clock time, so the same setup stops after a different
    number of trials on a faster or slower machine. Its result is therefore written next to
    the reports and used again. A new search runs when the file is missing, was found for
    another setup (:func:`search_signature`), or ``ml.optuna.reuse`` is false.
    """
    sig = search_signature(cfg, spec, len(y_tr), len(y_va))
    path = params_path(cfg)
    if cfg.ml.optuna.reuse and path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("signature") == sig:
            logger.info(
                f"optuna: using the stored search result from {path.name} "
                f"({stored['trials']} trials, validation macro-F1 {stored['best_value']:.4f})"
            )
            info = {"reused": True, "trials": stored["trials"], "best_value": stored["best_value"]}
            return {**params, **stored["params"]}, info
        logger.info(f"optuna: {path.name} belongs to another setup, searching again")
    found, value, trials = tune(X_tr, y_tr, X_va, y_va, params, cfg)
    for c in trials.columns:
        if trials[c].dtype.kind == "m":
            trials[c] = trials[c].dt.total_seconds()
        elif trials[c].dtype.kind == "M":
            trials[c] = trials[c].astype(str)
    write_table(pl.from_pandas(trials), path.with_name("ml_optuna_trials.csv"))
    write_json(
        {"signature": sig, "params": found, "best_value": value, "trials": len(trials)}, path
    )
    return {**params, **found}, {"reused": False, "trials": len(trials), "best_value": value}


# --------------------------------------------------------------------------- figures
def fig_confusion(cm: np.ndarray, classes: list[str], path: Path, title: str) -> Path:
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = cm / cm.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(np.nan_to_num(norm), cmap=plotting.SEQ_CMAP, vmin=0, vmax=100)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.grid(False)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] > 0:
                v = norm[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if v > 55 else plotting.INK,
                )
    ax.set_title(title, pad=20)
    plotting.subtitle(
        ax, "Row-normalised (% of true class); empty rows = class absent from the test years"
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    return plotting.finish(fig, path)


def fig_split_comparison(metrics: dict[str, dict[str, Any]], path: Path) -> Path:
    names = ["macro_f1", "balanced_accuracy", "accuracy"]
    labels = ["Macro-F1", "Balanced accuracy", "Accuracy"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.36
    for k, (key, lab) in enumerate(
        [
            ("time_split_test", "time-based split (test 1972+)"),
            ("random_split_test", "random split (baseline)"),
        ]
    ):
        vals = [metrics[key][n] for n in names]
        bars = ax.bar(
            x + (k - 0.5) * (w + 0.02),
            vals,
            width=w,
            color=plotting.PALETTE[k],
            label=lab,
            zorder=2,
        )
        for b, v in zip(bars, vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.01,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=plotting.INK2,
            )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("A random split overstates performance", pad=20)
    plotting.subtitle(ax, "Same sample, same hyper-parameters; only the split differs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return plotting.finish(fig, path)


def shap_figures(
    model: lgb.Booster, X: pd.DataFrame, classes: list[str], cfg: Settings
) -> dict[str, Path]:
    import shap

    n = min(cfg.ml.shap_sample, len(X))
    Xs = X.sample(n=n, random_state=cfg.seed) if len(X) > n else X
    try:
        explainer = shap.TreeExplainer(model)
        sv = np.asarray(explainer.shap_values(Xs))
        method = "shap.TreeExplainer"
    except Exception as exc:  # pragma: no cover - depends on shap/lightgbm versions
        logger.warning(
            f"shap.TreeExplainer failed ({exc!r}); using LightGBM pred_contrib (same TreeSHAP values)"
        )
        raw = model.predict(Xs, pred_contrib=True, num_iteration=model.best_iteration)
        k, f = len(classes), Xs.shape[1]
        sv = np.asarray(raw).reshape(len(Xs), k, f + 1)[:, :, :f].transpose(0, 2, 1)
        method = "lightgbm pred_contrib"
    if (
        sv.ndim == 3 and sv.shape[0] == len(classes) and sv.shape[1] == len(Xs)
    ):  # (k, n, f) legacy layout
        sv = sv.transpose(1, 2, 0)
    if sv.ndim == 3 and sv.shape[-1] == Xs.shape[1] + 1:
        sv = sv[..., :-1]
    if sv.ndim == 2:
        sv = sv[:, :, None]
    mean_abs = np.abs(sv).mean(axis=0)  # (f, k)
    order = np.argsort(mean_abs.sum(axis=1))
    feats = list(Xs.columns)
    out: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    total = mean_abs.sum(axis=1)
    plotting.barh(
        ax, [feats[i] for i in order[::-1]], total[order[::-1]].tolist(), value_fmt="{:.2f}"
    )
    ax.set_title("SHAP feature importance (mean |SHAP|, summed over classes)", pad=20)
    plotting.subtitle(ax, f"{method} on {n:,} test rows")
    out["shap_summary"] = plotting.finish(fig, cfg.paths.figures_dir / "ml_shap_summary.png")

    # beeswarm for the most frequent class in the subsample
    pred = predict(model, Xs)
    k = int(np.bincount(pred, minlength=len(classes)).argmax())
    disp = Xs.copy()
    for c in disp.columns:
        if isinstance(disp[c].dtype, pd.CategoricalDtype):
            disp[c] = disp[c].cat.codes.replace(-1, np.nan)
    expl = shap.Explanation(
        values=sv[:, :, k], data=disp.to_numpy(dtype=float), feature_names=feats
    )
    plt.figure(figsize=(8.5, 5))
    shap.plots.beeswarm(expl, show=False, max_display=len(feats))
    ax = plt.gca()
    ax.set_title(f"SHAP beeswarm for class {classes[k]}", loc="left", pad=12)
    fig = plt.gcf()
    out["shap_beeswarm"] = plotting.finish(fig, cfg.paths.figures_dir / "ml_shap_beeswarm.png")
    write_table(
        pl.DataFrame({"feature": feats, "mean_abs_shap": total.tolist()}).sort(
            "mean_abs_shap", descending=True
        ),
        cfg.paths.tables_dir / "ml_shap_importance.csv",
    )
    return out


# --------------------------------------------------------------------------- driver
def load_sample(cfg: Settings, spec: FeatureSpec) -> pl.DataFrame:
    where = pl.col(spec.target).is_not_null()
    cols = list(dict.fromkeys([*spec.source_columns, "RECORD_ID", SOURCE]))
    return stratified_sample(cfg, cfg.ml.sample_size, columns=cols, where=where)


def model_path(cfg: Settings) -> Path:
    return cfg.paths.models_dir / f"lgbm_{cfg.ml.target.lower()}.joblib"


def outputs(cfg: Settings) -> list[Path]:
    return [
        model_path(cfg),
        params_path(cfg),
        cfg.paths.tables_dir / "ml_metrics.json",
        cfg.paths.tables_dir / "ml_ablation.csv",
        cfg.paths.reports_dir / "ml.md",
    ]


def source_by_split(df: pl.DataFrame, cfg: Settings) -> pl.DataFrame | None:
    """Rows of each source system in the training, validation and test years."""
    if SOURCE not in df.columns:
        return None
    sp = cfg.ml.split
    split = (
        pl.when(pl.col("year") <= sp.train_end_year)
        .then(pl.lit("train"))
        .when(pl.col("year") == sp.valid_year)
        .then(pl.lit("valid"))
        .when(pl.col("year") >= sp.test_start_year)
        .then(pl.lit("test"))
    )
    order = {"train": 0, "valid": 1, "test": 2}
    return (
        df.select(split.alias("split"), pl.col(SOURCE).cast(pl.String).fill_null("(none)"))
        .drop_nulls("split")
        .group_by("split", SOURCE)
        .agg(pl.len().alias("rows"))
        .with_columns((pl.col("rows") / pl.col("rows").sum().over("split")).alias("share"))
        .sort(
            pl.col("split").replace_strict(order, return_dtype=pl.Int8),
            "rows",
            SOURCE,
            descending=[False, True, False],
        )
    )


def _ablation_row(
    variant: str,
    n_features: int,
    weights: str,
    trained_on: str,
    valid: dict[str, Any] | None,
    test: dict[str, Any],
    scored: bool = False,
) -> dict[str, Any]:
    return {
        "variant": variant,
        "features": n_features,
        "class_weights": weights,
        "trained_on": trained_on,
        "trees": test["best_iteration"],
        "valid_macro_f1": valid["macro_f1"] if valid else None,
        "test_macro_f1": test["macro_f1"],
        "test_balanced_accuracy": test["balanced_accuracy"],
        "test_accuracy": test["accuracy"],
        "scored": scored,
    }


def run(cfg: Settings, force: bool = False) -> None:
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return
    mc, sp = cfg.ml, cfg.ml.split
    spec = make_spec(cfg)
    df = load_sample(cfg, spec)
    tr = df.filter(pl.col("year") <= sp.train_end_year)
    va = df.filter(pl.col("year") == sp.valid_year)
    te = df.filter(pl.col("year") >= sp.test_start_year)
    logger.info(
        f"time split: train {tr.height:,} (<= {sp.train_end_year}), valid {va.height:,} ({sp.valid_year}), test {te.height:,} (>= {sp.test_start_year})"
    )
    if min(tr.height, va.height, te.height) == 0:
        raise RuntimeError("time split produced an empty fold; check ml.split and the data range")
    spec = fit_spec(spec, df, cfg)  # class list / levels from the whole sample: fixed label space
    classes, k = spec.classes, len(spec.classes)
    X_tr, y_tr = build_xy(tr, spec)
    X_va, y_va = build_xy(va, spec)
    X_te, y_te = build_xy(te, spec)
    params = base_params(cfg, k)
    best, search = tuned_params(cfg, spec, X_tr, y_tr, X_va, y_va, params)
    n_est = int(mc.lgbm.get("n_estimators", 2000))
    es = mc.early_stopping_rounds
    early, late = f"<= {sp.train_end_year}", f"<= {sp.valid_year}"
    t0 = time.perf_counter()
    ablation: list[dict[str, Any]] = []

    # 1. what the added features are worth: the same fit without them
    left_out = [f for f in mc.ablation_features if f in spec.features]
    if left_out:
        keep = [f for f in spec.features if f not in left_out]
        m0 = fit(X_tr[keep], y_tr, X_va[keep], y_va, best, n_est, es)
        ablation.append(
            _ablation_row(
                "without " + ", ".join(left_out),
                len(keep),
                "none",
                early,
                evaluate(m0, X_va[keep], y_va, classes),
                evaluate(m0, X_te[keep], y_te, classes),
            )
        )

    # 2. class weights: one early-stopped model per scheme, the validation year picks
    valid: dict[str, dict[str, Any]] = {}
    for scheme in mc.class_weights:
        m = fit(X_tr, y_tr, X_va, y_va, best, n_est, es, class_weights(y_tr, k, scheme))
        valid[scheme] = evaluate(m, X_va, y_va, classes)
        ablation.append(
            _ablation_row(
                f"class weights: {scheme}",
                len(spec.features),
                scheme,
                early,
                valid[scheme],
                evaluate(m, X_te, y_te, classes),
            )
        )
    chosen = max(mc.class_weights, key=lambda sch: valid[sch]["macro_f1"])  # first on a tie

    # 3. the scored model: those weights and that many trees, on every year before the test years
    trees = valid[chosen]["best_iteration"]
    X_fit, y_fit = build_xy(pl.concat([tr, va]), spec)
    model = refit(X_fit, y_fit, best, trees, class_weights(y_fit, k, chosen))
    fit_s = time.perf_counter() - t0
    m_time = {
        "time_split_valid": valid[chosen],
        "time_split_test": evaluate(model, X_te, y_te, classes),
    }
    ablation.append(
        _ablation_row(
            "scored model: chosen weights, fitted again",
            len(spec.features),
            chosen,
            late,
            None,
            m_time["time_split_test"],
            scored=True,
        )
    )
    write_table(pl.DataFrame(ablation), cfg.paths.tables_dir / "ml_ablation.csv")

    # random-split baseline on the same sample, built the same way
    idx = np.arange(df.height)
    y_all = build_xy(df, spec)[1]
    strat = y_all if np.bincount(y_all).min() >= 3 else None
    i_tr, i_tmp = train_test_split(idx, test_size=0.4, random_state=cfg.seed, stratify=strat)
    i_va, i_te = train_test_split(
        i_tmp,
        test_size=0.5,
        random_state=cfg.seed,
        stratify=strat[i_tmp] if strat is not None else None,
    )
    Xr = {key: build_xy(df[i], spec) for key, i in {"tr": i_tr, "va": i_va, "te": i_te}.items()}
    r_stop = fit(*Xr["tr"], *Xr["va"], best, n_est, es, class_weights(Xr["tr"][1], k, chosen))
    X_rf, y_rf = build_xy(df[np.concatenate([i_tr, i_va])], spec)
    rmodel = refit(
        X_rf,
        y_rf,
        best,
        r_stop.best_iteration or r_stop.current_iteration(),
        class_weights(y_rf, k, chosen),
    )
    m_rand = {"random_split_test": evaluate(rmodel, *Xr["te"], classes)}

    metrics = {**m_time, **m_rand}
    sources = source_by_split(df, cfg)
    if sources is not None:
        write_table(sources, cfg.paths.tables_dir / "ml_source_by_split.csv")
    summary = {
        "target": spec.target,
        "classes": classes,
        "features": spec.features,
        "sample_rows": df.height,
        "split_sizes": {"train": tr.height, "valid": va.height, "test": te.height},
        "best_params": {key: v for key, v in best.items() if key not in ("num_threads",)},
        "class_weights": chosen,
        "trees": trees,
        "fit_seconds": round(fit_s, 1),
        "search": search,
        "optuna_trials": search["trials"],
        "ablation": ablation,
        "source_by_split": sources.to_dicts() if sources is not None else None,
        **{
            key: {kk: vv for kk, vv in v.items() if kk != "per_class"} for key, v in metrics.items()
        },
    }
    write_json(summary, cfg.paths.tables_dir / "ml_metrics.json")
    rep = pl.DataFrame(
        [
            {
                "split": key,
                "class": c,
                **{m: v.get(m) for m in ("precision", "recall", "f1-score", "support")},
            }
            for key, met in metrics.items()
            for c, v in met["per_class"].items()
            if isinstance(v, dict) and c in classes
        ]
    )
    write_table(rep, cfg.paths.tables_dir / "ml_per_class.csv")

    cm = confusion_matrix(y_te, predict(model, X_te), labels=list(range(k)))
    write_table(
        pl.DataFrame(cm, schema=classes).insert_column(0, pl.Series("true", classes)),
        cfg.paths.tables_dir / "ml_confusion_matrix.csv",
    )
    imp = pl.DataFrame(
        {
            "feature": model.feature_name(),
            "gain": model.feature_importance("gain"),
            "split": model.feature_importance("split"),
        }
    ).sort("gain", descending=True)
    write_table(imp, cfg.paths.tables_dir / "ml_feature_importance.csv")

    figs = {
        "cm": fig_confusion(
            cm,
            classes,
            cfg.paths.figures_dir / "ml_confusion_matrix.png",
            f"Confusion matrix, test {sp.test_start_year}+ (time-based split)",
        ),
        "split": fig_split_comparison(metrics, cfg.paths.figures_dir / "ml_split_comparison.png"),
        **shap_figures(model, X_te, classes, cfg),
    }
    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "spec": spec,
            "params": best,
            "class_weights": chosen,
            "metrics": summary,
        },
        model_path(cfg),
    )
    _write_report(cfg, summary, figs)
    logger.info(
        f"ml done: time-split test macro-F1 {metrics['time_split_test']['macro_f1']:.3f} "
        f"(random split {metrics['random_split_test']['macro_f1']:.3f}), balanced acc "
        f"{metrics['time_split_test']['balanced_accuracy']:.3f}, class weights `{chosen}`, {trees} trees"
    )
    mark_stage(cfg, STAGE, outputs(cfg))


def _ablation_lines(rows: list[dict[str, Any]]) -> list[str]:
    def num(v: float | None) -> str:
        return "" if v is None else f"{v:.3f}"

    out = [
        "| variant | features | class weights | trained on years | trees | validation macro-F1 | test macro-F1 | test balanced accuracy | test accuracy |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        cells = [
            r["variant"],
            str(r["features"]),
            r["class_weights"],
            r["trained_on"],
            f"{r['trees']:,}",
            num(r["valid_macro_f1"]),
            num(r["test_macro_f1"]),
            num(r["test_balanced_accuracy"]),
            num(r["test_accuracy"]),
        ]
        if r["scored"]:
            cells = [f"**{c}**" if c else c for c in cells]
        out.append("| " + " | ".join(cells) + " |")
    return out


def _source_lines(cfg: Settings, rows: list[dict[str, Any]] | None) -> list[str]:
    if not rows:
        return []
    sp = cfg.ml.split
    share = {(r["split"], r[SOURCE]): r["share"] for r in rows}
    names = list(dict.fromkeys(r[SOURCE] for r in sorted(rows, key=lambda r: -r["rows"])))
    top = max((r for r in rows if r["split"] == "test"), key=lambda r: r["share"])
    lines = [
        "",
        "## The time split is nearly a split by source system",
        "",
        f"Share of the sampled rows from each source system (`{SOURCE}`):",
        "",
        f"| source system | train (<= {sp.train_end_year}) | validation ({sp.valid_year}) | test (>= {sp.test_start_year}) |",
        "|---|---:|---:|---:|",
        *(
            f"| {n} | "
            + " | ".join(f"{share.get((part, n), 0.0):.1%}" for part in ("train", "valid", "test"))
            + " |"
            for n in names
        ),
        "",
        f"`{top[SOURCE]}` holds {top['share']:.1%} of the test rows and "
        f"{share.get(('train', top[SOURCE]), 0.0):.1%} of the training rows. The test years "
        "therefore measure a change of reporting system as much as a change over time: the two "
        "cannot be told apart in this file, and the time-split score should be read as the "
        "score on records from a system the model has hardly seen.",
    ]
    return lines


def _write_report(cfg: Settings, s: dict[str, Any], figs: dict[str, Path]) -> None:
    rep = cfg.paths.reports_dir
    sp = cfg.ml.split
    t, r, v = s["time_split_test"], s["random_split_test"], s["time_split_valid"]
    search = s["search"]
    how = (
        f"the stored result of an earlier search with the same setup ({search['trials']} trials, "
        f"`{params_path(cfg).name}`)"
        if search["reused"]
        else f"{search['trials']} trials (time-boxed to {cfg.ml.optuna.timeout_seconds}s); the result is "
        f"stored in `{params_path(cfg).name}` and used again for the same setup"
    )
    lines = [
        f"# LightGBM: predicting `{s['target']}`",
        "",
        f"Sample: {s['sample_rows']:,} records (proportional per partition). Features: {', '.join(f'`{f}`' for f in s['features'])}.",
        f"Classes ({len(s['classes'])}): {', '.join(s['classes'])}.",
        "",
        "| split | n | macro-F1 | balanced accuracy | accuracy |",
        "|---|---:|---:|---:|---:|",
        f"| validation {sp.valid_year} (time; model trained on years <= {sp.train_end_year}) | {v['n']:,} | {v['macro_f1']:.3f} | {v['balanced_accuracy']:.3f} | {v['accuracy']:.3f} |",
        f"| **test {sp.test_start_year}+ (time)** | {t['n']:,} | **{t['macro_f1']:.3f}** | **{t['balanced_accuracy']:.3f}** | {t['accuracy']:.3f} |",
        f"| test (random split baseline) | {r['n']:,} | {r['macro_f1']:.3f} | {r['balanced_accuracy']:.3f} | {r['accuracy']:.3f} |",
        "",
        f"The scored model is built in two steps. A model trained on years <= {sp.train_end_year} stops "
        f"early on {sp.valid_year}: that fixes the number of trees ({s['trees']:,}) and, by validation "
        f"macro-F1, the class weights (`{s['class_weights']}`). The model is then fitted again with "
        f"these settings on all years <= {sp.valid_year}, so the year closest to the test years is "
        "used for training and not only for stopping. The random-split baseline is built the same way.",
        "",
        f"Classes absent from the time-split test years: {t['classes_absent_from_eval'] or 'none'}.",
        f"Optuna: {how}; objective = validation macro-F1.",
        "",
        "## What moved the result",
        "",
        f"One change per row, same hyper-parameters. Rows trained on years <= {sp.train_end_year} stop "
        f"early on {sp.valid_year}. Class weights are `(n / (classes x n_class)) ** p` per record with "
        "p = 0 (`none`), 0.5 (`sqrt`) or 1 (`balanced`). Only the validation column chose anything: "
        "the test scores of the other rows are shown for comparison.",
        "",
        *_ablation_lines(s["ablation"]),
        *_source_lines(cfg, s.get("source_by_split")),
        "",
        f"![split]({rel(figs['split'], rep)})",
        "",
        f"![cm]({rel(figs['cm'], rep)})",
        "",
        f"![shap]({rel(figs['shap_summary'], rep)})",
        "",
        f"![beeswarm]({rel(figs['shap_beeswarm'], rep)})",
        "",
        "Reading: the gap between the random and the time-based split is the cost of distribution shift "
        "(new aircraft, weapons, theatres and a new reporting system after 1971). The time-based number is the honest one.",
    ]
    (rep / "ml.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
