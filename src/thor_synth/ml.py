"""Stage 3 - a small, honest LightGBM study.

Multiclass prediction of ``ml.target`` (default WEAPONTYPECLASS) from date, phase, location,
target, aircraft, service and period-of-day features.

* Stratified sample drawn partition by partition (bounded memory).
* **Time-based split** (train <= 1970, validate 1971, test >= 1972) is the headline result;
  a random split on the same sample is reported as a baseline to show how much an
  i.i.d. split flatters the model.
* LightGBM native categorical handling, early stopping, a small time-boxed Optuna search.
* Macro-F1, balanced accuracy, confusion matrix and SHAP (TreeExplainer on a subsample).

The feature builder (:func:`build_xy`) and trainer (:func:`fit`) are reused by the
synthetic-data stage for train-synthetic-test-real (TSTR).
"""

from __future__ import annotations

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
    return FeatureSpec(
        target=m.target,
        categorical=[c for c in m.categorical_features if c not in drop],
        numeric=[c for c in m.numeric_features if c not in drop],
        date=[c for c in m.date_features if c not in drop],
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
        df = df.with_columns(
            [
                pl.when(pl.col("is_valid_coord")).then(pl.col(c)).alias(c)
                for c in spec.numeric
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
) -> lgb.Booster:
    dtr = lgb.Dataset(X_tr, y_tr, free_raw_data=False)
    dva = lgb.Dataset(X_va, y_va, reference=dtr, free_raw_data=False)
    return lgb.train(
        params,
        dtr,
        num_boost_round=n_estimators,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(0)],
    )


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
) -> tuple[dict[str, Any], pd.DataFrame]:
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
    best = {**params}
    for k, v in study.best_params.items():
        best[k] = v
    return best, trials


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
    return stratified_sample(
        cfg, cfg.ml.sample_size, columns=[*spec.source_columns, "RECORD_ID"], where=where
    )


def model_path(cfg: Settings) -> Path:
    return cfg.paths.models_dir / f"lgbm_{cfg.ml.target.lower()}.joblib"


def outputs(cfg: Settings) -> list[Path]:
    return [
        model_path(cfg),
        cfg.paths.tables_dir / "ml_metrics.json",
        cfg.paths.reports_dir / "ml.md",
    ]


def run(cfg: Settings, force: bool = False) -> None:
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return
    sp = cfg.ml.split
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
    X_tr, y_tr = build_xy(tr, spec)
    X_va, y_va = build_xy(va, spec)
    X_te, y_te = build_xy(te, spec)
    params = base_params(cfg, len(spec.classes))
    best, trials = tune(X_tr, y_tr, X_va, y_va, params, cfg)
    for c in trials.columns:
        if trials[c].dtype.kind == "m":
            trials[c] = trials[c].dt.total_seconds()
        elif trials[c].dtype.kind == "M":
            trials[c] = trials[c].astype(str)
    write_table(pl.from_pandas(trials), cfg.paths.tables_dir / "ml_optuna_trials.csv")
    n_est = int(cfg.ml.lgbm.get("n_estimators", 2000))
    t0 = time.perf_counter()
    model = fit(X_tr, y_tr, X_va, y_va, best, n_est, cfg.ml.early_stopping_rounds)
    fit_s = time.perf_counter() - t0
    m_time = {
        "time_split_valid": evaluate(model, X_va, y_va, spec.classes),
        "time_split_test": evaluate(model, X_te, y_te, spec.classes),
    }

    # random-split baseline on the same sample, same hyper-parameters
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
    Xr = {k: build_xy(df[i], spec) for k, i in {"tr": i_tr, "va": i_va, "te": i_te}.items()}
    rmodel = fit(*Xr["tr"], *Xr["va"], best, n_est, cfg.ml.early_stopping_rounds)
    m_rand = {"random_split_test": evaluate(rmodel, *Xr["te"], spec.classes)}

    metrics = {**m_time, **m_rand}
    summary = {
        "target": spec.target,
        "classes": spec.classes,
        "features": spec.features,
        "sample_rows": df.height,
        "split_sizes": {"train": tr.height, "valid": va.height, "test": te.height},
        "best_params": {k: v for k, v in best.items() if k not in ("num_threads",)},
        "fit_seconds": round(fit_s, 1),
        "optuna_trials": len(trials),
        **{k: {kk: vv for kk, vv in v.items() if kk != "per_class"} for k, v in metrics.items()},
    }
    write_json(summary, cfg.paths.tables_dir / "ml_metrics.json")
    rep = pl.DataFrame(
        [
            {
                "split": k,
                "class": c,
                **{m: v.get(m) for m in ("precision", "recall", "f1-score", "support")},
            }
            for k, met in metrics.items()
            for c, v in met["per_class"].items()
            if isinstance(v, dict) and c in spec.classes
        ]
    )
    write_table(rep, cfg.paths.tables_dir / "ml_per_class.csv")

    cm = confusion_matrix(y_te, predict(model, X_te), labels=list(range(len(spec.classes))))
    write_table(
        pl.DataFrame(cm, schema=spec.classes).insert_column(0, pl.Series("true", spec.classes)),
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
            spec.classes,
            cfg.paths.figures_dir / "ml_confusion_matrix.png",
            f"Confusion matrix, test {sp.test_start_year}+ (time-based split)",
        ),
        "split": fig_split_comparison(metrics, cfg.paths.figures_dir / "ml_split_comparison.png"),
        **shap_figures(model, X_te, spec.classes, cfg),
    }
    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "spec": spec, "params": best, "metrics": summary}, model_path(cfg))
    _write_report(cfg, summary, figs)
    logger.info(
        f"ml done: time-split test macro-F1 {metrics['time_split_test']['macro_f1']:.3f} "
        f"(random split {metrics['random_split_test']['macro_f1']:.3f}), balanced acc {metrics['time_split_test']['balanced_accuracy']:.3f}"
    )
    mark_stage(cfg, STAGE, ["ml"])


def _write_report(cfg: Settings, s: dict[str, Any], figs: dict[str, Path]) -> None:
    rep = cfg.paths.reports_dir
    t, r, v = s["time_split_test"], s["random_split_test"], s["time_split_valid"]
    lines = [
        f"# LightGBM: predicting `{s['target']}`",
        "",
        f"Sample: {s['sample_rows']:,} records (proportional per partition). Features: {', '.join(f'`{f}`' for f in s['features'])}.",
        f"Classes ({len(s['classes'])}): {', '.join(s['classes'])}.",
        "",
        "| split | n | macro-F1 | balanced accuracy | accuracy |",
        "|---|---:|---:|---:|---:|",
        f"| validation {cfg.ml.split.valid_year} (time) | {v['n']:,} | {v['macro_f1']:.3f} | {v['balanced_accuracy']:.3f} | {v['accuracy']:.3f} |",
        f"| **test {cfg.ml.split.test_start_year}+ (time)** | {t['n']:,} | **{t['macro_f1']:.3f}** | **{t['balanced_accuracy']:.3f}** | {t['accuracy']:.3f} |",
        f"| test (random split baseline) | {r['n']:,} | {r['macro_f1']:.3f} | {r['balanced_accuracy']:.3f} | {r['accuracy']:.3f} |",
        "",
        f"Classes absent from the time-split test years: {t['classes_absent_from_eval'] or 'none'}.",
        f"Optuna: {s['optuna_trials']} trials (time-boxed to {cfg.ml.optuna.timeout_seconds}s), objective = validation macro-F1.",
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
        "(new aircraft, weapons and theatres after 1971). The time-based number is the honest one.",
    ]
    (rep / "ml.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
