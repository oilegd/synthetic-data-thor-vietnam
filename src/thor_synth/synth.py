"""Phase 6a - synthetic THOR records with the MOSTLY AI SDK in local mode.

Everything runs on this machine: ``MostlyAI(local=True)`` starts an in-process server that
trains the TabularARGN model with the open-source ``mostlyai-engine``. No API key is needed
and no data leaves the laptop.

Steps
-----
1. Proportional stratified sample (``synth.sample_size``) of a curated column set, split at
   random into training (80%) and holdout (20%). Both are stored in the processed schema.
2. *Model frame*: the date becomes three categoricals (``year``, ``month``, ``day``) so that
   any (year, month) can be seeded during temporal gap filling. The coordinates become one
   ``LATLON`` column with MOSTLY AI's lat/long encoding (null when ``is_valid_coord`` is false).
3. Train with a wall-clock cap. Export the generator to a zip (portable, re-importable).
4. Generate as many rows as the training split. Convert them back to the processed schema:
   day of month clipped to the month length, and campaign phase and coordinate validity
   recomputed with the same expressions as ``thor ingest``.
5. ``mostlyai-qa`` report (accuracy, similarity, distance to closest record) against the
   training data, with the holdout as reference.
6. Train-synthetic-test-real (TSTR) vs train-real-test-real (TRTR) with the LightGBM setup of
   the ML stage; both models are evaluated on the same real holdout.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from loguru import logger

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.ingest import phase_expr, valid_coord_expr
from thor_synth.io import (
    ID_COL,
    mark_stage,
    rel,
    require,
    scan_thor,
    stage_done,
    stratified_sample,
    timed,
    write_json,
    write_table,
)

STAGE = "synth"
TABLE = "thor"  # table name inside the generator
LATLON = "LATLON"
DATE_PARTS = ("year", "month", "day")
SOURCE_ID = "__SOURCE_ID"  # passthrough column carried through seeded generation
GENERATED_PHASE = "campaign_phase_generated"


# --------------------------------------------------------------------------- column mapping
def model_columns(cfg: Settings) -> list[str]:
    s = cfg.synth
    cats = [c for c in s.categorical_columns if c not in DATE_PARTS]
    return [*DATE_PARTS, *cats, *s.numeric_columns, LATLON]


def source_columns(cfg: Settings) -> list[str]:
    """Processed-schema columns needed to build the model frame (and to evaluate it)."""
    ic, s = cfg.ingest, cfg.synth
    cols = [
        ID_COL,
        ic.date_column,
        "year",
        "month",
        "is_valid_coord",
        ic.lat_column,
        ic.lon_column,
        *s.categorical_columns,
        *s.numeric_columns,
    ]
    return list(dict.fromkeys(cols))


def processed_targets(cfg: Settings, model_col: str) -> list[str]:
    """Processed-schema columns that change when ``model_col`` is generated."""
    ic = cfg.ingest
    if model_col == LATLON:
        return [ic.lat_column, ic.lon_column, "is_valid_coord"]
    if model_col in DATE_PARTS:
        return [ic.date_column, "year", "month", "campaign_phase"]
    return [model_col]


def encodings(cfg: Settings) -> list[dict[str, str]]:
    numeric = set(cfg.synth.numeric_columns)
    out = []
    for c in model_columns(cfg):
        if c == LATLON:
            enc = "TABULAR_LAT_LONG"
        elif c in numeric:
            enc = "TABULAR_NUMERIC_AUTO"
        else:
            enc = "TABULAR_CATEGORICAL"
        out.append({"name": c, "model_encoding_type": enc})
    return out


def to_model_frame[Frame: (pl.DataFrame, pl.LazyFrame)](
    df: Frame, cfg: Settings, keep: Sequence[str | pl.Expr] = ()
) -> Frame:
    """Processed schema -> generator input (strings for categoricals, 'lat,lon' text)."""
    ic, s = cfg.ingest, cfg.synth
    date = pl.col(ic.date_column)
    lat, lon = pl.col(ic.lat_column), pl.col(ic.lon_column)
    exprs = [
        date.dt.year().cast(pl.String).alias("year"),
        date.dt.month().cast(pl.String).str.zfill(2).alias("month"),
        date.dt.day().cast(pl.String).str.zfill(2).alias("day"),
        *[pl.col(c).cast(pl.String) for c in s.categorical_columns if c not in DATE_PARTS],
        *[pl.col(c) for c in s.numeric_columns],
        pl.when(pl.col("is_valid_coord"))
        .then(pl.format("{},{}", lat.round(5), lon.round(5)))
        .otherwise(pl.lit(None, pl.String))
        .alias(LATLON),
    ]
    return df.select(*exprs, *keep)


def split_latlon(col: str = LATLON) -> tuple[pl.Expr, pl.Expr]:
    parts = pl.col(col).str.split(",")
    lat = parts.list.get(0, null_on_oob=True).str.strip_chars().cast(pl.Float64, strict=False)
    lon = parts.list.get(1, null_on_oob=True).str.strip_chars().cast(pl.Float64, strict=False)
    return lat, lon


def date_from_parts() -> pl.Expr:
    """Date from the year/month/day strings; the day is clipped to the month length."""
    y = pl.col("year").cast(pl.Int32, strict=False)
    m = pl.col("month").cast(pl.Int32, strict=False)
    d = pl.col("day").cast(pl.Int32, strict=False)
    last = pl.date(y, m, 1).dt.month_end().dt.day().cast(pl.Int32)
    return pl.date(y, m, pl.min_horizontal(d, last))


def from_model_frame[Frame: (pl.DataFrame, pl.LazyFrame)](
    syn: Frame, cfg: Settings, keep_generated_phase: bool = False
) -> Frame:
    """Generator output -> processed schema (date, coordinates, validity, phase)."""
    ic = cfg.ingest
    lat, lon = split_latlon()
    if "campaign_phase" in syn.collect_schema().names():
        syn = syn.rename({"campaign_phase": GENERATED_PHASE})
    out = syn.with_columns(
        date_from_parts().alias(ic.date_column), lat.alias(ic.lat_column), lon.alias(ic.lon_column)
    ).with_columns(
        pl.col(ic.date_column).dt.year().cast(pl.Int16).alias("year"),
        pl.col(ic.date_column).dt.month().cast(pl.Int8).alias("month"),
        valid_coord_expr(cfg).alias("is_valid_coord"),
        phase_expr(pl.col(ic.date_column), cfg.phases).alias("campaign_phase"),
    )
    drop = ["day", LATLON] + ([] if keep_generated_phase else [GENERATED_PHASE])
    return out.drop([c for c in drop if c in out.collect_schema().names()])


def synthetic_as_processed(cfg: Settings) -> pl.LazyFrame:
    """The synthetic sample written by ``thor synth``, in the processed schema (lazy)."""
    path = cfg.paths.synth_dir / "synthetic.parquet"
    require(path, "Run `thor synth` first.")
    return from_model_frame(pl.scan_parquet(path), cfg)


# --------------------------------------------------------------------------- generator API
class SynthGenerator(Protocol):
    """What the fill stage needs from a generator (MOSTLY AI here, a stub in the tests)."""

    def sample(self, size: int) -> pl.DataFrame: ...

    def conditional(self, seed: pl.DataFrame, impute: Sequence[str] = ()) -> pl.DataFrame:
        """One output row per seed row. Seed values are kept. Columns missing from the seed
        are generated. Nulls are generated only in the ``impute`` columns; elsewhere
        they stay null. Extra seed columns (e.g. ``SOURCE_ID``) are passed through."""
        ...


class MostlyGenerator:
    """Thin wrapper around a trained MOSTLY AI generator (local mode)."""

    def __init__(self, mostly: Any, generator: Any, quiet: bool = False) -> None:
        self.mostly, self.generator, self.progress_bar = mostly, generator, not quiet

    @property
    def id(self) -> str:
        return str(self.generator.id)

    def _generate(
        self, size: int | None = None, seed: pl.DataFrame | None = None, impute: Sequence[str] = ()
    ) -> pl.DataFrame:
        from mostlyai.sdk.domain import ProgressStatus

        conf: dict[str, Any] = {"enable_data_report": False}
        if size is not None:
            conf["sample_size"] = int(size)
        if impute:
            conf["imputation"] = {"columns": list(impute)}
        sd = self.mostly.generate(
            self.generator,
            seed=None if seed is None else seed.to_pandas(),
            config={"tables": [{"name": TABLE, "configuration": conf}]},
            progress_bar=self.progress_bar,
        )
        try:
            if sd.generation_status != ProgressStatus.done:
                raise RuntimeError(f"MOSTLY AI generation ended with {sd.generation_status}")
            df = sd.data()
        finally:
            sd.delete()  # local datasets accumulate in synth.local_dir otherwise
        return pl.from_pandas(df)

    def sample(self, size: int) -> pl.DataFrame:
        return self._generate(size=size)

    def conditional(self, seed: pl.DataFrame, impute: Sequence[str] = ()) -> pl.DataFrame:
        if seed.height == 0:
            return seed
        out = self._generate(seed=seed, impute=impute)
        if out.height != seed.height:
            raise RuntimeError(f"seeded generation returned {out.height} rows for {seed.height}")
        return out


def _loopback_only() -> int | None:
    """Keep the local MOSTLY AI server on this machine.

    On Windows the SDK (6.x) serves its local API over TCP on ``0.0.0.0:8080``, i.e. on every
    network interface, and two runs collide on the fixed port. We bind it to ``127.0.0.1``
    on a free port instead. On other systems the SDK already uses a Unix domain socket and
    nothing is changed (returns None).
    """
    import os
    import socket

    if os.name != "nt":
        return None
    from mostlyai.sdk._local import server as srv

    if not getattr(srv.LocalServer, "_thor_loopback", False):
        original = srv.LocalServer._create_server

        def _create_server(self: Any) -> None:
            if self.host == "0.0.0.0":
                self.host = "127.0.0.1"
            original(self)

        srv.LocalServer._create_server = _create_server
        srv.LocalServer._thor_loopback = True
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def connect(cfg: Settings, quiet: bool = False) -> Any:
    from mostlyai.sdk import MostlyAI

    cfg.synth.local_dir.mkdir(parents=True, exist_ok=True)
    port = _loopback_only()
    return MostlyAI(local=True, local_dir=cfg.synth.local_dir, local_port=port, quiet=quiet)


def train_generator(cfg: Settings, mostly: Any, train_mf: pl.DataFrame, quiet: bool = False):
    from mostlyai.sdk.domain import ProgressStatus

    s = cfg.synth
    config = {
        "name": s.generator_name,
        "tables": [
            {
                "name": TABLE,
                "data": train_mf.to_pandas(),
                "columns": encodings(cfg),
                "tabular_model_configuration": {
                    "model": s.model,
                    "max_training_time": s.max_training_time,
                    "max_epochs": s.max_epochs,
                    "max_sample_size": s.max_sample_size,
                    "batch_size": s.batch_size,
                    "value_protection": s.value_protection,
                    "enable_flexible_generation": True,  # needed for seeds and imputation
                    "enable_model_report": False,  # mostlyai-qa is run separately below
                },
            }
        ],
    }
    g = mostly.train(config=config, progress_bar=not quiet)
    if g.training_status != ProgressStatus.done:
        raise RuntimeError(f"MOSTLY AI training ended with status {g.training_status}")
    return g


def load_generator(cfg: Settings, quiet: bool = False) -> MostlyGenerator:
    """Reconnect to the generator trained by ``thor synth`` (import the zip if needed)."""
    d = cfg.paths.synth_dir
    require(d / "generator.zip", "Run `thor synth` first.")
    mostly = connect(cfg, quiet)
    meta = json.loads((d / "generator.json").read_text()) if (d / "generator.json").exists() else {}
    try:
        g = mostly.generators.get(meta["id"])
    except Exception:  # unknown id (other machine, cleaned local_dir): import the export
        logger.info("generator not found in the local MOSTLY AI home, importing generator.zip")
        g = mostly.generators.import_from_file(d / "generator.zip")
        write_json({**meta, "id": g.id}, d / "generator.json")
    return MostlyGenerator(mostly, g, quiet)


# --------------------------------------------------------------------------- evaluation
def tstr(
    cfg: Settings, train: pl.DataFrame, holdout: pl.DataFrame, synthetic: pl.DataFrame
) -> dict[str, Any]:
    """Train-synthetic-test-real vs train-real-test-real, both scored on the real holdout."""
    import joblib

    from thor_synth import ml

    target = pl.col(cfg.ml.target).is_not_null()  # as in `thor ml`: labelled rows only
    train, holdout, synthetic = (d.filter(target) for d in (train, holdout, synthetic))
    spec = ml.fit_spec(ml.make_spec(cfg), train, cfg)  # same classes/levels for both models
    missing = [c for c in spec.source_columns if c not in synthetic.columns]
    if missing:
        raise ValueError(f"TSTR needs columns the generator does not produce: {missing}")
    params = ml.base_params(cfg, len(spec.classes))
    tuned_from = "config defaults"
    if ml.model_path(cfg).exists():  # reuse the hyper-parameters tuned in `thor ml`
        tuned = joblib.load(ml.model_path(cfg)).get("params", {})
        params.update({k: v for k, v in tuned.items() if k not in ("num_class", "num_threads")})
        tuned_from = str(ml.model_path(cfg).name)
    n_est = int(cfg.ml.lgbm.get("n_estimators", 2000))
    X_ho, y_ho = ml.build_xy(holdout, spec)
    assert y_ho is not None
    res: dict[str, Any] = {"classes": spec.classes, "params_from": tuned_from}
    for name, df in (("TRTR", train), ("TSTR", synthetic)):
        df = df.sample(fraction=1.0, shuffle=True, seed=cfg.seed)
        n_va = max(1, df.height // 10)  # early-stopping split taken from the same source
        X_tr, y_tr = ml.build_xy(df.slice(n_va), spec)
        X_va, y_va = ml.build_xy(df.head(n_va), spec)
        assert y_tr is not None and y_va is not None
        model = ml.fit(X_tr, y_tr, X_va, y_va, params, n_est, cfg.ml.early_stopping_rounds)
        res[name] = ml.evaluate(model, X_ho, y_ho, spec.classes)
        res[name]["n_train"] = int(df.height - n_va)
        logger.info(
            f"{name}: macro-F1 {res[name]['macro_f1']:.3f}, "
            f"balanced accuracy {res[name]['balanced_accuracy']:.3f} (holdout n={len(y_ho):,})"
        )
    res["macro_f1_ratio"] = res["TSTR"]["macro_f1"] / max(res["TRTR"]["macro_f1"], 1e-9)
    return res


def qa_frame(mf: pl.DataFrame) -> pd.DataFrame:
    """mostlyai-qa has no lat/long type: compare latitude and longitude as two numerics."""
    lat, lon = split_latlon()
    return mf.with_columns(lat.alias("LAT"), lon.alias("LON")).drop(LATLON).to_pandas()


def run_qa(
    cfg: Settings, syn_mf: pl.DataFrame, trn_mf: pl.DataFrame, hol_mf: pl.DataFrame
) -> dict[str, Any]:
    from mostlyai import qa

    q = cfg.synth.qa
    path = cfg.paths.reports_dir / "synthetic_qa.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _, metrics = qa.report(
            syn_tgt_data=qa_frame(syn_mf),
            trn_tgt_data=qa_frame(trn_mf),
            hol_tgt_data=qa_frame(hol_mf),
            report_path=path,
            report_title="THOR Vietnam - synthetic data QA",
            report_subtitle=f"MOSTLY AI SDK, local mode, {cfg.synth.model}",
            max_sample_size_accuracy=q.max_sample_size_accuracy,
            max_sample_size_embeddings=q.max_sample_size_embeddings,
        )
    except Exception as e:  # e.g. offline machine without the cached embedding model
        logger.warning(f"mostlyai-qa failed ({type(e).__name__}: {e}); continuing without it")
        return {"error": f"{type(e).__name__}: {e}"}
    out = metrics.model_dump(mode="json") if metrics is not None else {}
    out["report"] = str(path)
    return out


def share_outside_real_months(cfg: Settings, df: pl.DataFrame) -> float:
    """Share of rows whose (year, month) has no real record at all (a date-coherence check)."""
    if df.height == 0:
        return 0.0
    real = scan_thor(cfg).select("year", "month").unique().collect()
    keys = df.select(pl.col("year").cast(pl.Int16), pl.col("month").cast(pl.Int8))
    inside = keys.join(
        real.with_columns(pl.lit(True).alias("_r")), on=["year", "month"], how="left"
    )
    return float(inside["_r"].is_null().mean() or 0.0)


def column_profile(real: pl.DataFrame, syn: pl.DataFrame, cfg: Settings) -> pl.DataFrame:
    """Null share and distinct count per column, real (training) vs synthetic."""
    rows = []
    for c in [*cfg.synth.categorical_columns, *cfg.synth.numeric_columns, "is_valid_coord"]:
        if c not in real.columns or c not in syn.columns:
            continue
        rows.append(
            {
                "column": c,
                "null_pct_real": round(real[c].null_count() / max(real.height, 1) * 100, 2),
                "null_pct_synthetic": round(syn[c].null_count() / max(syn.height, 1) * 100, 2),
                "n_unique_real": real[c].n_unique(),
                "n_unique_synthetic": syn[c].n_unique(),
            }
        )
    valid = {
        "column": "share valid coordinates (%)",
        "null_pct_real": round(float(real["is_valid_coord"].mean() or 0) * 100, 2),
        "null_pct_synthetic": round(float(syn["is_valid_coord"].mean() or 0) * 100, 2),
        "n_unique_real": None,
        "n_unique_synthetic": None,
    }
    return pl.DataFrame([*rows, valid])


# --------------------------------------------------------------------------- figures
def shares(df: pl.DataFrame, col: str) -> pl.DataFrame:
    return (
        df.select(pl.col(col).cast(pl.String).fill_null("(missing)"))
        .to_series()
        .value_counts(normalize=True, name="share")
    )


def fig_marginals(real: pl.DataFrame, syn: pl.DataFrame, cfg: Settings, path: Path) -> Path:
    """Monthly volume plus category shares, real training sample vs synthetic."""
    cats = [
        c
        for c in ["WEAPONTYPECLASS", "TGTCOUNTRY", "MILSERVICE", "AIRCRAFT_ROOT", "PERIODOFDAY"]
        if c in real.columns and c in syn.columns
    ]
    fig = plt.figure(figsize=(12, 10.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.25, 1.25], hspace=0.55, wspace=0.75)
    ax = fig.add_subplot(gs[0, :])
    for df, color, label in (
        (real, plotting.REAL_COLOR, "real (training sample)"),
        (syn, plotting.SYNTH_COLOR, "synthetic"),
    ):
        m = (
            df.group_by("year", "month")
            .len()
            .drop_nulls()
            .sort("year", "month")
            .with_columns((pl.col("len") / pl.col("len").sum() * 100).alias("pct"))
        )
        x = [np.datetime64(f"{y}-{mo:02d}-15") for y, mo in zip(m["year"], m["month"], strict=True)]
        ax.plot(x, m["pct"].to_list(), color=color, lw=1.6, label=label)
    ax.set_title("Share of records per month (%)", pad=8)
    ax.legend(loc="upper right", ncol=2, frameon=False)
    plotting.date_axis(ax)
    for i, c in enumerate(cats):
        ax = fig.add_subplot(gs[1 + i // 3, i % 3])
        r, s = shares(real, c), shares(syn, c)
        top = r.sort("share", descending=True).head(8)[c].to_list()
        rv = dict(zip(r[c], r["share"], strict=True))
        sv = dict(zip(s[c], s["share"], strict=True))
        y = np.arange(len(top))[::-1]
        ax.barh(y + 0.19, [rv.get(k, 0) * 100 for k in top], 0.36, color=plotting.REAL_COLOR)
        ax.barh(y - 0.19, [sv.get(k, 0) * 100 for k in top], 0.36, color=plotting.SYNTH_COLOR)
        ax.set_yticks(y, [k[:20] for k in top])
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{c} (% of records)", fontsize=10)
    fig.suptitle(
        "Real vs synthetic marginals",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="semibold",
        color=plotting.INK,
    )
    return plotting.finish(fig, path)


def fig_tstr(res: dict[str, Any], path: Path) -> Path:
    from thor_synth.ml import OTHER

    classes = [c for c in res["classes"] if c in res["TRTR"]["per_class"]]
    f1 = {k: [res[k]["per_class"][c]["f1-score"] for c in classes] for k in ("TRTR", "TSTR")}
    support = [int(res["TRTR"]["per_class"][c]["support"]) for c in classes]
    order = np.argsort(support)
    classes = [classes[i] for i in order]
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(classes) + 1.6))
    for k, color, off in (
        ("TRTR", plotting.REAL_COLOR, 0.19),
        ("TSTR", plotting.SYNTH_COLOR, -0.19),
    ):
        vals = [f1[k][i] for i in order]
        ax.barh(y + off, vals, 0.36, color=color, label=f"{k}  macro-F1 {res[k]['macro_f1']:.3f}")
    names = ["other (rare classes)" if c == OTHER else c for c in classes]
    ax.set_yticks(y, [f"{c}  (n={support[i]:,})" for c, i in zip(names, order, strict=True)])
    ax.set_xlim(0, 1)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title(
        "Per-class F1 on the real holdout: trained on real vs trained on synthetic", pad=22
    )
    plotting.subtitle(
        ax,
        f"LightGBM, {res['TRTR']['n_train']:,} training rows each; "
        f"TSTR / TRTR macro-F1 = {res['macro_f1_ratio']:.2f}",
    )
    ax.legend(loc="lower right", frameon=False)
    return plotting.finish(fig, path)


# --------------------------------------------------------------------------- driver
def outputs(cfg: Settings) -> list[Path]:
    d = cfg.paths.synth_dir
    return [
        d / "train.parquet",
        d / "holdout.parquet",
        d / "synthetic.parquet",
        d / "generator.zip",
        cfg.paths.tables_dir / "synth_summary.json",
    ]


def make_split(cfg: Settings) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stratified sample -> random train / holdout split, written to ``synth_dir``."""
    s, d = cfg.synth, cfg.paths.synth_dir
    d.mkdir(parents=True, exist_ok=True)
    sample = stratified_sample(cfg, s.sample_size, columns=source_columns(cfg), seed=cfg.seed + 21)
    sample = sample.sample(fraction=1.0, shuffle=True, seed=cfg.seed)
    n_hol = round(sample.height * s.holdout_frac)
    holdout, train = sample.head(n_hol), sample.slice(n_hol)
    train.write_parquet(d / "train.parquet")
    holdout.write_parquet(d / "holdout.parquet")
    return train, holdout


def run(cfg: Settings, force: bool = False, quiet: bool = False) -> None:
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return
    s, d, p = cfg.synth, cfg.paths.synth_dir, cfg.paths
    d.mkdir(parents=True, exist_ok=True)
    have = set(scan_thor(cfg).collect_schema().names())
    unknown = [c for c in [*s.categorical_columns, *s.numeric_columns] if c not in have]
    if unknown:
        raise ValueError(f"synth columns not in the processed data: {unknown}")

    train, holdout = make_split(cfg)
    trn_mf, hol_mf = to_model_frame(train, cfg), to_model_frame(holdout, cfg)
    logger.info(f"synth: {train.height:,} training / {holdout.height:,} holdout rows")

    mostly = connect(cfg, quiet)
    with timed("MOSTLY AI training (local)") as t_train:
        g = train_generator(cfg, mostly, trn_mf, quiet)
    g.export_to_file(d / "generator.zip")
    write_json({"id": g.id, "name": s.generator_name}, d / "generator.json")
    gen = MostlyGenerator(mostly, g, quiet)
    with timed(f"generating {train.height:,} rows") as t_gen:
        syn_mf = gen.sample(train.height)
    syn_mf.write_parquet(d / "synthetic.parquet")
    syn = from_model_frame(syn_mf, cfg, keep_generated_phase=True)

    outside = share_outside_real_months(cfg, syn)
    phase_ok = None
    if GENERATED_PHASE in syn.columns:
        phase_ok = float((syn[GENERATED_PHASE] == syn["campaign_phase"]).mean() or 0.0)
    profile = column_profile(train, syn, cfg)
    write_table(profile, p.tables_dir / "synth_column_profile.csv")

    qa_metrics: dict[str, Any] = {}
    if s.qa.enabled:
        with timed("mostlyai-qa report"):
            qa_metrics = run_qa(cfg, syn_mf, trn_mf, hol_mf)
    with timed("TSTR vs TRTR"):
        tstr_res = tstr(cfg, train, holdout, syn)
    write_json(tstr_res, p.tables_dir / "synth_tstr.json")

    figs = {
        "marginals": fig_marginals(train, syn, cfg, p.figures_dir / "synth_marginals.png"),
        "tstr": fig_tstr(tstr_res, p.figures_dir / "synth_tstr.png"),
    }
    from thor_synth import maps

    density = maps.comparison_map(
        cfg,
        pl.scan_parquet(d / "train.parquet"),
        synthetic_as_processed(cfg),
        p.figures_dir / "density_real_vs_synthetic.png",
        labels=("Real (training sample)", "Synthetic (MOSTLY AI)"),
    )
    if density is not None:
        figs["density"] = density
    summary = {
        "generator_id": g.id,
        "model": s.model,
        "train_rows": train.height,
        "holdout_rows": holdout.height,
        "synthetic_rows": syn.height,
        "columns": encodings(cfg),
        "training_seconds": round(t_train["seconds"], 1),
        "generation_seconds": round(t_gen["seconds"], 1),
        "max_training_time_minutes": s.max_training_time,
        "phase_consistency": phase_ok,
        "share_in_months_without_real_records": outside,
        "valid_coord_share_real": float(train["is_valid_coord"].mean() or 0),
        "valid_coord_share_synthetic": float(syn["is_valid_coord"].mean() or 0),
        "qa": qa_metrics,
        "tstr": {
            k: {m: tstr_res[k][m] for m in ("macro_f1", "balanced_accuracy", "accuracy")}
            for k in ("TRTR", "TSTR")
        },
        "macro_f1_ratio": tstr_res["macro_f1_ratio"],
        "figures": {k: str(v) for k, v in figs.items()},
    }
    write_json(summary, p.tables_dir / "synth_summary.json")
    write_report(cfg)
    mark_stage(cfg, STAGE, ["seed", "synth", "ml"], generator_id=g.id)
    logger.info(
        f"synth done: trained in {t_train['seconds'] / 60:.1f} min, "
        f"TSTR/TRTR macro-F1 {tstr_res['macro_f1_ratio']:.2f}, phase consistency {_fmt(phase_ok, True)}"
    )


# --------------------------------------------------------------------------- report
def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def share_with_count(share: float | None, n: int) -> str:
    """Small shares matter here, so print two decimals and the record count."""
    return "n/a" if share is None else f"{share:.2%} ({round(share * n):,} records)"


def report_section(cfg: Settings) -> list[str]:
    p = cfg.paths
    path = p.tables_dir / "synth_summary.json"
    if not path.exists():
        return []
    s = json.loads(path.read_text())
    rep = p.reports_dir
    qa = s.get("qa") or {}
    acc, sim, dist = qa.get("accuracy") or {}, qa.get("similarity") or {}, qa.get("distances") or {}
    lines = [
        "## 1. Synthetic sample (`thor synth`)",
        "",
        f"A MOSTLY AI TabularARGN generator (`{s['model']}`, **local mode**, no API key) was trained on "
        f"{s['train_rows']:,} records (a proportional stratified sample of the processed data): "
        f"{s['training_seconds'] / 60:.1f} min wall-clock including data analysis and encoding "
        f"(the training step itself is capped at {s['max_training_time_minutes']} min). "
        f"{s['synthetic_rows']:,} synthetic records were generated in {s['generation_seconds']:.0f} s. "
        f"{s['holdout_rows']:,} real records were held out for the QA reference and the TSTR evaluation.",
        "",
        "Modelled columns: "
        + ", ".join(f"`{c['name']}` ({c['model_encoding_type']})" for c in s["columns"])
        + ".",
        "",
        "| Check | Value |",
        "|---|---|",
        f"| Campaign phase consistent with the generated date | {_fmt(s.get('phase_consistency'), True)} |",
        f"| Records dated in a month with no real record (year, month and day are modelled separately) | {share_with_count(s.get('share_in_months_without_real_records'), s['synthetic_rows'])} |",
        f"| Valid coordinates, real vs synthetic | {_fmt(s['valid_coord_share_real'], True)} vs {_fmt(s['valid_coord_share_synthetic'], True)} |",
        f"| TRTR macro-F1 / balanced accuracy (real holdout) | {_fmt(s['tstr']['TRTR']['macro_f1'])} / {_fmt(s['tstr']['TRTR']['balanced_accuracy'])} |",
        f"| TSTR macro-F1 / balanced accuracy (real holdout) | {_fmt(s['tstr']['TSTR']['macro_f1'])} / {_fmt(s['tstr']['TSTR']['balanced_accuracy'])} |",
        f"| TSTR / TRTR macro-F1 | {_fmt(s['macro_f1_ratio'])} |",
        "",
    ]
    if acc:  # mostlyai-qa ran: insert its headline metrics after the table header
        lines[lines.index("|---|---|") + 1 : lines.index("|---|---|") + 1] = [
            f"| Overall accuracy (mostlyai-qa, 1 - TVD averaged over uni/bi/trivariate) | {_fmt(acc.get('overall'), True)} |",
            f"| ... reference: training vs holdout (max achievable) | {_fmt(acc.get('overall_max'), True)} |",
            f"| Univariate / bivariate accuracy | {_fmt(acc.get('univariate'), True)} / {_fmt(acc.get('bivariate'), True)} |",
            f"| Discriminator AUC, training vs synthetic (0.5 = indistinguishable) | {_fmt(sim.get('discriminator_auc_training_synthetic'))} |",
            f"| DCR share (synthetic rows closer to training than to holdout; ~0.5 = no copying) | {_fmt(dist.get('dcr_share'))} |",
            f"| Identical matches to training rows (IMS) / training vs holdout reference | {_fmt(dist.get('ims_training'), True)} / {_fmt(dist.get('ims_trn_hol'), True)} |",
        ]
    if qa.get("report"):
        lines += [
            f"Full QA report (HTML, written locally by `thor synth`; too large to commit): "
            f"[`{rel(Path(qa['report']), rep)}`]({rel(Path(qa['report']), rep)})",
            "",
        ]
    elif qa.get("error"):
        lines += [f"mostlyai-qa did not run: `{qa['error']}`", ""]
    figs = s.get("figures", {})
    for key in ("marginals", "tstr", "density"):
        if key in figs:
            lines += [f"![{key}]({rel(Path(figs[key]), rep)})", ""]
    return lines


def write_report(cfg: Settings) -> Path:
    """reports/synthetic.md: the synth section, plus the fill section once it exists."""
    from thor_synth import fill

    rep = cfg.paths.reports_dir
    lines = [
        "# Synthetic THOR records",
        "",
        "> **Synthetic records are statistical artefacts, not historical facts.** They mimic the joint "
        "distribution of the recorded data and inherit its biases. They must **not** be used for "
        "unexploded-ordnance (UXO) survey or clearance, or for any real-world targeting or safety "
        "decision. Every synthetic row carries `is_synthetic = true`.",
        "",
        *report_section(cfg),
        *fill.report_section(cfg),
    ]
    path = rep / "synthetic.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
