"""Two-table synthesis: missions and their strike records (``thor synth-missions``).

The single-table generator of ``thor synth`` treats every record on its own, so a synthetic
"mission" does not exist: the records of one sortie (same date, mission number and aircraft)
are generated independently and nothing ties their weapons, targets or coordinates together.
This stage keeps that structure with a MOSTLY AI two-table generator in local mode:

* **Missions** (parent table, primary key ``mission_id``): one row per value of
  ``missions.key``. It holds the date (as year, month, day), the key columns that are
  categories rather than identifiers, and every modelled column that is constant within at
  least ``missions.parent_threshold`` of the multi-record missions (measured on the data).
* **Records** (child table, foreign key ``mission_id`` with ``is_context``): the other
  modelled columns and the target coordinates, in record order. The generator learns how
  many records a mission has and how they vary inside it.

Missions are sampled at random (``missions.n_missions``, at most ``missions.max_records``
records each) and split 80/20 by mission. The evaluation compares real holdout missions,
synthetic missions and a *shuffled* baseline: the same holdout records dealt out at random to
missions of the same sizes, which is what any record-level generator amounts to. It reports
records per mission, within-mission coherence (share of missions whose records agree on a
column) and the spatial spread of a mission's targets, plus the mostlyai-qa report with the
missions as context.

Synthetic missions are statistical artefacts. They must not be used for unexploded-ordnance
(UXO) clearance or any real-world targeting or safety decision. Source: USAF THOR (data.mil).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Protocol

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from loguru import logger

from thor_synth import plotting
from thor_synth.config import Settings
from thor_synth.io import ID_COL, mark_stage, rel, scan_thor, stage_done, write_json, write_table
from thor_synth.synth import LATLON, connect, split_latlon

STAGE = "missions"
PARENT, CHILD, KEY = "missions", "records", "mission_id"
DATE_PARTS = ("year", "month", "day")
MAX_KEY_CATEGORIES = 500  # key columns with more values are identifiers, not attributes


class MissionGenerator(Protocol):
    """What the evaluation needs from a two-table generator (MOSTLY AI, or a stub in tests)."""

    def sample(self, n: int) -> tuple[pl.DataFrame, pl.DataFrame]:
        """``n`` synthetic missions and their records (child rows reference ``mission_id``)."""
        ...


# --------------------------------------------------------------------------- data
def load(cfg: Settings) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Every record of ``n_missions`` randomly chosen missions (with the mission key)."""
    mc, ic = cfg.missions, cfg.ingest
    cols = list(
        dict.fromkeys(
            [
                ID_COL,
                *mc.key,
                *mc.columns,
                ic.date_column,
                ic.lat_column,
                ic.lon_column,
                "is_valid_coord",
            ]
        )
    )
    have = set(scan_thor(cfg).collect_schema().names())
    missing = [c for c in cols if c not in have]
    if missing:
        raise ValueError(f"missions: columns not in the processed data: {missing}")
    key = pl.concat_str([pl.col(c).cast(pl.String) for c in mc.key], separator="|").alias(KEY)
    lf = (
        scan_thor(cfg)
        .filter(pl.all_horizontal(pl.col(c).is_not_null() for c in mc.key))
        .select(*cols)
        .with_columns(key)
    )
    sizes = lf.group_by(KEY).agg(pl.len().alias("n")).collect(engine="streaming")
    eligible = sizes.filter(pl.col("n") <= mc.max_records)
    picked = eligible.sample(n=min(mc.n_missions, eligible.height), seed=cfg.seed)
    df = (
        lf.join(picked.lazy().select(KEY), on=KEY, how="semi")
        .collect(engine="streaming")
        .sort(KEY, ID_COL)
    )
    info = {
        "key": mc.key,
        "missions_in_data": sizes.height,
        "records_with_key": int(sizes["n"].sum()),
        "missions_too_large": sizes.height - eligible.height,
        "records_in_too_large": int(sizes.filter(pl.col("n") > mc.max_records)["n"].sum()),
        "largest_mission": int(sizes["n"].max()),
        "missions_sampled": picked.height,
        "records_sampled": df.height,
    }
    return df, info


def assign_columns(df: pl.DataFrame, cfg: Settings) -> tuple[list[str], list[str], pl.DataFrame]:
    """Parent (mission) vs child (record) columns from within-mission constancy."""
    mc, ic = cfg.missions, cfg.ingest
    multi = (
        df.group_by(KEY)
        .agg(pl.len().alias("_n"), *[pl.col(c).n_unique().alias(c) for c in mc.columns])
        .filter(pl.col("_n") > 1)
    )
    key_attrs = [
        c
        for c in mc.key
        if c != ic.date_column and c not in mc.columns and df[c].n_unique() <= MAX_KEY_CATEGORIES
    ]
    rows = [{"column": c, "constant_share": None, "table": "missions (key)"} for c in key_attrs]
    parent, child = list(key_attrs), []
    for c in mc.columns:
        # without multi-record missions constancy cannot be measured: keep the column per record
        share = float((multi[c] <= 1).mean()) if multi.height else None
        to_parent = share is not None and share >= mc.parent_threshold
        (parent if to_parent else child).append(c)
        rows.append(
            {"column": c, "constant_share": share, "table": "missions" if to_parent else "records"}
        )
    rows.append({"column": LATLON, "constant_share": None, "table": "records (coordinates)"})
    return parent, child, pl.DataFrame(rows, infer_schema_length=None)


def model_frames(
    df: pl.DataFrame, parent_cols: list[str], child_cols: list[str], cfg: Settings
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Processed records -> (missions, records) in the generator's encoding."""
    ic, num = cfg.ingest, set(cfg.missions.numeric_columns)

    def enc(c: str) -> pl.Expr:
        return pl.col(c) if c in num else pl.col(c).cast(pl.String)

    date = pl.col(ic.date_column)
    parent_exprs = []
    if ic.date_column in cfg.missions.key:
        parent_exprs = [
            date.dt.year().cast(pl.String).first().alias("year"),
            date.dt.month().cast(pl.String).str.zfill(2).first().alias("month"),
            date.dt.day().cast(pl.String).str.zfill(2).first().alias("day"),
        ]
    parent = (
        df.group_by(KEY, maintain_order=True)
        .agg(
            *parent_exprs,
            *[enc(c).drop_nulls().mode().sort().first().alias(c) for c in parent_cols],
        )
        .sort(KEY)
    )
    lat, lon = pl.col(ic.lat_column), pl.col(ic.lon_column)
    child = df.select(
        KEY,
        *[enc(c) for c in child_cols],
        pl.when(pl.col("is_valid_coord"))
        .then(pl.format("{},{}", lat.round(5), lon.round(5)))
        .otherwise(pl.lit(None, pl.String))
        .alias(LATLON),
    )
    return parent, child


def split(
    parent: pl.DataFrame, child: pl.DataFrame, frac: float, seed: int
) -> dict[str, pl.DataFrame]:
    ids = parent[KEY].shuffle(seed=seed)
    n_hold = round(len(ids) * frac)
    hold = pl.DataFrame({KEY: ids[:n_hold]})
    out = {}
    for name, keep in (("train", "anti"), ("holdout", "semi")):
        out[f"{name}_parent"] = parent.join(hold, on=KEY, how=keep)
        out[f"{name}_child"] = child.join(hold, on=KEY, how=keep)
    return out


# --------------------------------------------------------------------------- generator
def encodings(cols: list[str], numeric: set[str]) -> list[dict[str, str]]:
    out = []
    for c in cols:
        if c == LATLON:
            t = "TABULAR_LAT_LONG"
        elif c in numeric:
            t = "TABULAR_NUMERIC_AUTO"
        else:
            t = "TABULAR_CATEGORICAL"
        out.append({"name": c, "model_encoding_type": t})
    return out


def train_generator(cfg: Settings, mostly: Any, parts: dict[str, pl.DataFrame], quiet: bool) -> Any:
    from mostlyai.sdk.domain import ProgressStatus

    mc, s = cfg.missions, cfg.synth
    num = set(mc.numeric_columns)

    def model_cfg() -> dict[str, Any]:
        return {
            "model": s.model,
            "max_training_time": mc.max_training_time,
            "max_epochs": mc.max_epochs,
            "value_protection": s.value_protection,
            "enable_model_report": False,
        }

    p, c = parts["train_parent"], parts["train_child"]
    # key columns must be listed; the SDK treats them as keys, not as modelled values
    key_col = {"name": KEY, "model_encoding_type": "AUTO"}
    config = {
        "name": mc.generator_name,
        "tables": [
            {
                "name": PARENT,
                "data": p.to_pandas(),
                "primary_key": KEY,
                "columns": [key_col, *encodings([x for x in p.columns if x != KEY], num)],
                "tabular_model_configuration": model_cfg(),
            },
            {
                "name": CHILD,
                "data": c.to_pandas(),
                "foreign_keys": [{"column": KEY, "referenced_table": PARENT, "is_context": True}],
                "columns": [key_col, *encodings([x for x in c.columns if x != KEY], num)],
                "tabular_model_configuration": model_cfg(),
            },
        ],
    }
    g = mostly.train(config=config, progress_bar=not quiet)
    if g.training_status != ProgressStatus.done:
        raise RuntimeError(f"MOSTLY AI training ended with status {g.training_status}")
    return g


class MostlyMissionGenerator:
    def __init__(self, mostly: Any, generator: Any, quiet: bool = False) -> None:
        self.mostly, self.generator, self.progress_bar = mostly, generator, not quiet

    def sample(self, n: int) -> tuple[pl.DataFrame, pl.DataFrame]:
        from mostlyai.sdk.domain import ProgressStatus

        sd = self.mostly.generate(
            self.generator,
            config={
                "tables": [
                    {
                        "name": PARENT,
                        "configuration": {"sample_size": int(n), "enable_data_report": False},
                    },
                    {"name": CHILD, "configuration": {"enable_data_report": False}},
                ]
            },
            progress_bar=self.progress_bar,
        )
        try:
            if sd.generation_status != ProgressStatus.done:
                raise RuntimeError(f"MOSTLY AI generation ended with {sd.generation_status}")
            dfs = sd.data(return_type="dict")
        finally:
            sd.delete()
        return pl.from_pandas(dfs[PARENT]), pl.from_pandas(dfs[CHILD])


# --------------------------------------------------------------------------- evaluation
def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def shuffled(child: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Records dealt out at random to the same missions (sizes kept): no mission structure."""
    return child.with_columns(pl.col(KEY).shuffle(seed=seed))


def structure(
    parent: pl.DataFrame, child: pl.DataFrame, cols: list[str], max_records: int
) -> dict[str, Any]:
    """Records per mission, within-mission coherence and target spread of one data set."""
    sizes = (
        parent.select(KEY)
        .join(child.group_by(KEY).len(), on=KEY, how="left")
        .with_columns(pl.col("len").fill_null(0))["len"]
    )
    multi = child.group_by(KEY).agg(
        pl.len().alias("_n"), *[pl.col(c).n_unique().alias(c) for c in cols]
    )
    multi = multi.filter(pl.col("_n") > 1)
    coherence = {c: float((multi[c] <= 1).mean()) if multi.height else math.nan for c in cols}
    lat, lon = split_latlon()
    pts = child.filter(pl.col(LATLON).is_not_null()).select(KEY, lat.alias("lat"), lon.alias("lon"))
    cen = pts.group_by(KEY).agg(
        pl.col("lat").mean().alias("clat"), pl.col("lon").mean().alias("clon"), pl.len().alias("k")
    )
    j = pts.join(cen.filter(pl.col("k") > 1), on=KEY)
    spread = math.nan
    if j.height:
        d = j.with_columns(
            pl.Series(
                "d",
                haversine_km(
                    j["lat"].to_numpy(),
                    j["lon"].to_numpy(),
                    j["clat"].to_numpy(),
                    j["clon"].to_numpy(),
                ),
            )
        )
        spread = float(d.group_by(KEY).agg(pl.col("d").max())["d"].median())
    hist = np.bincount(np.clip(sizes.to_numpy(), 0, max_records + 1), minlength=max_records + 2)
    return {
        "missions": parent.height,
        "records": child.height,
        "records_per_mission_mean": float(sizes.mean() or 0),
        "records_per_mission_p50": float(sizes.median() or 0),
        "records_per_mission_p90": float(sizes.quantile(0.9) or 0),
        "share_single_record": float((sizes == 1).mean() or 0),
        "share_empty": float((sizes == 0).mean() or 0),
        "share_over_max": float((sizes > max_records).mean() or 0),
        "coherence": coherence,
        "median_spread_km": spread,
        "size_hist": (hist / max(1, hist.sum())).tolist(),
    }


def tvd(p: list[float], q: list[float]) -> float:
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def qa_frames(df: pl.DataFrame) -> pd.DataFrame:
    if LATLON not in df.columns:
        return df.to_pandas()
    lat, lon = split_latlon()
    return df.with_columns(lat.alias("LAT"), lon.alias("LON")).drop(LATLON).to_pandas()


def run_qa(
    cfg: Settings, parts: dict[str, pl.DataFrame], syn_p: pl.DataFrame, syn_c: pl.DataFrame
) -> dict[str, Any]:
    from mostlyai import qa

    path = cfg.paths.reports_dir / "missions_qa.html"
    try:
        _, metrics = qa.report(
            syn_tgt_data=qa_frames(syn_c),
            trn_tgt_data=qa_frames(parts["train_child"]),
            hol_tgt_data=qa_frames(parts["holdout_child"]),
            syn_ctx_data=qa_frames(syn_p),
            trn_ctx_data=qa_frames(parts["train_parent"]),
            hol_ctx_data=qa_frames(parts["holdout_parent"]),
            ctx_primary_key=KEY,
            tgt_context_key=KEY,
            report_path=path,
            report_title="THOR Vietnam - synthetic missions QA",
            report_subtitle=f"MOSTLY AI SDK, local mode, two tables, {cfg.synth.model}",
            max_sample_size_accuracy=cfg.synth.qa.max_sample_size_accuracy,
            max_sample_size_embeddings=cfg.synth.qa.max_sample_size_embeddings,
        )
    except Exception as e:  # e.g. an offline machine without the cached embedding model
        logger.warning(f"mostlyai-qa failed ({type(e).__name__}: {e}); continuing without it")
        return {"error": f"{type(e).__name__}: {e}"}
    out = metrics.model_dump(mode="json") if metrics is not None else {}
    out["report"] = rel(path, cfg.paths.reports_dir)
    return out


def fig_structure(res: dict[str, Any], child_cols: list[str], cfg: Settings, path: Path) -> Path:
    m = cfg.missions.max_records
    real, syn, shuf = res["real"], res["synthetic"], res["shuffled"]
    series = (
        (shuf, plotting.OTHER, "Shuffled records (no structure)", "o"),
        (syn, plotting.SYNTH_COLOR, "Synthetic missions", "D"),
        (real, plotting.REAL_COLOR, "Real (holdout)", "o"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.3, 1, 0.8]})
    ax = axes[0]
    top = min(m, 15)
    x = np.arange(1, top + 2)

    def folded(h: list[float]) -> np.ndarray:
        a = np.asarray(h)
        return np.concatenate([a[1 : top + 1], [a[top + 1 :].sum()]])

    w = 0.38
    ax.bar(
        x - w / 2 - 0.01,
        folded(real["size_hist"]),
        w,
        color=plotting.REAL_COLOR,
        label="Real (holdout)",
    )
    ax.bar(
        x + w / 2 + 0.01,
        folded(syn["size_hist"]),
        w,
        color=plotting.SYNTH_COLOR,
        label="Synthetic missions",
    )
    ax.set_xticks(x, [*[str(i) for i in range(1, top + 1)], f"{top + 1}+"])
    ax.set_xlabel("records per mission")
    ax.set_ylabel("share of missions")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("How many records a mission has", pad=18)
    plotting.subtitle(ax, f"TVD real vs synthetic = {res['size_tvd']:.3f}")
    ax.legend(loc="upper right")

    ax = axes[1]
    cols = sorted(child_cols, key=lambda c: real["coherence"][c])
    y = np.arange(len(cols))
    for k, (vals, color, label, marker) in enumerate(series):
        ax.scatter(
            [vals["coherence"][c] for c in cols],
            y + (k - 1) * 0.16,  # dodged, so equal values stay visible
            s=46,
            color=color,
            marker=marker,
            label=label,
            edgecolors=plotting.SURFACE,
            linewidths=1,
            zorder=3,
        )
    ax.set_yticks(y, cols)
    ax.set_ylim(-0.6, len(cols) - 0.4)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Missions whose records agree on a column", pad=18)
    plotting.subtitle(ax, "share of multi-record missions with one value")
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[2]
    labels = ["Real", "Synthetic", "Shuffled"]
    vals = [real["median_spread_km"], syn["median_spread_km"], shuf["median_spread_km"]]
    colors = [plotting.REAL_COLOR, plotting.SYNTH_COLOR, plotting.OTHER]
    yy = np.arange(3)[::-1]
    ax.barh(yy, [0 if math.isnan(v) else v for v in vals], height=0.6, color=colors)
    for yi, v in zip(yy, vals, strict=True):
        ax.annotate(
            "–" if math.isnan(v) else f"{v:,.0f} km",
            (0 if math.isnan(v) else v, yi),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=plotting.INK2,
        )
    ax.set_yticks(yy, labels)
    ax.set_xlim(0, max([v for v in vals if not math.isnan(v)] or [1]) * 1.25)
    ax.set_xlabel("km")
    ax.grid(axis="y", visible=False)
    ax.set_title("How far a mission's targets spread", pad=18)
    plotting.subtitle(ax, "median of the largest distance to the centroid")
    fig.tight_layout()
    return plotting.finish(fig, path)


# --------------------------------------------------------------------------- driver
def outputs(cfg: Settings) -> list[Path]:
    d = cfg.paths.missions_dir
    return [
        d / "synthetic_missions.parquet",
        d / "synthetic_records.parquet",
        cfg.paths.tables_dir / "missions_summary.json",
        cfg.paths.reports_dir / "missions.md",
    ]


PART_NAMES = ("train_parent", "train_child", "holdout_parent", "holdout_child")


def run(
    cfg: Settings,
    force: bool = False,
    quiet: bool = False,
    generator: MissionGenerator | None = None,
    reuse: bool = False,
) -> dict[str, Any] | None:
    """Train, generate and evaluate; with ``reuse``, only evaluate the saved synthetic missions."""
    mc = cfg.missions
    if not mc.enabled:
        logger.info("synth-missions disabled in the config")
        return None
    if reuse:
        return reevaluate(cfg)
    if generator is None and stage_done(cfg, STAGE, outputs(cfg), force):
        return None
    t0 = time.perf_counter()
    d = cfg.paths.missions_dir
    d.mkdir(parents=True, exist_ok=True)
    df, info = load(cfg)
    parent_cols, child_cols, assignment = assign_columns(df, cfg)
    parent, child = model_frames(df, parent_cols, child_cols, cfg)
    parts = split(parent, child, mc.holdout_frac, cfg.seed)
    for name, frame in parts.items():
        frame.write_parquet(d / f"{name}.parquet")
    logger.info(
        f"missions: {parts['train_parent'].height:,} training missions ({parts['train_child'].height:,} records), "
        f"{parts['holdout_parent'].height:,} holdout; mission columns {parent_cols}, record columns {child_cols}"
    )
    timings: dict[str, float] = {}
    if generator is None:
        mostly = connect(cfg, quiet)
        t = time.perf_counter()
        g = train_generator(cfg, mostly, parts, quiet)
        timings["training_s"] = round(time.perf_counter() - t, 1)
        g.export_to_file(d / "generator.zip")
        write_json({"id": g.id, "name": mc.generator_name}, d / "generator.json")
        generator = MostlyMissionGenerator(mostly, g, quiet)
    t = time.perf_counter()
    syn_p, syn_c = generator.sample(parts["train_parent"].height)
    timings["generation_s"] = round(time.perf_counter() - t, 1)
    syn_p.write_parquet(d / "synthetic_missions.parquet")
    syn_c.write_parquet(d / "synthetic_records.parquet")
    qa = (
        _qa_summary(run_qa(cfg, parts, syn_p, syn_c))
        if mc.qa
        else {"skipped": "missions.qa is false"}
    )
    base = {
        "data": info,
        "parent_columns": parent_cols,
        "child_columns": child_cols,
        "assignment": assignment.to_dicts(),
    }
    return finish(cfg, base, parts, syn_p, syn_c, qa, timings, t0)


def reevaluate(cfg: Settings) -> dict[str, Any]:
    """Recompute the structure measures, figure and report from the saved tables (no training).

    The mostlyai-qa result and the timings of the run that produced the data are kept.
    """
    d = cfg.paths.missions_dir
    path = cfg.paths.tables_dir / "missions_summary.json"
    files = [d / f"{n}.parquet" for n in PART_NAMES] + outputs(cfg)[:2] + [path]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"--reuse needs a finished run; missing {missing}")
    prev = json.loads(path.read_text(encoding="utf-8"))
    parts = {n: pl.read_parquet(d / f"{n}.parquet") for n in PART_NAMES}
    syn_p = pl.read_parquet(d / "synthetic_missions.parquet")
    syn_c = pl.read_parquet(d / "synthetic_records.parquet")
    base = {k: prev[k] for k in ("data", "parent_columns", "child_columns", "assignment")}
    logger.info("missions: re-evaluating the saved synthetic missions (no training)")
    return finish(cfg, base, parts, syn_p, syn_c, prev["qa"], prev["timings"], None)


def finish(
    cfg: Settings,
    base: dict[str, Any],
    parts: dict[str, pl.DataFrame],
    syn_p: pl.DataFrame,
    syn_c: pl.DataFrame,
    qa: dict[str, Any],
    timings: dict[str, float],
    t0: float | None,
) -> dict[str, Any]:
    """Structure measures, figure, tables and report of one set of synthetic missions."""
    mc = cfg.missions
    child_cols = base["child_columns"]
    # coherence of the categorical record columns and of the target coordinates
    cat_cols = [*[c for c in child_cols if c not in set(mc.numeric_columns)], LATLON]
    hp, hc = parts["holdout_parent"], parts["holdout_child"]
    res: dict[str, Any] = {
        "real": structure(hp, hc, cat_cols, mc.max_records),
        "synthetic": structure(syn_p, syn_c, cat_cols, mc.max_records),
        "shuffled": structure(hp, shuffled(hc, cfg.seed), cat_cols, mc.max_records),
    }
    res["size_tvd"] = tvd(res["real"]["size_hist"], res["synthetic"]["size_hist"])
    fig = fig_structure(res, cat_cols, cfg, cfg.paths.figures_dir / "missions_structure.png")
    if t0 is not None:
        timings = {**timings, "total_s": round(time.perf_counter() - t0, 1)}
    summary = {
        **base,
        "structure": {k: res[k] for k in ("real", "synthetic", "shuffled")},
        "size_tvd": res["size_tvd"],
        "qa": qa,
        "timings": timings,
    }
    assignment = pl.DataFrame(base["assignment"], infer_schema_length=None)
    write_table(assignment, cfg.paths.tables_dir / "missions_columns.csv")
    write_table(coherence_table(res, cat_cols), cfg.paths.tables_dir / "missions_coherence.csv")
    write_json(summary, cfg.paths.tables_dir / "missions_summary.json")
    write_report(cfg, summary, res, cat_cols, fig)
    mark_stage(cfg, STAGE, ["seed", "missions", "synth"])
    logger.info(
        f"missions done: size TVD {res['size_tvd']:.3f}, records per mission real "
        f"{res['real']['records_per_mission_mean']:.2f} vs synthetic {res['synthetic']['records_per_mission_mean']:.2f}"
    )
    return summary


def _qa_summary(q: dict[str, Any]) -> dict[str, Any]:
    if "error" in q or "skipped" in q:
        return q
    acc = q.get("accuracy") or {}
    out = {
        k: acc.get(k)
        for k in ("overall", "univariate", "bivariate", "coherence", "trivariate")
        if k in acc
    }
    for k in ("similarity", "distances"):
        if isinstance(q.get(k), dict):
            out[k] = {kk: v for kk, v in q[k].items() if isinstance(v, int | float)}
    out["report"] = q.get("report")
    return out


def coherence_table(res: dict[str, Any], cols: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "column": c,
                "real": res["real"]["coherence"][c],
                "synthetic": res["synthetic"]["coherence"][c],
                "shuffled": res["shuffled"]["coherence"][c],
            }
            for c in cols
        ],
        schema={
            "column": pl.String,
            "real": pl.Float64,
            "synthetic": pl.Float64,
            "shuffled": pl.Float64,
        },
    )


# --------------------------------------------------------------------------- report
def _pct(v: Any) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.1%}"


def write_report(
    cfg: Settings, s: dict[str, Any], res: dict[str, Any], cols: list[str], fig: Path
) -> Path:
    mc, info = cfg.missions, s["data"]
    rep = cfg.paths.reports_dir
    r, y, z = res["real"], res["synthetic"], res["shuffled"]
    lines = [
        "# Synthetic missions (two-table MOSTLY AI generator)",
        "",
        "> **Not for operational use.** Synthetic missions are statistical artefacts. They must not be used "
        "for unexploded-ordnance (UXO) clearance or any real-world targeting or safety decision. "
        "Data: USAF Theater History of Operations (THOR), data.mil.",
        "",
        f"A mission is one value of ({', '.join(mc.key)}). The data hold {info['missions_in_data']:,} such missions "
        f"with {info['records_with_key']:,} records; {info['missions_too_large']:,} missions with more than "
        f"{mc.max_records} records ({info['records_in_too_large']:,} records, largest {info['largest_mission']:,}) are "
        f"left out. {info['missions_sampled']:,} missions ({info['records_sampled']:,} records) were drawn at random "
        f"and split {1 - mc.holdout_frac:.0%}/{mc.holdout_frac:.0%} by mission. The generator was trained locally "
        f"(MOSTLY AI SDK, {cfg.synth.model}, at most {mc.max_training_time:g} min per table) and generated as many "
        "missions as the training split.",
        "",
        "## Which columns describe the mission",
        "",
        f"A column goes to the mission table when its value is the same for every record of at least "
        f"{mc.parent_threshold:.0%} of the multi-record missions; otherwise it varies by record (also when "
        "the sample has no multi-record mission to measure it on).",
        "",
        "| column | constant within a mission | table |",
        "|---|---:|---|",
        *[
            f"| `{a['column']}` | {_pct(a['constant_share'])} | {a['table']} |"
            for a in s["assignment"]
        ],
        "",
        "## Structure: real, synthetic and shuffled",
        "",
        "*Shuffled* deals the real holdout records out at random to missions of the same sizes. It is the "
        "mission structure a record-by-record generator would give: right marginals, no coherence.",
        "",
        f"![missions]({rel(fig, rep)})",
        "",
        "| measure | real (holdout) | synthetic | shuffled |",
        "|---|---:|---:|---:|",
        f"| missions | {r['missions']:,} | {y['missions']:,} | {z['missions']:,} |",
        f"| records | {r['records']:,} | {y['records']:,} | {z['records']:,} |",
        f"| records per mission, mean | {r['records_per_mission_mean']:.2f} | {y['records_per_mission_mean']:.2f} | {z['records_per_mission_mean']:.2f} |",
        f"| records per mission, p90 | {r['records_per_mission_p90']:.0f} | {y['records_per_mission_p90']:.0f} | {z['records_per_mission_p90']:.0f} |",
        f"| single-record missions | {_pct(r['share_single_record'])} | {_pct(y['share_single_record'])} | {_pct(z['share_single_record'])} |",
        f"| missions without records | {_pct(r['share_empty'])} | {_pct(y['share_empty'])} | {_pct(z['share_empty'])} |",
        f"| median target spread (km, max distance to the mission's centroid) | {r['median_spread_km']:.1f} | {y['median_spread_km']:.1f} | {z['median_spread_km']:.1f} |",
        *[
            f"| records agree on `{c}` | {_pct(r['coherence'][c])} | {_pct(y['coherence'][c])} | {_pct(z['coherence'][c])} |"
            for c in cols
        ],
        "",
        f"Records-per-mission distribution, TVD real vs synthetic: {s['size_tvd']:.3f}.",
        "",
    ]
    q = s["qa"]
    lines += ["## mostlyai-qa (missions as context)", ""]
    if "error" in q or "skipped" in q:
        lines.append(f"Not available: {q.get('error') or q.get('skipped')}.")
    else:
        lines += [
            "Accuracy compares the distributions of synthetic and real training records (1 = identical), "
            "including record-to-mission (context) pairs; coherence scores the sequence of records within "
            f"a mission. Full report: [`{q.get('report')}`]({q.get('report')}) (not committed; rebuilt by the stage).",
            "",
            "| metric | value |",
            "|---|---:|",
            *[
                f"| accuracy, {k} | {v:.3f} |"
                for k, v in q.items()
                if k in ("overall", "univariate", "bivariate", "coherence", "trivariate")
                and isinstance(v, int | float)
            ],
        ]
    lines += [
        "",
        "## Files",
        "",
        "- `data/processed/missions/`: training and holdout tables, `synthetic_missions.parquet`, "
        "`synthetic_records.parquet` (`mission_id` links them), `generator.zip`.",
        "- `reports/tables/missions_summary.json`, `missions_columns.csv`, `missions_coherence.csv`.",
        "",
    ]
    path = rep / "missions.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
