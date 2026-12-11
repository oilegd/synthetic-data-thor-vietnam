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
  modelled columns, in record order. The generator learns how many records a mission has
  and how they vary inside it.
* **Target coordinates.** The mission table holds the mission's most frequent target
  coordinate. A record only says whether it is at that target and, if it is not, how many
  km north and east of it; the record's coordinate is rebuilt from the two. Most real
  missions strike one point, and a record table that draws a coordinate per record cannot
  learn that (``missions.target_in_mission: false`` gives that older layout).
* **Derived columns.** A column that is a function of another modelled column
  (``synth.derived_columns``: weapon class and unit weight follow the weapon type) is not
  generated; it is looked up after generation, in the table that holds its source.

Missions are sampled at random (``missions.n_missions``, at most ``missions.max_records``
records each) and split 80/20 by mission. The evaluation compares real holdout missions,
synthetic missions and a *shuffled* baseline: the same holdout records dealt out at random to
missions of the same sizes, which is what any record-level generator amounts to. It reports
records per mission, within-mission coherence (share of missions whose records agree on a
column), the spatial spread of a mission's targets and the share of missions whose records
lie within 1, 5 and 25 km of each other, plus the mostlyai-qa report with the missions as
context.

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
from thor_synth.geo import from_offset_km_expr, haversine_km, offset_km_expr
from thor_synth.io import (
    ID_COL,
    mark_stage,
    read_marker,
    rel,
    scan_thor,
    stage_done,
    write_json,
    write_table,
)
from thor_synth.synth import LATLON, connect, split_latlon, with_derived

STAGE = "missions"
PARENT, CHILD, KEY = "missions", "records", "mission_id"
DATE_PARTS = ("year", "month", "day")
MAX_KEY_CATEGORIES = 500  # key columns with more values are identifiers, not attributes
TARGET = "TARGET_LATLON"  # mission table: the mission's most frequent target coordinate
AT_TARGET = "AT_TARGET"  # record table: yes / no / null (the record has no coordinate)
OFFSETS = ("OFFSET_NORTH_KM", "OFFSET_EAST_KM")  # record table: only where AT_TARGET is "no"
WITHIN_KM = (1, 5, 25)  # reported: missions whose records lie this close together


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


def derived_columns(cfg: Settings) -> dict[str, str]:
    """Modelled columns that follow from another modelled column: {derived: source}."""
    cols = set(cfg.missions.columns)
    return {c: s for c, s in cfg.synth.derived_columns.items() if c in cols and s in cols}


def assign_columns(df: pl.DataFrame, cfg: Settings) -> tuple[list[str], list[str], pl.DataFrame]:
    """Parent (mission) vs child (record) columns from within-mission constancy.

    A derived column goes where its source goes, whatever its own constancy.
    """
    mc, ic = cfg.missions, cfg.ingest
    derived = derived_columns(cfg)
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
    shares = {
        # without multi-record missions constancy cannot be measured: keep the column per record
        c: float((multi[c] <= 1).mean()) if multi.height else None
        for c in mc.columns
    }

    def in_parent(c: str) -> bool:
        share = shares[derived.get(c, c)]
        return share is not None and share >= mc.parent_threshold

    for c in mc.columns:
        (parent if in_parent(c) else child).append(c)
        table = "missions" if in_parent(c) else "records"
        if c in derived:
            table += f" (looked up from {derived[c]})"
        rows.append({"column": c, "constant_share": shares[c], "table": table})
    if mc.target_in_mission:
        rows += [
            {"column": TARGET, "constant_share": None, "table": "missions (target coordinates)"},
            {"column": AT_TARGET, "constant_share": None, "table": "records (at the target?)"},
            *[
                {"column": c, "constant_share": None, "table": "records (km from the target)"}
                for c in OFFSETS
            ],
        ]
    else:
        rows.append({"column": LATLON, "constant_share": None, "table": "records (coordinates)"})
    return parent, child, pl.DataFrame(rows, infer_schema_length=None)


def model_frames(
    df: pl.DataFrame, parent_cols: list[str], child_cols: list[str], cfg: Settings
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Processed records -> (missions, records).

    The record table always carries the record's coordinate (``LATLON``). With
    ``missions.target_in_mission`` the mission table also carries the target and the record
    table the position relative to it (:func:`relative_to_target`); the generator is then
    trained without ``LATLON`` (:func:`modelled`).
    """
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
    if cfg.missions.target_in_mission:
        # the coordinate most records of the mission share (ties: the smallest string)
        target = child.group_by(KEY).agg(
            pl.col(LATLON).drop_nulls().mode().sort().first().alias(TARGET)
        )
        parent = parent.join(target, on=KEY, how="left", maintain_order="left")
        child = relative_to_target(parent, child)
    return parent, child


def relative_to_target(parent: pl.DataFrame, child: pl.DataFrame) -> pl.DataFrame:
    """Add each record's position relative to its mission's target.

    ``AT_TARGET`` is "yes" when the record has exactly the target coordinate, "no" when it
    has another one, null without a coordinate. The offsets (km north and east of the
    target) are set only for "no".
    """
    lat0, lon0 = split_latlon(TARGET)
    lat, lon = split_latlon(LATLON)
    north, east = offset_km_expr(lat0, lon0, lat, lon)
    located = pl.col(LATLON).is_not_null() & pl.col(TARGET).is_not_null()
    off = located & (pl.col(LATLON) != pl.col(TARGET))
    return (
        child.join(parent.select(KEY, TARGET), on=KEY, how="left", maintain_order="left")
        .with_columns(
            pl.when(off)
            .then(pl.lit("no"))
            .when(located)
            .then(pl.lit("yes"))
            .otherwise(pl.lit(None, pl.String))
            .alias(AT_TARGET),
            pl.when(off).then(north.round(3)).alias(OFFSETS[0]),
            pl.when(off).then(east.round(3)).alias(OFFSETS[1]),
        )
        .drop(TARGET)
    )


def coordinates_from_target(parent: pl.DataFrame, child: pl.DataFrame) -> pl.DataFrame:
    """Rebuild each record's coordinate (``LATLON``) from the target and the relative position.

    The inverse of :func:`relative_to_target`. A record "at the target" takes the target; a
    record that is not takes the target moved by its offsets, or no coordinate when the
    generator gave no offsets.
    """
    lat0, lon0 = split_latlon(TARGET)
    lat, lon = from_offset_km_expr(lat0, lon0, pl.col(OFFSETS[0]), pl.col(OFFSETS[1]))
    moved = pl.format("{},{}", lat.round(5), lon.round(5))
    has_offsets = pl.all_horizontal(pl.col(c).is_not_null() for c in OFFSETS)
    return (
        child.join(parent.select(KEY, TARGET), on=KEY, how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col(TARGET).is_null())
            .then(pl.lit(None, pl.String))
            .when(pl.col(AT_TARGET) == "yes")
            .then(pl.col(TARGET))
            .when((pl.col(AT_TARGET) == "no") & has_offsets)
            .then(moved)
            .otherwise(pl.lit(None, pl.String))
            .alias(LATLON)
        )
        .drop(TARGET)
    )


def modelled(frame: pl.DataFrame, cfg: Settings) -> pl.DataFrame:
    """The columns the generator is trained on.

    Derived columns are left out (they are looked up after generation), and so is the
    record's coordinate when the table holds its position relative to the target.
    """
    drop = [c for c in derived_columns(cfg) if c in frame.columns]
    if AT_TARGET in frame.columns and LATLON in frame.columns:
        drop.append(LATLON)
    return frame.drop(drop)


def restore(
    syn_p: pl.DataFrame, syn_c: pl.DataFrame, cfg: Settings
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generated tables -> the layout of the real ones (the inverse of :func:`modelled`)."""
    derived = derived_columns(cfg)
    out = []
    for frame in (syn_p, syn_c):
        missing = [
            c for c, src in derived.items() if src in frame.columns and c not in frame.columns
        ]
        if missing:
            keep = [*frame.columns, *missing]
            frame = with_derived(frame, cfg).select(keep)
        out.append(frame)
    syn_p, syn_c = out
    if AT_TARGET in syn_c.columns and LATLON not in syn_c.columns and TARGET in syn_p.columns:
        syn_c = coordinates_from_target(syn_p, syn_c)
    return syn_p, syn_c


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
        if c in (LATLON, TARGET):
            t = "TABULAR_LAT_LONG"
        elif c in numeric or c in OFFSETS:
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

    p, c = modelled(parts["train_parent"], cfg), modelled(parts["train_child"], cfg)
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
    within = dict.fromkeys(WITHIN_KM, math.nan)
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
        far = d.group_by(KEY).agg(pl.col("d").max())["d"]
        spread = float(far.median())
        within = {km: float((far <= km).mean()) for km in WITHIN_KM}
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
        # missions with several located records, all of them within this distance of their centroid
        "within_km": {str(km): v for km, v in within.items()},
        "size_hist": (hist / max(1, hist.sum())).tolist(),
    }


def tvd(p: list[float], q: list[float]) -> float:
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def qa_frames(df: pl.DataFrame) -> pd.DataFrame:
    """A table for mostlyai-qa: coordinates as two numbers, records by their own coordinate.

    The position relative to the target is left out: the report compares where the records
    are, which is what the two layouts (`missions.target_in_mission`) have in common.
    """
    df = df.drop([c for c in (AT_TARGET, *OFFSETS) if c in df.columns])
    for col, prefix in ((LATLON, ""), (TARGET, "TARGET_")):
        if col in df.columns:
            lat, lon = split_latlon(col)
            df = df.with_columns(lat.alias(f"{prefix}LAT"), lon.alias(f"{prefix}LON")).drop(col)
    return df.to_pandas()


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
    syn_p, syn_c = restore(*generator.sample(parts["train_parent"].height), cfg)
    syn_p = syn_p.select(parts["train_parent"].columns)
    syn_c = syn_c.select(parts["train_child"].columns)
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
    # a re-evaluation (t0 is None) keeps the run id: the synthetic missions are the same
    prev = read_marker(cfg, STAGE).get("run_id") if t0 is None else None
    mark_stage(cfg, STAGE, outputs(cfg), run_id=prev)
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
        *(
            [
                f"**Target coordinates.** `{TARGET}` is the coordinate most records of the mission share. "
                f"A record says whether it is at that target (`{AT_TARGET}`) and, if not, how many km north "
                f"and east of it (`{OFFSETS[0]}`, `{OFFSETS[1]}`); its own coordinate (`{LATLON}`) is rebuilt "
                "from the two. A generator that draws a coordinate for every record cannot learn that most "
                "missions strike one point; this layout states it.",
                "",
            ]
            if mc.target_in_mission
            else []
        ),
        *(
            [
                "**Looked-up columns.** "
                + ", ".join(
                    f"`{c}` follows from `{src}`" for c, src in derived_columns(cfg).items()
                )
                + ": these are not generated but looked up in the real records after generation, so a "
                "synthetic record cannot contradict itself.",
                "",
            ]
            if derived_columns(cfg)
            else []
        ),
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
            f"| all records within {km} km of the mission's centroid | {_pct(r['within_km'][str(km)])} | {_pct(y['within_km'][str(km)])} | {_pct(z['within_km'][str(km)])} |"
            for km in WITHIN_KM
        ],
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
