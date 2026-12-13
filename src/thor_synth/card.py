"""Documentation of the output data: datasheet, dataset card and Croissant metadata.

``thor card`` writes three documents from the data and the stage summaries (no number in
them is typed by hand):

* ``docs/datasheet.md``: a *Datasheet for Datasets* (Gebru et al., 2021): motivation,
  composition, collection, preprocessing, uses, distribution, maintenance.
* ``docs/dataset_card.md``: a Hugging Face dataset card (YAML header + README). ``thor
  release`` writes the same documents for the published layout (one file per year).
* ``croissant.json``: MLCommons Croissant 1.0 metadata with the Responsible-AI fields, built
  and validated with ``mlcroissant``. It is written next to the store it describes
  (``data/processed/croissant.json``, so its relative paths resolve and the records can be
  read back) and copied to ``docs/croissant.json``.

The column list is read from the Parquet schema, never typed. Descriptions exist for the
columns this pipeline adds or relies on; the others are described as THOR source columns.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from loguru import logger

from thor_synth import __version__
from thor_synth.config import Settings
from thor_synth.geo import PRECISION_COL
from thor_synth.ingest import DERIVED_COLUMNS
from thor_synth.io import ID_COL, mark_stage, stage_done

STAGE = "card"
LICENSES = {  # SPDX id -> (name, URL)
    "cc-by-4.0": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "cc0-1.0": ("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
}
SOURCE = "USAF Theater History of Operations Reports (THOR), Vietnam, published on data.mil"
NOT_FOR = (
    "unexploded-ordnance (UXO) clearance, demining, or any real-world targeting or safety decision"
)

FLAG_DOCS = {
    "is_synthetic": "true for rows made by the generator (thor fill); false for original records",
    "fill_mode": "impute, temporal_gap or rebalance for synthetic rows; null for original records",
    "filled_columns": "comma-separated columns whose values came from the generator",
    "source_record_id": "for imputed copies: RECORD_ID of the original record that was copied",
    "has_imputed_version": "true for original records that have an imputed synthetic copy",
    "impute_draws": "imputed copies: how many generations of the record the two columns below compare",
    "impute_agreement": "imputed copies: share of the other generations with the same imputed "
    "categorical values as the stored one (1 = the generator always gave this value)",
    "impute_spread_km": "imputed copies with a generated coordinate: median distance (km) from the "
    "stored coordinate to those of the other generations",
}
COLUMN_DOCS = {
    "MSNDATE": "mission date",
    "MILSERVICE": "military service flying the mission",
    "COUNTRYFLYINGMISSION": "country flying the mission",
    "UNIT": "flying unit",
    "CALLSIGN": "mission callsign",
    "AIRCRAFT_ROOT": "aircraft type (root designation)",
    "MISSIONID": "mission number (reused across units and days)",
    "MFUNC_DESC": "mission function",
    "TAKEOFFLOCATION": "take-off base",
    "NUMOFACFT": "number of aircraft",
    "TGTCOUNTRY": "target country as recorded",
    "TGTTYPE": "target type as recorded",
    "TGTLATDD_DDD_WGS84": "target latitude, decimal degrees, WGS84",
    "TGTLONDDD_DDD_WGS84": "target longitude, decimal degrees, WGS84",
    "WEAPONTYPE": "weapon type",
    "WEAPONTYPEWEIGHT": "unit weight of the weapon type, pounds",
    "NUMWEAPONSDELIVERED": "number of weapons delivered",
    "PERIODOFDAY": "period of day code",
    "TIMEONTARGET": "time on target (HHMM)",
    "WEAPONTYPECLASS": "weapon class derived from WEAPONTYPE (config/weapon_classes.yaml)",
}
# in the released files year and month are stored columns, not Hive partition keys
STORED_KEY_DOCS = {"year": "year of MSNDATE", "month": "month of MSNDATE (1-12)"}
# columns `thor release` adds to the published files
RELEASE_DOCS = {
    PRECISION_COL: "best accuracy of the recorded target coordinate in metres, from the format it "
    "was written in (TGTORIGCOORDSFORMAT; THOR data dictionary, Table 1). Null where the "
    "coordinate is missing, generated, or in no listed format. Many coordinates are written "
    "more coarsely than their format allows, so read it as a lower bound on the error",
}


@dataclass(frozen=True)
class Layout:
    """Where the Parquet files sit relative to the documents, and how to read them."""

    pattern: str  # glob relative to the documents
    hive: bool  # year/month only in the paths (local store) or stored as columns (release)
    files: str  # FileSet description
    load: str  # what `pl.scan_parquet` gets in the loading example
    homepage: str | None = None  # where this copy is published
    repo_id: str | None = None  # Hugging Face dataset id of a published copy


def local_layout(cfg: Settings) -> Layout:
    store = store_dir(cfg).name
    return Layout(
        pattern=f"{store}/**/*.parquet",
        hive=True,
        files=f"Hive-partitioned Parquet files under {store}/ (year=YYYY/month=MM), zstd",
        load=f"{store}/**/*.parquet",
        homepage=cfg.card.homepage,
    )


def release_layout(repo_id: str) -> Layout:
    return Layout(
        pattern="data/*.parquet",
        hive=False,
        files="One Parquet file per year under data/ (zstd), with year and month columns",
        load=f"hf://datasets/{repo_id}/data/*.parquet",
        homepage=f"https://huggingface.co/datasets/{repo_id}",
        repo_id=repo_id,
    )


def licence_lines(cfg: Settings) -> list[str]:
    """What the licence covers, and what it does not (the public-domain source records)."""
    name, url = LICENSES[cfg.card.license]
    return [
        f"- **Licence.** [{name}]({url}) for this dataset: the cleaning, derived columns, quality "
        "flags, synthetic rows and documentation.",
        "- **Source records.** THOR is a US Government work (17 U.S.C. § 105), in the public domain "
        "in the United States; the licence adds no restriction to the original records.",
        f"- **Credit.** {SOURCE}; and this dataset ({versions(cfg)}).",
        "- **Code.** The `thor-vietnam-synth` pipeline that builds it is MIT-licensed.",
    ]


# --------------------------------------------------------------------------- facts
def store_dir(cfg: Settings) -> Path:
    return cfg.paths.filled_dir if cfg.card.store == "filled" else cfg.paths.thor_dir


def file_schema(cfg: Settings) -> dict[str, pl.DataType]:
    """Columns stored in the Parquet files (the Hive keys year/month live in the paths)."""
    files = sorted(store_dir(cfg).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no Parquet files under {store_dir(cfg)}")
    return dict(pl.read_parquet_schema(files[0]))


def describe_column(name: str) -> str:
    if name in STORED_KEY_DOCS:  # only present in a schema when the files store them
        return STORED_KEY_DOCS[name]
    if name in RELEASE_DOCS:
        return RELEASE_DOCS[name]
    if name in FLAG_DOCS:
        return FLAG_DOCS[name]
    if name in DERIVED_COLUMNS:
        return DERIVED_COLUMNS[name]
    if name in COLUMN_DOCS:
        return COLUMN_DOCS[name]
    return "THOR source column"


def field_rows(schema: dict[str, pl.DataType]) -> list[str]:
    """Markdown table rows, one per stored column ('|' escaped so a cell never splits)."""
    return [f"| `{c}` | {t} | {md_cell(describe_column(c))} |" for c, t in schema.items()]


def versions(cfg: Settings) -> str:
    """The data version (config) and the version of the code that built it (package)."""
    return f"Dataset version {cfg.card.version}, built with thor-vietnam-synth {__version__}"


def md_cell(text: str) -> str:
    return text.replace("|", r"\|")


FIELDS_NOTE = (
    "THOR source columns keep the names and values of the `THOR_Vietnam_7_31_2013` export "
    "(after typing and cleaning); the columns this pipeline adds or relies on are described."
)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def facts(cfg: Settings) -> dict[str, Any]:
    """Counts from the store itself plus the summaries the other stages wrote."""
    d = store_dir(cfg)
    lf = pl.scan_parquet(d / "**" / "*.parquet", hive_partitioning=True)
    names = lf.collect_schema().names()
    date = cfg.ingest.date_column
    agg = [
        pl.len().alias("rows"),
        pl.col(date).min().alias("first"),
        pl.col(date).max().alias("last"),
    ]
    if "is_synthetic" in names:
        by = lf.group_by("is_synthetic", "fill_mode").agg(agg).collect(engine="streaming")
    else:
        by = (
            lf.select(agg)
            .collect()
            .with_columns(
                pl.lit(False).alias("is_synthetic"), pl.lit(None, pl.String).alias("fill_mode")
            )
        )
    real = by.filter(~pl.col("is_synthetic"))
    t = cfg.paths.tables_dir
    return {
        "store": d.relative_to(cfg.paths.processed_dir.parent).as_posix()
        if d.is_relative_to(cfg.paths.processed_dir.parent)
        else d.name,
        "files": len(list(d.rglob("*.parquet"))),
        "size_mb": round(sum(f.stat().st_size for f in d.rglob("*.parquet")) / 1e6, 1),
        "rows": int(by["rows"].sum()),
        "real_rows": int(real["rows"].sum()),
        "synthetic": {
            r["fill_mode"]: r["rows"] for r in by.filter(pl.col("is_synthetic")).to_dicts()
        },
        "first_date": str(by["first"].min()),
        "last_date": str(by["last"].max()),
        "ingest": _json(t / "ingest_summary.json"),
        "quality": _json(t / "dq_summary.json"),
        "fill": _json(t / "fill_summary.json"),
        "synth": _json(t / "synth_summary.json"),
        "tstr": _json(t / "synth_tstr.json"),
    }


# --------------------------------------------------------------------------- Croissant
def _dtype(t: pl.DataType) -> Any:
    import mlcroissant as mlc

    if t.is_integer():
        return mlc.DataType.INTEGER
    if t.is_float():
        return mlc.DataType.FLOAT
    if t == pl.Boolean:
        return mlc.DataType.BOOL
    if t == pl.Date:
        return mlc.DataType.DATE
    return mlc.DataType.TEXT


def croissant(
    cfg: Settings, schema: dict[str, pl.DataType], f: dict[str, Any], layout: Layout | None = None
) -> dict:
    import mlcroissant as mlc

    c = cfg.card
    layout = layout or local_layout(cfg)
    fs = "parquet-files"
    fields = [
        mlc.Field(
            id=f"records/{name}",
            name=name,
            description=describe_column(name),
            data_types=[_dtype(t)],
            source=mlc.Source(file_set=fs, extract=mlc.Extract(column=name)),
        )
        for name, t in schema.items()
    ]
    synth = ", ".join(f"{k} {v:,}" for k, v in sorted(f["synthetic"].items())) or "none"
    md = mlc.Metadata(
        name=c.name,
        description=(
            f"{c.title}. {f['real_rows']:,} original records from the {SOURCE} "
            f"({f['first_date']} to {f['last_date']}), cleaned and typed, with "
            f"{sum(f['synthetic'].values()):,} flagged synthetic rows ({synth}) made locally with "
            "the MOSTLY AI SDK. Original rows are never modified. "
            f"Not for {NOT_FOR}."
        ),
        cite_as=f"{SOURCE}; THOR_Vietnam_7_31_2013 export. {versions(cfg)}.",
        license=[LICENSES[c.license][1]],
        url=layout.homepage or "https://www.data.mil/",
        version=c.version,
        date_published=dt.datetime.combine(dt.date.today(), dt.time()),
        keywords=[
            "Vietnam War",
            "air war",
            "THOR",
            "historical records",
            "synthetic data",
            "geospatial",
        ],
        in_language=["en"],
        data_collection=(
            "Mission records of US and allied air services compiled by the US Department of "
            "Defense into THOR and published on data.mil; downloaded as one CSV."
        ),
        data_preprocessing_protocol=[
            "Malformed CSV lines repaired by a streaming sanitiser; types inferred from the data.",
            "Target coordinates checked against a South-East Asia bounding box (is_valid_coord).",
            "Records stored by year and month; campaign phase and weapon class derived.",
        ],
        data_imputation_protocol=(
            "Gaps are never filled in place. Imputed values go into synthetic copies "
            "(fill_mode=impute, source_record_id); under-recorded months get synthetic records "
            "(fill_mode=temporal_gap); rare weapon classes get extra rows for ML experiments only "
            "(fill_mode=rebalance). Every synthetic row has is_synthetic=true and filled_columns."
        ),
        data_limitations=[
            "Records were kept by several source systems with gaps, duplicates and heaped times "
            "(reports/data_quality.md).",
            "Synthetic values are plausible draws, not recovered truth; imputed coordinates are "
            "off by about 150 km at the median (reports/evaluation.md).",
            f"Not for {NOT_FOR}.",
        ],
        data_use_cases=[
            "Historical and statistical analysis of the air war with the quality flags in view.",
            "Teaching and benchmarking data cleaning, synthetic data and imputation methods.",
        ],
        data_biases=[
            "Coverage differs by service, source system and period; some months are under-recorded.",
            "Target locations are as recorded, not as struck.",
        ],
        personal_sensitive_information=[
            "No personal data. Unit and callsign identify military formations, not individuals."
        ],
        data_social_impact=(
            "The records describe bombing that killed and displaced people and left ordnance "
            "that still kills. The data are for understanding that history."
        ),
        distribution=[
            mlc.FileSet(
                id=fs,
                name=fs,
                description=layout.files,
                encoding_formats=["application/x-parquet"],
                includes=[layout.pattern],
            )
        ],
        record_sets=[
            mlc.RecordSet(
                id="records",
                name="records",
                description="One row per THOR record (and per synthetic row)"
                + ("; year and month are partition keys." if layout.hive else "."),
                fields=fields,
            )
        ],
    )
    return md.to_json()


def validate_croissant(path: Path) -> None:
    """Load the file with mlcroissant; raises on any validation error."""
    import mlcroissant as mlc

    mlc.Dataset(jsonld=str(path))


# --------------------------------------------------------------------------- markdown
def _imputation_lines(cfg: Settings) -> list[str]:
    """The generator's scores in the masked-holdout benchmark of ``thor evaluate``."""
    path = cfg.paths.tables_dir / "eval_imputation.csv"
    if not path.exists():
        return []
    out = []
    table = pl.read_csv(path).filter(pl.col("method") == "mostly_ai")
    if "design" not in table.columns:
        table = table.with_columns(pl.lit("random").alias("design"))
    # rows masked to resemble the records the fill imputes, where the benchmark has them
    table = table.sort("design", descending=True).unique("task", keep="first", maintain_order=True)
    for r in table.sort("task").to_dicts():
        how = " (masked rows resemble the imputed records)" if r["design"] == "structured" else ""
        if r.get("median_km") is not None:
            out.append(
                f"- `{r['task']}`: median error {r['median_km']:.0f} km (p90 {r['p90_km']:.0f} km){how}"
            )
        elif r.get("accuracy") is not None:
            out.append(f"- `{r['task']}`: accuracy {r['accuracy']:.2f}, TVD {r['tvd']:.3f}{how}")
    return out


def datasheet(
    cfg: Settings, f: dict[str, Any], schema: dict[str, pl.DataType], layout: Layout | None = None
) -> str:
    layout = layout or local_layout(cfg)
    ing, q, fill = f["ingest"], f["quality"], f["fill"]
    san = ing.get("sanitizer", {})
    counts = q.get("counts", {})
    synth_rows = sum(f["synthetic"].values())
    modes = ", ".join(f"`{k}` {v:,}" for k, v in sorted(f["synthetic"].items())) or "none"
    lines = [
        f"# Datasheet: {cfg.card.title}",
        "",
        "Following *Datasheets for Datasets* (Gebru et al., Communications of the ACM 64(12), 2021). "
        "Generated by `thor card` from the data and the stage summaries; rerun it after any stage.",
        "",
        f"> **Not for operational use.** Not for {NOT_FOR}. Source: {SOURCE}.",
        "",
        "## Motivation",
        "",
        "- **Purpose.** A reproducible, documented version of the THOR Vietnam records for historical and "
        "statistical work, with every data-quality problem measured and every gap fill flagged, so that "
        "analyses can choose to use the filled rows or not.",
        "- **Creators.** The source records were compiled by the US Department of Defense. This version is "
        "produced by the `thor-vietnam-synth` pipeline in this repository.",
        "- **Funding.** None.",
        "",
        "## Composition",
        "",
        f"- **Instances.** One row per THOR record: a mission entry of one aircraft type with one weapon type "
        f"and target. {f['real_rows']:,} original records from {f['first_date']} to {f['last_date']}.",
        f"- **Synthetic rows.** {synth_rows:,} ({modes}), all with `is_synthetic = true`. Use "
        "`thor_synth.io.view(lf, 'real' | 'augmented' | 'synthetic')` to select a consistent subset; "
        "`augmented` never counts a record twice.",
        f"- **Fields.** {len(schema)} stored columns"
        + (" plus the partition keys `year` and `month`" if layout.hive else "")
        + " (table below).",
        f"- **Missing values.** {100 - ing.get('pct_valid_coords', float('nan')):.1f}% of the original records "
        "have no usable target coordinates (`is_valid_coord = false`); many other columns are sparse "
        "(`reports/data_quality.md`, completeness).",
        f"- **Errors and noise.** The data-quality stage ran {sum(counts.values())} checks: {counts.get('fail', 0)} "
        f"failed, {counts.get('warn', 0)} warned. Exact and near duplicates were flagged, not removed "
        f"({q.get('facts', {}).get('duplicates_rows', 0):,} rows in duplicate groups).",
        "- **Confidentiality.** Public historical records. No personal data; units and callsigns identify "
        "military formations.",
        "- **Sensitive content.** The records describe bombing of populated areas. Read them as evidence of "
        "harm, not as neutral logistics.",
        "",
        "## Collection process",
        "",
        "- Mission reports of several services and source systems (`SOURCEID`), compiled into THOR and "
        "published on data.mil as `THOR_Vietnam_7_31_2013.csv`.",
        f"- The raw file has {san.get('lines', 0):,} data lines and {san.get('n_columns', 0)} columns. "
        f"{san.get('repaired_quoted', 0) + san.get('repaired_stray_quotes', 0)} malformed lines were repaired, "
        f"{san.get('rejected', 0)} rejected.",
        "- Coverage changes with the source systems; the data-quality report lists the months each source "
        "covers and the under-recorded months.",
        "",
        "## Preprocessing, cleaning, labelling",
        "",
        f"- Typed from the data (no hard-coded schema), {ing.get('rows_quarantined_invalid_date', 0)} rows "
        "with impossible dates quarantined, coordinates validated, Hive-partitioned by year and month.",
        "- Derived columns: `RECORD_ID`, `is_valid_coord`, `campaign_phase`, `WEAPONTYPECLASS`"
        + (f", `{PRECISION_COL}`." if PRECISION_COL in schema else "."),
        "- Gap filling (`thor fill`) with a MOSTLY AI generator trained locally on a sample. Original rows "
        "are never changed. Imputed values live in synthetic copies that point to their original "
        "(`source_record_id`).",
    ]
    for t in fill.get("impute", []):
        lines.append(
            f"  - `{t['target']}`: {t['matching_records']:,} matching records, {t['imputed_copies']:,} imputed copies."
        )
    if "temporal_gap" in fill:
        tg = fill["temporal_gap"]
        lines.append(
            f"  - temporal gaps: {tg.get('generated', 0):,} synthetic records. Each gap carries its "
            "reason in `reports/tables/temporal_gaps.csv` (`cause`): a loss the archive documents, or "
            "a month that is only statistically short."
        )
        outside = [r for r in tg.get("not_filled", []) if r["level"] == "month"]
        if outside:
            lines.append(
                f"  - not filled: {', '.join(f'{r["year"]}-{r["month"]:02d}' for r in outside)}. These "
                f"months lie before the record starts ({tg.get('coverage_start')}), so generating "
                "records for them would extend the record, not repair it."
            )
    imp = _imputation_lines(cfg)
    if imp:
        lines += [
            "- How good are the imputations? On masked real holdout values (`reports/evaluation.md`), "
            "the generator scores:",
            *[f"  {x}" for x in imp],
        ]
    lines += [
        "",
        "## Uses",
        "",
        "- **Suitable.** Historical and statistical analysis that keeps the quality flags in view; teaching "
        "and benchmarking data cleaning, record linkage, imputation and synthetic data.",
        f"- **Not suitable.** {NOT_FOR[0].upper() + NOT_FOR[1:]}; casualty estimates; any claim about a "
        "single place or mission that rests on synthetic rows.",
        "- **Risks.** Synthetic rows look like records. Filter on `is_synthetic` before any statement about "
        "what happened.",
        "",
        "## Distribution",
        "",
        f"- Published at {layout.homepage}."
        if layout.homepage
        else "- Not published: every output "
        "is rebuilt locally from the raw CSV of data.mil (`make all`).",
        *licence_lines(cfg),
        "",
        "## Maintenance",
        "",
        f"- **Version.** {versions(cfg)}.",
        "- Rebuilt by the pipeline; each stage records a hash of the config it used "
        "(`data/processed/_stages/`). Errors in the source should be reported to the publisher; errors in "
        "the processing as issues on this repository.",
        "",
        "## Fields",
        "",
        FIELDS_NOTE,
        "",
        "| column | type | description |",
        "|---|---|---|",
        *field_rows(schema),
        *(
            ["| `year`, `month` | partition keys | Hive partition keys, from MSNDATE |"]
            if layout.hive
            else []
        ),
        "",
    ]
    return "\n".join(lines)


def dataset_card(
    cfg: Settings, f: dict[str, Any], schema: dict[str, pl.DataType], layout: Layout | None = None
) -> str:
    c = cfg.card
    layout = layout or local_layout(cfg)
    n = f["rows"]
    size = "1M<n<10M" if 1_000_000 <= n < 10_000_000 else "100K<n<1M" if n >= 100_000 else "n<100K"
    synth_rows = sum(f["synthetic"].values())
    yaml = [
        "---",
        f"pretty_name: {json.dumps(c.title)}",
        f"license: {c.license}",
        "language:",
        "- en",
        "size_categories:",
        f"- {size}",
        "task_categories:",
        "- tabular-classification",
        "tags:",
        "- history",
        "- geospatial",
        "- synthetic-data",
        "- data-quality",
        "configs:",
        "- config_name: default",
        "  data_files:",
        f'  - split: train\n    path: "{layout.pattern}"',
        "---",
    ]
    body = [
        f"# {c.title}",
        "",
        f"> **Not for operational use.** Not for {NOT_FOR}. Data: {SOURCE}.",
        "",
        f"{f['real_rows']:,} original THOR Vietnam records ({f['first_date']} to {f['last_date']}), cleaned and "
        f"typed, plus {synth_rows:,} synthetic rows that are flagged on every row (`is_synthetic`, `fill_mode`, "
        "`filled_columns`). Original rows are never modified. Built with the open-source "
        "`thor-vietnam-synth` pipeline; the synthetic rows come from a MOSTLY AI generator trained "
        "locally (no data left the machine).",
        "",
        "## Loading",
        "",
        "```python",
        "import polars as pl",
        "",
        f'lf = pl.scan_parquet("{layout.load}"'
        + (", hive_partitioning=True)" if layout.hive else ")"),
        'real = lf.filter(~pl.col("is_synthetic"))  # original records only',
        "# best estimate: originals without an imputed copy, imputed copies, gap records",
        "augmented = lf.filter(",
        '    (~pl.col("is_synthetic") & ~pl.col("has_imputed_version"))',
        '    | pl.col("fill_mode").is_in(["impute", "temporal_gap"])',
        ")",
        "```",
        "",
        *(
            [f'With the `datasets` library: `load_dataset("{layout.repo_id}")`.', ""]
            if layout.repo_id
            else []
        ),
        "## Rows",
        "",
        "| subset | rows |",
        "|---|---:|",
        f"| original records | {f['real_rows']:,} |",
        *[f"| synthetic, `{k}` | {v:,} |" for k, v in sorted(f["synthetic"].items())],
        f"| total | {n:,} |",
        "",
        "`impute` rows are copies of an original record with the missing values generated "
        "(`source_record_id` points to it, and the original has `has_imputed_version = true`). "
        "`temporal_gap` rows fill months the source systems under-recorded. `rebalance` rows exist for "
        "machine-learning experiments only. Leave them out of any statistic.",
        "",
        "## Quality",
        "",
        "`datasheet.md` sums up the data-quality audit and the imputation benchmark; the pipeline's "
        "`reports/data_quality.md` (duplicates, coverage, validity, consistency) and `reports/evaluation.md` "
        "(imputation accuracy, conformal coverage, SDMetrics) have the details. In short: synthetic values "
        "are plausible draws, not recovered truth.",
        "",
        "## Columns",
        "",
        FIELDS_NOTE,
        "",
        "| column | type | description |",
        "|---|---|---|",
        *field_rows(schema),
        "",
        "## Licence and citation",
        "",
        *licence_lines(cfg),
        "",
    ]
    return "\n".join(yaml + body)


# --------------------------------------------------------------------------- driver
def outputs(cfg: Settings) -> list[Path]:
    d = cfg.paths.docs_dir
    return [d / "datasheet.md", d / "dataset_card.md", d / "croissant.json"]


def run(cfg: Settings, force: bool = False) -> dict[str, Any] | None:
    if not cfg.card.enabled:
        logger.info("card disabled in the config")
        return None
    if stage_done(cfg, STAGE, outputs(cfg), force):
        return None
    schema = file_schema(cfg)
    f = facts(cfg)
    docs = cfg.paths.docs_dir
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "datasheet.md").write_text(datasheet(cfg, f, schema), encoding="utf-8")
    (docs / "dataset_card.md").write_text(dataset_card(cfg, f, schema), encoding="utf-8")
    beside = store_dir(cfg).parent / "croissant.json"
    beside.write_text(
        json.dumps(croissant(cfg, schema, f), indent=2, default=str), encoding="utf-8"
    )
    validate_croissant(beside)
    shutil.copyfile(beside, docs / "croissant.json")
    mark_stage(cfg, STAGE, outputs(cfg))
    logger.info(
        f"card: datasheet, dataset card and Croissant ({len(schema)} fields, validated) for "
        f"{f['rows']:,} rows in {store_dir(cfg).name}/"
    )
    return {"facts": f, "fields": len(schema), "croissant": beside, "id_column": ID_COL}
