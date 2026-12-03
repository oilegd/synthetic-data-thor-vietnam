# Methodology

How every stage works, the assumptions behind each number, and every place where a library
forced a workaround or a downgrade. Numbers quoted here come from the full THOR Vietnam file
(`THOR_Vietnam_7_31_2013.csv`, 2.6 GB, 4,670,422 data lines, 85 columns) on a CPU-only
laptop with 12 logical cores and 16 GB RAM.

Contents: [1 Data](#1-data-and-provenance) · [2 Ingest](#2-ingest) · [3 Describe](#3-describe) ·
[4 ML](#4-machine-learning) · [5 TDA](#5-topological-data-analysis) · [6 Maps](#6-maps) ·
[7 Synthetic data](#7-synthetic-data-mostly-ai-local-mode) · [8 Gap filling](#8-gap-filling) ·
[9 Reproducibility](#9-reproducibility) · [10 Deviations from the brief](#10-deviations-from-the-brief)

## 1. Data and provenance

THOR (Theater History of Operations Reports) is a US Air Force compilation of aerial bombing
records, released by data.mil (Defense Digital Service). The Vietnam file merges several
historical source systems (`SOURCERECORD`), so coverage, coding and completeness change over
time. One row is roughly one aircraft-mission x weapon line. A row is **not** a mission, a
sortie or a bomb. The schema is never hard-coded: `thor ingest` infers it at runtime and writes
[`schema.md`](schema.md).

## 2. Ingest

**Streaming sanitiser.** THOR mixes properly quoted fields that contain commas
(`"FACTORY,ANY"`) with stray, unterminated quotes (`"OB   33`). No single quoting setting
parses every line, so Polars' and DuckDB's CSV readers both stop. Before any parsing, the raw
file is streamed once, in constant memory (~18 s):

* lines without quotes are copied byte for byte (line endings normalised);
* a quoted line that has the right field count when split on commas has stray quotes, which
  are removed (11 lines);
* otherwise the line is parsed with Python's `csv` module and re-quoted (135 lines);
* anything else is rejected to `data/processed/thor_quarantine/rejected_lines.tsv` (0 lines).

**Runtime typing.** Every column is read as text and then typed. A strided sample of
200,000 rows decides "numeric" when ≥ 99.5% of the non-null values parse. Codes and IDs
(`SOURCEID`, `MFUNC`, `TGTID`, ...) stay strings, and so does any column whose values carry
leading zeros. `NULL`, `N/A`, `?`, `UNKNOWN` and similar tokens, and the numeric sentinels
`-1`/`-1.1`, become null. `PERIODOFDAY` keeps only `D/N/M/E`.

**Dates.** `MSNDATE` is parsed with an ordered list of formats. The 2 rows that never parse
(`19700229`, which is not a date) are written to `thor_quarantine/` with their raw string
(`MSNDATE_RAW`) and logged; they are left out of the partitioned store.

**Coordinates.** `is_valid_coord` is true when the target latitude and longitude are both
present, non-zero, and inside lat 5–25 / lon 95–115. That is 75.8% of rows. Rows are flagged,
never dropped (`ingest.drop_invalid_coords: false`).

**Weapon class.** THOR has no weapon-class column; `WEAPONTYPECLASS` is derived. An ordered
list of regular expressions in [`config/weapon_classes.yaml`](../config/weapon_classes.yaml)
maps `WEAPONTYPE` names to `GUIDED_BOMB`, `CLUSTER`, `MINE`, `MISSILE`, `ROCKET`, `GUN`,
`INCENDIARY`, `NON_ORDNANCE` and `GP_BOMB`; the first rule that matches wins. Names that no
rule matches fall back to the numeric `GUNMISSILEBOMBTYPE` code (1 → `OTHER_BOMB`, 2 → `ROCKET`, ...). The mapping of every distinct
weapon name, and the rule that fired, is in `reports/tables/weapon_class_mapping.csv`, and a
pure-Python twin of the Polars expression is tested against it. 51% of rows have no weapon
type at all (reconnaissance, support and other non-strike lines, or `UNKNOWN`) and keep a
null class.

**Campaign phases.** [`config/phases.yaml`](../config/phases.yaml) defines contiguous,
non-overlapping phases from Rolling Thunder to the 1973–75 wind-down; the dates and their sources
are cited in the file. Phases are validated for contiguity at load time.

**Partitioning.** The cleaned data is written as Hive `year=YYYY/month=MM` Parquet with zstd
(level 3): one file and one row group per month, 121 partitions, 278 MB. Both engines are
benchmarked on the first 300,000 rows and `engine: auto` picks the faster one (full-data
run reported here; the timings vary between runs, DuckDB took 3.9–5.5 s in ours):

| engine | time | files | size |
| --- | ---: | ---: | ---: |
| Polars `sink_parquet(PartitionBy)` | 0.73 s | 66 | 18.0 MB |
| DuckDB `COPY ... PARTITION_BY` | 5.54 s | 116 | 23.4 MB |

**Temporal coverage gaps.** Monthly counts (and month x `TGTCOUNTRY` counts) are compared with
a centred 13-month rolling median. A cell is flagged when it falls below 0.35 x that median
(country cells only when the median is ≥ 500). Two known *real* declines are listed in
`ingest.gaps.ignore` so that they are reported but never filled: the 37-day bombing pause over
North Vietnam (24 Dec 1965 – 31 Jan 1966) and everything after the fall of Saigon. Flagged on
the full file: 1965-07/08/09 (the source systems barely cover mid-1965), 1967-11 (587 records
against ~49,600 expected), 1969-03, and 11 month x country cells. These flags are statistical
signals of probable under-recording, not historical findings.

## 3. Describe

All tables are lazy Polars aggregations over the partitioned store; only the aggregates are
materialised. Figures use one colourblind-safe categorical palette in a fixed order, a
single-hue sequential ramp for magnitudes, neutral grey bands for campaign phases and never a
second y-axis.

**Tonnage proxy** = `NUMWEAPONSDELIVERED x WEAPONTYPEWEIGHT / 2000` (short tons), with
these assumptions:

* `WEAPONTYPEWEIGHT` is the nominal weight of one weapon in pounds.
* Only ordnance classes count (bombs, cluster, incendiary, mines, rockets, missiles). Guns
  (rounds) and non-ordnance (leaflets, flares) count zero.
* Rows with more than 1,000 weapons are excluded as unit or entry errors (74 rows), and so are
  rows with missing counts or weights. Exclusions are tabulated in
  `tonnage_exclusions.csv`.

The result (~6.1 million short tons) is a **lower bound for the recorded rows**, not an
estimate of everything dropped: records with missing weights contribute nothing.

## 4. Machine learning

* **Target:** `ml.target` (`WEAPONTYPECLASS` by default; `MFUNC_DESC` also works). The top
  classes with ≥ 50 examples are kept, the rest become `OTHER`.
* **Sample:** 500,000 labelled rows, drawn partition by partition in proportion to partition
  size, so the full data never sits in memory.
* **Split:** train ≤ 1970, validate 1971 (early stopping and Optuna), test ≥ 1972. A random
  80/20 split is reported as an optimistic baseline.
* **Model:** LightGBM with native categorical features. Each categorical keeps at most 254
  levels; rare and unseen levels map to `__OTHER__`. Coordinates of rows with
  `is_valid_coord = false` are masked to missing rather than trusted. Optuna (TPE) runs at
  most 30 trials, time-boxed to 15 min. The tuned parameters are refit with early stopping.
* **Metrics:** macro-F1 (headline), balanced accuracy and accuracy, a confusion matrix, and
  SHAP from `TreeExplainer` on 5,000 test rows. LightGBM's own `pred_contrib` is the fallback.
* **Results:** test macro-F1 is 0.267 on the time split vs 0.410 on the random split. The gap
  is the cost of distribution shift: new aircraft, weapons and theatres after 1971. The
  time-based number is the honest one.

The fitted model, feature spec and tuned parameters are saved with joblib
(`data/processed/models/`) and reused for train-synthetic-test-real.

## 5. Topological data analysis

For each month, the valid target points are:

1. projected to UTM 48N (EPSG:32648) and expressed in km;
2. snapped to a 500 m grid, with duplicates dropped (thousands of rows share a target);
3. reduced to at most 3,000 points by farthest-point sampling (FPS, maxmin). FPS keeps
   isolated clusters that random sampling would miss, and the covering radius (typically
   5–6 km) is recorded per month;
4. filtered with a Vietoris–Rips complex up to 100 km (`giotto-ph`'s `ripser_parallel`, H0
   and H1, `collapse_edges=True`).

**Features per month:**

* H0 and H1 persistence entropy and Wasserstein and landscape amplitudes (`giotto-tda`);
* the number of H0 clusters still separate at 25 km;
* the number of H1 loops with lifetime ≥ 25 km;
* the longest H1 lifetime and the total H1 persistence.

25 km is chosen to exceed the FPS covering radius, so sampling artefacts are not counted as
structure. Bars still alive at the 100 km threshold are capped at the threshold. Lowering the
threshold from 200 km to 100 km cut the cost from ~13 s to ~3 s per month (5.5 min for all
95 months with enough points). The 1967-11 recording gap shows up as a collapse in every
feature, so TDA independently confirms the gap that ingest flags.

**Mapper** (`giotto-tda`) runs on a 20,000-record sample. The lens is (time, northing),
with 12 intervals and 35% overlap; DBSCAN clusters on standardised (easting, northing, time,
log weapons, night flag). The graph is drawn as an interactive plotly HTML file coloured by
campaign phase.

**Does topology add signal?** We predict next month's log record count with 5-fold
time-series CV. MAE: 0.455 for the naive last-month baseline, 0.601 for LightGBM on counts,
0.603 for counts + TDA features. Topology does not improve this forecast. This is reported as
is.

**Licence:** giotto-ph and giotto-tda are **AGPLv3**. If `giotto-ph` is unavailable,
persistence falls back to `ripser`; without `giotto-tda`, numpy implementations of the same
feature definitions are used (tested to match within 1e-6). The backend used is logged and
written to the report.

## 6. Maps

* **Interactive:** `lonboard` `ScatterplotLayer` HTML pages (deck.gl, GPU in the browser) with
  a year range slider. The slider is a `DataFilterExtension` linked client-side with
  `jsdlink`, so it keeps working in the static HTML. Points are coloured by a 4-group weapon
  scheme (3 palette slots + neutral "other"). One map covers all years (1.5 M points, sampled
  in proportion to each month) and one map covers each phase.
* **GeoParquet:** every valid target point (3.54 M) is written as GeoParquet 1.1 with native
  GeoArrow point encoding, partition by partition with a streaming writer.
* **Density:** datashader log-density rasters, accumulated partition by partition, drawn over a
  basemap. Outputs: all years, a small multiple per phase on a shared log scale, and the
  real-vs-synthetic comparisons.

## 7. Synthetic data (MOSTLY AI, local mode)

**SDK and mode.** `mostlyai[local]` 6.3.1 with `MostlyAI(local=True, ...)`: the TabularARGN
model trains and generates on this machine through the open-source `mostlyai-engine`. No API
key, no account, no upload.

**Training data.** A proportional stratified sample of 200,000 records (199,997 after
per-stratum rounding), split at random into 159,998 training rows and 39,999 holdout rows. The holdout is the reference for the QA report
and the test set for TSTR.

**Column design:**

* The date is modelled as three categoricals (`year`, `month`, `day`). Any (year, month) can
  then be seeded during gap filling, even one that is absent from the training sample.
  Generated days are clipped to the month length.
* Coordinates are one `LATLON` column with MOSTLY AI's `TABULAR_LAT_LONG` encoding, null when
  `is_valid_coord` is false.
* `campaign_phase`, country, target type, aircraft, service, weapon class, weapon type, period
  of day and mission function are categoricals. `NUMWEAPONSDELIVERED` and `WEAPONTYPEWEIGHT`
  are numeric; the weight keeps the tonnage proxy computable for synthetic rows.
* After generation, `campaign_phase` and `is_valid_coord` are **recomputed** with the ingest
  expressions. The share of rows where the generated phase matches the date-implied phase is
  reported as a coherence check.

**Training settings.** `MOSTLY_AI/Small`, `max_training_time` 20 min (laptop cap),
`max_epochs` 100, `enable_flexible_generation` on (needed for seeds and imputation), value
protection off. The data are public, non-personal historical records; keeping true rare
categories matters more here than privacy protection. The generator is exported to
`data/processed/synth/generator.zip` and can be re-imported on another machine.

**Quality.** `mostlyai-qa` compares the synthetic data with the training data, using the
holdout as reference. It reports uni-, bi- and trivariate accuracy, embedding similarity, a
discriminator AUC and the distance to the closest record (DCR, with the holdout as reference
for "no copying"). Train-synthetic-test-real (TSTR) vs train-real-test-real (TRTR) uses the
LightGBM setup of the ML stage: the same feature spec, the tuned parameters and an
early-stopping split taken from the respective training source. Both models are scored on
the real holdout.

**Library adaptations (read from the installed source):**

* `mostlyai.qa.report` is keyword-only
  (`syn_tgt_data=, trn_tgt_data=, hol_tgt_data=`), not positional `(syn, trn, hol)`.
* mostlyai-qa has no lat/long type, so `LATLON` is split into two numeric columns for QA.
* Seeded generation keeps seed columns and passes extra seed columns through, which is how
  imputed copies are joined back to their source record. Nulls are generated only in columns
  listed in `imputation.columns`; elsewhere they stay null.
* **Local server binding.** On Windows the SDK serves its local API over TCP on
  `0.0.0.0:8080`: reachable from the network, and two runs collide on the fixed port.
  `thor_synth.synth.connect` binds it to `127.0.0.1` on a free port instead, via a small
  wrapper around `LocalServer._create_server`. On Linux and macOS the SDK already uses a Unix
  domain socket and nothing is changed.
* The QA embedding model (`bge-small-en-v1.5`, GGUF) is downloaded from Hugging Face on first
  use and cached. If QA fails (for example offline), the stage logs it and continues; the
  error is shown in the report.

## 8. Gap filling

`thor fill` writes `data/processed/thor_filled/` with every original row and value unchanged,
plus synthetic rows. Each row carries:

| column | meaning |
| --- | --- |
| `is_synthetic` | false for original records, true for generated ones |
| `fill_mode` | `impute`, `temporal_gap` or `rebalance` (null for originals) |
| `filled_columns` | comma-separated columns whose values were generated |
| `source_record_id` | `RECORD_ID` of the record an imputed copy was derived from |
| `has_imputed_version` | on an original: an imputed copy of it exists |

Synthetic rows get new `RECORD_ID`s above the real maximum.

**(a) Imputation.** Records matching each target's SQL filter (`fill.impute.targets`) are
sampled per partition (capped at 50,000 per target) and passed to the generator as seeds with
all their known values. Only the null values of the target columns are generated. A record
matching several targets gets **one** copy with all of those columns imputed. Defaults: a
missing weapon class (and type and weight) on records that delivered weapons, and invalid
coordinates on records with a known target country. Imputed coordinates are re-validated
against the bounding box; some fall outside and stay flagged invalid.

**(b) Temporal gaps.** For each month flagged by ingest:

1. The deficit (rolling median − observed) is allocated across target countries in
   proportion to each country's own shortfall that month.
2. Month x country cells flagged on their own are added.
3. Seeds fix year, month, the target country, and days spread evenly over the month. The
   generator produces everything else.

`fill_gap_summary.csv` compares observed, expected and generated volumes for every gap;
`fill.temporal.max_rows` caps the total (with a logged scale factor).

**(c) Rebalancing (optional).** Classes of `fill.rebalance.column` below 2% of labelled
records are topped up towards that share (capped at 20,000 rows), by seeding the class
value. These rows exist to test whether augmentation helps rare-class ML. They are **excluded
from the `augmented` view**. A LightGBM comparison (real vs real + rebalancing rows, both
scored on the real holdout) is reported.

**Views.** `thor_synth.io.view(scan_filled(cfg), kind)` selects:

| view | rows | use |
| --- | --- | --- |
| `real` | original records only | anything factual |
| `augmented` | originals without an imputed copy + imputed copies + temporal-gap rows | "what a complete record might look like"; no record is counted twice |
| `synthetic` | every generated row | inspection |

`thor describe --view augmented` (or `real`, `synthetic`) rebuilds every descriptive table and
figure on a view, under `reports/views/<view>/`.

**Invariants**, checked at the end of every fill run and in the tests (on the fixture, with a
stand-in generator):

* original rows are preserved exactly, value for value;
* there is one imputed copy per flagged original;
* the view counts add up;
* `RECORD_ID`s are unique;
* every synthetic row is fully flagged.

## 9. Reproducibility

* One config ([`config/default.yaml`](../config/default.yaml), seed 42) is validated with
  pydantic; unknown keys fail. `config/sample.yaml` and `config/fixture.yaml` are overlays,
  and `--set key=value` overrides single keys.
* Stages are idempotent. Each writes a marker (`data/processed/_stages/<stage>.json`) with a
  hash of the config sections it depends on, and is skipped while its outputs exist. A
  changed config is reported, and `--force` rebuilds.
* `uv.lock` pins every package. On Linux, torch comes from the PyTorch CPU index, which avoids
  ~3 GB of unused CUDA libraries.
* MOSTLY AI training is not bit-for-bit reproducible across machines (multi-threaded CPU
  training). The exported generator zip is the reproducible artefact.
* The Optuna search is time-boxed, so the number of completed trials depends on the machine
  and its load. Two full runs on the same laptop completed 29 and 30 trials, with time-split
  test macro-F1 of 0.267 and 0.265. The committed reports come from the 29-trial run, whose
  tuned parameters the TSTR evaluation reuses. The runtime table in the README comes from
  the 30-trial run, because the 29-trial run was paused by Windows standby. Raise
  `ml.optuna.timeout_seconds` well above the expected search time to fix the trial count at
  `ml.optuna.n_trials`.

## 10. Deviations from the brief

| Brief | What was done | Why |
| --- | --- | --- |
| giotto-tda as published | its hard pin `scikit-learn==1.3.2` overridden to 1.5.x (`[tool.uv] override-dependencies`) | 1.3.2 has no NumPy-2 wheels and conflicts with mostlyai and shap. Every giotto feature used here is covered by tests |
| giotto-tda Mapper as shipped | `ListFeatureUnion.fit_transform` patched at runtime | its internal call does not match scikit-learn's metadata-routing signature |
| giotto-tda Mapper plotting | own plotly (HTML) and matplotlib (PNG) rendering of the Mapper graph | giotto's plotting uses the colour-bar property `titleside`, removed in plotly ≥ 6 |
| `qa.report(syn, trn, hol)` | `qa.report(syn_tgt_data=..., trn_tgt_data=..., hol_tgt_data=...)` | the installed mostlyai-qa (1.10) is keyword-only |
| Basemap tiles from CartoDB | Esri World Gray Canvas (contextily) and OpenFreeMap Positron (lonboard), both configurable | CartoDB raster tiles now answer "API key required" |
| lonboard `basemap_style=` | `basemap=MaplibreBasemap(style=...)` | the keyword was removed from lonboard |
| GeoParquet via `GeoDataFrame.to_arrow()` | Arrow table with a native point struct and hand-written `geo` metadata | `to_arrow()` did not attach GeoParquet metadata; writing partition by partition also keeps memory flat |
| CSV read directly | streaming sanitiser first | 146 malformed lines stop both CSV readers |
| MOSTLY AI local defaults | server bound to 127.0.0.1 on a free port (Windows) | the default listens on all interfaces on a fixed port |
| `fill.temporal.max_rows` 100,000 | 200,000 | the flagged deficit on the full file is ~153,000; the cap is a safety limit, not a target |
