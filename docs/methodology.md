# Methodology

How every stage works, the assumptions behind each number, and every place where a library
forced a workaround or a downgrade. Numbers quoted here come from the full THOR Vietnam file
(`THOR_Vietnam_7_31_2013.csv`, 2.6 GB, 4,670,422 data lines, 85 columns) on a CPU-only
laptop with 12 logical cores and 16 GB RAM.

Contents: [1 Data](#1-data-and-provenance) · [2 Ingest](#2-ingest) ·
[3 Data quality](#3-data-quality) · [4 Describe](#4-describe) · [5 ML](#5-machine-learning) ·
[6 TDA](#6-topological-data-analysis) · [7 Maps](#7-maps) ·
[8 Synthetic data](#8-synthetic-data-mostly-ai-local-mode) · [9 Gap filling](#9-gap-filling) ·
[10 Evaluation](#10-evaluation) · [11 Panels](#11-panels-hotspots-and-a-forecast-benchmark) ·
[12 Missions](#12-synthetic-missions-two-tables) ·
[13 Web map and docs](#13-web-map-and-data-documentation) ·
[14 Reproducibility](#14-reproducibility) ·
[15 Deviations from the brief](#15-deviations-from-the-brief)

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

## 3. Data quality

`thor quality` runs about 80 checks on the processed store, grouped by the usual data-quality
dimensions: schema, completeness, validity, consistency, uniqueness, coverage, accuracy and
drift. Each check has an explicit rule and threshold in `config/default.yaml` (`quality`) and
returns one of five statuses: **pass**; **warn** (a warning-level rule is violated); **fail**
(an error-level rule is violated: an impossible value, or an invariant the pipeline relies
on); **info** (descriptive, no threshold); **skipped** (column, file or library missing).
Every check reports the observed value, the rule, the number of affected rows out of the rows
it could test, and a few example `RECORD_ID`s. The full table is `reports/tables/dq_checks.csv`.
The readable report is [`reports/data_quality.md`](../reports/data_quality.md).

The checks **never modify the data**. Duplicate candidates are written to a side table
(`data/processed/quality/duplicates.parquet`: rule, record, group, rank) and joined on demand
with `io.with_duplicate_flags`, so the processed store, and every stage built on it, stays
unchanged. `quality.fail_on` (`never` by default; `error` or `warn`) turns findings into a
non-zero exit code for CI.

**How the checks work.** Each family of checks is one lazy Polars aggregation over the
partitioned store, so the 4.67 million rows are never loaded at once. The run takes about 6
minutes on the full file.

* *Schema.* A **pandera** contract (Polars backend) is built at runtime from the inferred
  schema, not hard-coded. It covers dtypes, non-null keys, a unique `RECORD_ID`, physically
  possible coordinates, non-negative counts and the closed domains (period of day, campaign
  phase, weapon class, month). It is validated in batches of whole partitions (at most 250,000
  rows each), so memory stays flat. Global `RECORD_ID` uniqueness is a separate check.
* *Consistency.* Rules re-derive every derived column from its inputs: partition keys vs
  date, phase vs date, the coordinate flag, the 0.25°/0.125° grid columns, the `KML` copies
  and the Indian-1960 datum copy. Functional dependencies (weapon type -> unit weight and
  class), the source weapon code (`GUNMISSILEBOMBTYPE` 2/3/4 = rocket / missile / gun) vs the
  derived class, service vs flying country, and attributes that should be constant within a
  mission are tested too. So are period-of-day vs clock time and **target country vs
  coordinates**. For the last one, Natural Earth 1:50m borders (public domain, downloaded once
  to `data/external/`) are rasterised on a 0.02° grid with a 10 km tolerance, and North and
  South Vietnam are split at 17°N.
* *Uniqueness.* Three rule-based duplicate definitions apply only to rows where every rule
  column is present, because two missing callsigns are not "equal":
  * the **THOR FAQ** rule: same aircraft, callsign, weapon, time over target, date and
    coordinates;
  * the **2016 draft data-dictionary** rule;
  * a relaxed rule without the callsign.

  Near-duplicates come from **Splink** (Fellegi–Sunter scoring within one flight and weapon):
  see the finding below.
* *Coverage.* Months flagged by `thor ingest`; gaps per source system inside its active
  periods; clock-time and day-of-month heaping; weekday balance. A source's active periods
  drop 0.5% straggler records at each end, and six or more silent months split two periods.
* *Accuracy.* The tonnage proxy is compared with published totals, and the reported coverage
  gaps with the data. Both sets of figures are in
  [`config/references.yaml`](../config/references.yaml), each with its source and a
  `verified` flag. All are secondary accounts that this project could not check against the
  primary source. If the Kaggle glossaries are present, weapon and aircraft codes and unit
  weights are checked against them (otherwise the check reports "skipped").
* *Drift.* Population stability index (PSI) of key categorical columns between consecutive
  years.

**How the checks are tested.** `tests/test_quality.py` uses fault injection. Every check runs
twice: on a clean copy of the fixture, where it must pass, and on a copy with one defect
planted on purpose, where it must report exactly the planted rows. The planted defects
include a dropped column, a changed dtype, a date in 1980, a latitude of 123°, coordinates
rounded to 0.1°, a weapon count of 9999, a clock time of `2575`, an unknown period code, a
partition year that disagrees with the date, a weapon with two unit weights, a gun code on
rockets, a datum copy 11 km off, a repeated `RECORD_ID` and exact copies. Some tests build
their own data:

* copies of records from another source system, for the duplicate rules;
* copies 100 m and five minutes off, which Splink must find and the exact rule must miss,
  next to other rows of the same flights (later, elsewhere, another load), which it must not
  flag;
* a two-record mission flown by two aircraft types;
* clock times stored in UTC, which the period-of-day test must recognise;
* a fake border file, with targets in the wrong country, on the wrong side of 17°N and at
  sea;
* a source system that falls silent for a month;
* published totals at known ratios.

**What the full file shows.** These are signals about the record, not corrections to it:

| finding | evidence |
| --- | --- |
| 9 physically impossible coordinates | `TGTLATDD_DDD_WGS84` up to 135.7°; the contract fails. They were already outside the coordinate box, so no downstream result uses them |
| placeholder clock times | `0800` holds 10.4% and `0000` 8.9% of `TIMEONTARGET` (a uniform day: 0.07% per minute). `0800` holds 25% of SEADAB's records, `0000` 19% of CACTA6570's |
| clock times are UTC | a day-coded (`D`) record is in local daylight 45% of the time if `TIMEONTARGET` is local, and 93% of the time if it is UTC (Indochina is UTC+7); for night-coded records the shares are 62% and 6% |
| malformed clock times | 10,401 values that are not `HHMM`, plus 377 impossible ones (0.23%) |
| implausible counts | 2,430 `NUMWEAPONSDELIVERED` above 5,000, of which 109 are exactly 9999 (a placeholder); 173 `NUMOFACFT` above 100 (max 967) |
| country vs coordinates | 3.0% of located targets lie in another country or on the wrong side of 17°N, and 1.9% lie at sea. North Vietnam is the outlier: 4.5% fall in Laos or elsewhere, and 7.3% in the Gulf of Tonkin |
| redundant copies | the "Indian 1960" coordinates equal the WGS84 ones in 64.8% of rows (median shift 0 km); the `KML` coordinates equal them in all but 4 rows |
| duplicate candidates | no exact duplicates. The THOR FAQ rule can only test the 2.8% of rows with a callsign, all from 1970–73 (callsigns are missing before 1970), and flags 941 extra copies. The relaxed rule tests 42% of rows and flags 12,087 (0.62%). No group spans two source systems |
| near-duplicates | Splink scores the 36,874 pairs of rows that share date, aircraft, callsign and weapon (130,474 rows where the FAQ rule applies). 2,079 pairs reach p ≥ 0.5: 844 are already caught by the exact rules and 1,235 are not. Almost all of those share the mission number and the minute, but their coordinates sit 0.1–1 km apart (498 pairs), 1–5 km apart (493) or more than 5 km apart (238, mean p 0.71): candidate re-entries with re-digitised coordinates. The FAQ rule's own 953 pairs score a median of 0.989 |
| coverage | months flagged at ingest: 1965-07/08/09, 1967-11 and 1969-03. CACTA6669 is silent in November 1967 (0 rows; median 46,504), which matches the reported loss of that month's tape. CACTA6570 covers two separate periods, 1965-10..12 and 1970 |
| completeness by source | `TGTTYPE` is 87% null in SEADAB and 4% in CACTA6669. Its 39% overall null share, and the jump after 1970, are source-system artefacts |
| published totals | tonnage proxy / published total: Laos 0.95, Cambodia 0.72. Both reported gaps (before October 1965, November 1967) are visible in the data |
| drift | PSI above 0.25 between most consecutive years for aircraft, service, mission function and target country; largest at 1973->74, the US withdrawal |

**Why a duplicate flag is only a candidate.** Rows of one flight share the flight callsign,
date and aircraft, and often the time over target and the target. THOR's FAQ treats rows that
agree on all of these as possible duplicates, but the record cannot tell a duplicate entry from
two aircraft of the same flight reported separately. Mission numbers show the problem: 58% of
the FAQ rule's pairs share a mission number, while 35% are one to four numbers apart, which is
how separate aircraft or elements of one flight are numbered.

**How the Splink model got here.** Two unsupervised designs failed:

1. The first was trained on every record and seeded with a "same mission" rule. It linked
   64% of the sampled records, nearly all of them pairs from one mission: a model of
   missions, not of duplicates.
2. The second was trained by EM inside flight blocks (date, aircraft, callsign). It found
   no pair at all. In a block, 54,544 of 312,053 pairs share the exact time and place,
   mostly the one-row-per-weapon rows of one mission. EM took that as the "match" class, so
   even the FAQ rule's identical rows scored at most 0.67.

The model now in use is a Fellegi–Sunter model *conditional on the block*:

* **Block:** date, aircraft, callsign and weapon type, the fields the FAQ rule needs to be
  equal. Only the 130,474 rows where the rule applies (callsign and weapon present) are used.
* **m** (how a record entered twice looks) is set in `quality.splink.m`. A copy keeps its
  mission number (0.9), weapon count and target type (0.9), and its time over target (0.85
  exact, 0.12 within 15 minutes) and coordinates (0.85 within 100 m).
* **u** (how two different rows of one block look) is estimated by EM over the block pairs,
  with m and the prior fixed.
* **The prior** is the share of block pairs the exact rule pairs, divided by an assumed recall
  of 0.8.
* **The cut** is p ≥ 0.5, i.e. more likely a duplicate than not.

Splink then scores the pairs with these parameters. Its useful output is the set of pairs the
exact rule misses, with a per-comparison match weight that says why each pair scored as it did.

## 4. Describe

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

## 5. Machine learning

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

## 6. Topological data analysis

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

## 7. Maps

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

## 8. Synthetic data (MOSTLY AI, local mode)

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

## 9. Gap filling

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

## 10. Evaluation

`thor evaluate` asks how much the other stages can be trusted. Its six parts are independent;
each one is skipped, with the reason in the report, when its input is missing.

**Imputation: a masking test.** Real holdout rows (the 20% `thor synth` kept away from the
generator) with a known value have that value hidden and imputed again. Each task hides the
columns `thor fill` imputes together; for example, the weapon class is hidden together with
the weapon type and weight, because the type alone gives the class away. Five methods fill
the gaps:

* **mode**: the most frequent value (median coordinates);
* **hot deck**: a random donor from the same year, month and aircraft, else the same month,
  else any row;
* **LightGBM**: one gradient-boosted model per column, a single pass in the MissForest style;
* **MICE**: chained equations (`IterativeImputer`), for coordinates and other numbers only;
* **MOSTLY AI**: seeded generation, with every other column of the row given.

Accuracy and macro-F1 measure row-by-row recovery. The total variation distance (TVD)
between the imputed and the true value distribution measures whether the filled data keep
the right *shares*, which is what any statistic computed on the filled store depends on.
The two pull apart: the mode is often right but has the worst TVD, while a random donor has
a low TVD and poor accuracy. Coordinates are scored by the great-circle error. The hidden
values here are missing *completely at random*; the values `thor fill` imputes are missing
because a source system did not record them, so these scores are an upper bound on the
accuracy there.

**Conformal prediction sets (MAPIE).** The `thor ml` booster is wrapped as a fitted
scikit-learn classifier and calibrated with split conformal prediction:

* **Calibration:** labelled rows from the validation year that the model never saw (rows
  drawn by `thor ml` are excluded).
* **Test:** the later years.
* **Scores:** LAC, the plain probability score, and APS, cumulative probabilities, which
  gives larger but more adaptive sets.
* **Contrast:** the same rows shuffled into two random halves. These meet the
  exchangeability assumption the coverage guarantee rests on; the time split does not.

The gap between the two is the price of drift.

**Spatial cross-validation.** The same classifier, the same parameters and a fixed number of
rounds are scored with random K-fold and with K-fold over 1° x 1° blocks, so that targets
near a test target are never in its training folds. The difference measures how much of the
score is spatial autocorrelation rather than transferable signal.

**SDMetrics.** A second opinion on `thor synth`, next to the mostlyai-qa report:

* the quality report: column shapes and pair trends;
* the diagnostic report: validity and structure;
* privacy metrics: DCR baseline and overfitting protection, new-row synthesis, and disclosure
  of the target country from year, month and aircraft.

The training, holdout and synthetic samples are compared, with coordinates as two numbers.

**Conformance.** The validity and consistency checks of `thor quality` (section 3) run on
real training rows and on synthetic rows over their common columns. A check that is worse on
synthetic rows is a defect the generator invents; one that is better is a real defect it
smooths away.

**Integrity.** The filled-store invariants of `thor fill` are checked again.

**Results on the full file** ([`reports/evaluation.md`](../reports/evaluation.md)).

*Imputation*, 5,000 masked holdout rows per task:

| hidden value | best row by row | MOSTLY AI | best distribution (TVD) |
| --- | --- | --- | --- |
| weapon class (with type and weight) | LightGBM: accuracy 0.726, macro-F1 0.499 | accuracy 0.505, macro-F1 0.302, TVD 0.063 | hot deck 0.033 |
| target type | LightGBM: accuracy 0.489 (TVD 0.169) | accuracy 0.291, TVD 0.070 | **MOSTLY AI** 0.070 |
| mission function | LightGBM: accuracy 0.735 | accuracy 0.584, macro-F1 0.302, TVD 0.038 | **MOSTLY AI** 0.038 |
| coordinates | LightGBM: median 108 km, p90 299 km | median 153 km, p90 541 km | – |

The generator is never the most accurate imputer, but it keeps the shares of the values
best. A discriminative model buys its accuracy by predicting the common classes too often
(LightGBM's TVD on target type is 0.169). For coordinates every method is far off: the
median error is 108 km for LightGBM, 153 km for MOSTLY AI and 232 km for the mode, and at
most 8% of imputed points fall within 25 km of the truth. An imputed coordinate is a
plausible draw for the region and period, not a location.

*Conformal sets.* At 90% confidence with the LAC score, the time split covers 88.8% of the
1972–75 rows (mean set size 1.83), against 90.0% on the exchangeable random split. The
marginal guarantee nearly survives the drift, but it hides two failures:

* **by year:** 85.3% in 1972, the year furthest from the calibration data in volume and
  weapons, and 95.8% in 1974;
* **by class:** the two large classes are covered almost always (general-purpose bombs
  100%, non-ordnance 98.1%), while guided bombs (0.4%), mines (0%), other bombs (0%) and
  rockets (22.1%) are almost never in the set. APS sets are larger and lift incendiaries
  from 36.1% to 86.9% and cluster munitions from 61.6% to 77.5%, but do not rescue the
  rarest classes.

Conformal prediction promises coverage on average over rows, not per class. Per-class
guarantees would need class-conditional (Mondrian) calibration, with enough calibration rows
of each class. 1971 has very few guided bombs, and their use grew in 1972.

*Spatial cross-validation.* Holding out whole 1° blocks lowers macro-F1 from 0.353 ± 0.008
(random folds) to 0.305 ± 0.029, a 14% drop, while accuracy hardly moves (0.535 vs 0.530).
The rare classes are spatially clustered, so part of their score under random folds is
memorised geography. The fold-to-fold spread triples.

*SDMetrics.*

* **Quality.** The quality score is 0.867 as reported (column shapes 0.953, pair trends
  0.780) and 0.925 with shared bins (pair trends 0.897), and the diagnostic score is 1.000.
  The reported pair trends of aircraft or target type against latitude (0.43–0.45) were an
  artefact: SDMetrics bins each table on its own, and synthetic coordinates outside the
  theatre stretch the synthetic bins. With the real bin edges for both tables the same
  pairs score 0.85–0.88, and a test pins the effect. The worst single column is the weapon
  type (0.859).
* **Privacy.** Overfitting protection is 0.994: synthetic rows are no closer to the training
  rows than to the holdout. New-row synthesis is 1.000. The DCR baseline protection of 0.356
  says that synthetic rows sit much closer to real rows than random data would, as expected
  for a distribution this concentrated. Year, month and aircraft reveal the target country
  about as well from synthetic as from real data (disclosure protection 0.624).

*Conformance.* Three checks are worse on synthetic rows (share higher by more than half a
percentage point):

* **Weapon glossary.** In the real data every weapon type has exactly one unit weight and
  one class. In the synthetic rows 1.8% of weights and 2.2% of classes contradict the type.
  These stray rows touch the large weapon types, so the type-level check counts 86% and 97%
  of synthetic rows under a type with more than one value.
* **Country vs coordinates.** 11.6% of synthetic points lie outside the recorded target
  country (3.0% of real ones).

Out-of-range delivery counts (0.1%) and unclassified weapon types (0.2%) are also a little
more frequent, but stay under the half-point margin that counts as worse. The generator also
smooths away the real coordinate-precision defect (0.7% of real
coordinates are truncated, none of the synthetic ones). These are the defects to expect in
the `temporal_gap` and `rebalance` rows of the filled store, which are generated whole.
Imputed copies keep their real weapon type, weight and class unless those were the hidden
columns.

*Integrity.* All six invariants hold on the full filled store.

## 11. Panels, hotspots and a forecast benchmark

`thor panel` moves from records to places. Every record with valid target coordinates is
counted, with its tonnage, in two grids for every month:

* **PRIO-GRID**, 0.5° cells numbered as in Tollefsen, Strand & Buhaug (2012). The `gid` is
  1 at the south-west corner of the globe and runs row by row, 720 cells per row, so the
  panel joins directly to the PRIO-GRID covariates (population, terrain, conflict events).
* **H3** hexagons at resolution 4 (about 1,770 km², close to a 0.5° cell at these latitudes).

Copies flagged by the `thor_faq` duplicate rule of `thor quality` are dropped first. Only
cells that were active at some point enter the statistics. With the empty sea and inland
China included, every statistic would mostly report "the war happened on land".

**Hotspots (Getis-Ord Gi\*).** For each campaign phase, Gi\* compares each cell plus its eight
neighbours with the study area as a whole, on log(1 + records). The p-values are two-sided
and come from 9,999 conditional permutations. They are computed from esda's kept simulations
with ties counted on both sides, then cut at a 5% false-discovery rate (Benjamini–Hochberg).
Two details matter here:

* **Ties.** esda's folded p-value counts ties on one side only. In a sparse phase, a cell of
  zeros among zeros ties with almost every permutation, and came out as a "significant cold
  spot". It is now not significant, and a test pins this.
* **Resolution.** A permutation p-value cannot fall below 2 / (permutations + 1). With about
  650 cells, the FDR cut at 999 permutations needs dozens of cells at that floor before any
  passes. 9,999 permutations lower the floor tenfold, at the cost of well under a second per map.

**Moran's I on two zonings.** The global Moran's I of every phase is computed on both grids.
If the clustering were an artefact of where the cell edges fall (the modifiable areal unit
problem), squares and hexagons of similar size would disagree.

**Grid statistics against topology.** For every month, the stage computes the Moran's I of
the PRIO-GRID surface, the number of Gi\* hot cells and the number of connected hot regions.
These are set against the monthly TDA features of section 6. The closest pair is "how many
separate hot regions" against "how many H0 clusters survive at 25 km". Both statistics grow
with the number of points, so a partial Spearman correlation holding log monthly records
fixed is reported next to the plain one.

**Forecast benchmark.** The forecast predicts next-month records per PRIO-GRID cell:

* **Model.** LightGBM with a Poisson objective. Its features use earlier months only: lags 1,
  2, 3 and 12, 3- and 12-month means, the mean of all earlier months, months since the cell
  was last active, the same quantities averaged over the neighbours, theatre-wide activity
  last month, month of year and the cell centroid.
* **Split.** It trains on years ≤ 1970, stops early on 1971 and is scored on 1972–75.
* **Baselines.** Persistence (last month), seasonal (same month last year) and the cell's
  mean over the training years.
* **Metrics.** MAE, RMSE, Poisson deviance, Spearman correlation, and precision@20: the share
  of each month's 20 busiest cells that are among the 20 predicted.
* **Cell universe.** Every cell active at some point in the record. This is known in advance,
  not forecast.
* **Empty months.** A month without a single record anywhere in the theatre is a gap in the
  record, not a month without bombing. It is neither a training target nor scored, and enters
  the lag features as zeros.

The test years include the end of the US air war in 1973. No feature can anticipate that, so
the comparison with the simple rules matters more than the absolute error.

**Results on the full file** ([`reports/panel.md`](../reports/panel.md)). The panels hold
3,539,202 records with valid coordinates (941 duplicate copies dropped) in 665 PRIO-GRID
cells and 907 H3 cells over 116 months.

* **Hotspots.** Activity was extremely concentrated. In Rolling Thunder, 144 hot cells
  (25% of the active cells, one connected region from the Red River delta to the south)
  held 94% of the records; after the 1968 bombing halt, 143 hot cells held 96%. That phase
  also has 90 *cold* cells, along the Chinese border and over the Gulf of Tonkin, where the
  record is nearly empty while the rest of the theatre stays active. From 1972 the hot area
  breaks up into as many as four separate regions, from North Vietnam and northern Laos to
  the area around Saigon.
* **Two zonings.** Moran's I is high in every phase on both grids (0.63–0.86 on PRIO-GRID,
  0.67–0.89 on H3), always positive and never more than 0.05 apart. The clustering is not
  an artefact of where the cell edges fall. Monthly Moran's I collapses only once, in
  November 1967 (0.31), the recording gap that section 6 also found.
* **Against topology.** The two families agree on how *concentrated* a month was, not on
  how many separate areas were bombed:
  * the direct pair, Gi\* hot regions against H0 clusters surviving at 25 km, is
    uncorrelated (Spearman −0.06, partial 0.01);
  * Moran's I tracks H0 entropy (0.75, partial 0.58) and H1 total persistence (0.70,
    partial 0.49);
  * the number of hot cells tracks H1 total persistence (0.86, partial 0.83).

  Gi\* counts areas that stand out at 55 km. H0 counts gaps between individual targets at
  25 km, so a single hot region can hold dozens of H0 clusters.
* **Forecast.** Records with valid coordinates end in October 1973, apart from 122 records
  in 1975. The 17 empty months in between are excluded, so 24 test months are scored, almost
  all in 1972–73.

  | method | MAE | Poisson deviance | Spearman | precision@20 |
  | --- | ---: | ---: | ---: | ---: |
  | LightGBM (Poisson) | 22.7 | **33.6** | 0.59 | 0.57 |
  | persistence (last month) | **18.7** | 57.7 | **0.76** | **0.58** |
  | seasonal (same month last year) | 46.8 | 297.9 | 0.53 | 0.21 |
  | cell mean (training years) | 62.8 | 124.0 | 0.49 | 0.30 |

  LightGBM does not beat persistence. Its MAE is 21% worse, its rank correlation lower, and
  it finds the busiest cells equally often. Its Poisson deviance is lower, because
  persistence predicts zero for every cell that resumes activity. The model leans on the
  3-month mean (51% of the gain), which lags behind the fall in activity in 1973. As with the
  TDA forecast of section 6, last month is the best single guess of next month in this
  record.

The panels are historical descriptions of a record with known errors. They are not a map of
where ordnance lies today and must not be used for UXO clearance or any other safety or
targeting decision.

## 12. Synthetic missions (two tables)

The generator of section 8 treats every record on its own. A sortie that dropped bombs on
four targets is four unrelated rows to it, so nothing ties their weapons, targets or
coordinates together. `thor synth-missions` keeps that structure with a two-table MOSTLY AI
generator, still in local mode.

**What a mission is.** A mission is one value of (`MSNDATE`, `MISSIONID`, `AIRCRAFT_ROOT`).
`MISSIONID` alone repeats across days and units. On the full file
this key gives 2,196,982 missions with 4,654,268 records:

* half the missions (51.5%) have more than one record, and they hold 77% of the records;
* the median mission has 2 records, the 99th percentile 9 and the largest 47;
* the service, take-off base, mission function, target country and time of day are almost
  always the same within a mission (96–100% of multi-record missions);
* target types (71%) and weapons (26–34%) vary within a mission.

**Two tables.**

* **Missions** (parent, primary key `mission_id`): the date as year, month and day, the key
  columns that are categories rather than identifiers (`AIRCRAFT_ROOT`), and every modelled
  column that is the same for all records of at least 95% of the multi-record missions,
  measured on the data.
* **Records** (child, foreign key `mission_id` used as context): the other modelled columns
  and the target coordinates. The generator learns how many records a mission has and how
  they vary within it.

Missions with more than 40 records (8 missions, 355 records) are left out; 30,000 of the others
are drawn at random and split 80/20 by mission, so no mission is split between training and
holdout.

**Evaluation.** Real holdout missions are compared with the synthetic missions and with a
*shuffled* baseline: the holdout records dealt out at random to missions of the same sizes.
The shuffled set has the right marginals and no mission structure, which is what a
record-by-record generator amounts to. The stage reports:

* the distribution of records per mission (TVD between real and synthetic);
* coherence: the share of multi-record missions whose records agree on a column;
* the spatial spread: the median, over missions, of the largest distance from a target to
  the mission's centroid;
* the share of missions whose records share one target coordinate;
* the mostlyai-qa report with the missions as context.

**Results on the full file** ([`reports/missions.md`](../reports/missions.md)). The
generator learned from 24,000 training missions (50,573 records), with training capped at
15 minutes per table, and generated 24,000 missions with 50,433 records:

| measure | real (holdout) | synthetic | shuffled |
| --- | ---: | ---: | ---: |
| records per mission: mean / single-record share | 2.10 / 48.7% | 2.10 / 49.7% | 2.10 / 48.7% |
| records agree on the target type | 71.8% | 42.2% | 11.2% |
| records agree on the weapon class | 34.4% | 34.7% | 20.7% |
| records agree on the weapon type | 26.4% | 18.7% | 18.5% |
| records share one target coordinate | 69.4% | 7.4% | 3.5% |
| median target spread | 0 km | 89 km | 303 km |

* **Sizes.** The number of records per mission is reproduced (TVD 0.021).
* **Coherence.** Coherence is learned in part. Weapon classes agree as often as in real
  missions, and target types do about halfway between real and shuffled. Weapon types
  within a mission are no more consistent than in the shuffled baseline.
* **Coordinates.** This is the clearest gap. Most real missions give all their records one
  target coordinate. The generator draws a coordinate for each record, and they lie a
  median of 89 km apart within a mission: much tighter than random (303 km), but not one
  target. A synthetic mission is a plausible *set* of strikes in one area, not a sortie
  against one target.
* **mostlyai-qa.** Overall accuracy is 0.907 (univariate 0.966, bivariate 0.918, coherence
  0.888). The discriminator tells synthetic from training records with an AUC of 0.794
  (0.522 for holdout against training), and the DCR share of 0.526 shows no copying.

Two changes would likely help: a mission-level target coordinate with a per-record offset,
and longer training than the laptop cap allows. The two-table generator is a separate
output. `thor fill` still uses the single-table generator of section 8.

## 13. Web map and data documentation

**Static web map.** `thor site` builds `reports/site/`: one PMTiles archive and one HTML
page, with no tile server.

* **Hexagons.** Records with valid coordinates, without the `thor_faq` duplicate copies, are
  counted per H3 hexagon at the finest resolution and summed into the coarser ones
  (`cell_to_parent`), so every zoom shows the same total.
* **One resolution per zoom.** Zooms 3–4 draw resolution 3, 5–6 resolution 4, 7 resolution 5
  and 8 resolution 6 (`site.zoom_resolutions`). The page over-zooms beyond 8.
* **Tiles.** Each hexagon is written into every Mapbox vector tile its bounding box touches
  (Web Mercator, 4,096 units per tile) and carries its H3 index, area, total records and tonnage, and the
  records of each campaign phase. The gzipped tiles are written into one PMTiles v3 archive
  with the `pmtiles` writer.
* **Page.** MapLibre GL and the PMTiles protocol, loaded from unpkg, draw the hexagons as
  records per 100 km² on a stepped single-hue scale. A selector switches between all years
  and the campaign phases, and hovering shows the cell's numbers.

Any static host that honours HTTP range requests can serve the two files. Browsers refuse
range requests on `file://`, so `thor site --serve` starts a small range-capable server on
127.0.0.1.

On the full data the map counts 3,539,202 records (941 duplicate copies dropped) in 202
resolution-3, 905 resolution-4, 4,184 resolution-5 and 19,594 resolution-6 hexagons. The
archive holds 223 tiles in 0.8 MB. The legend cuts the densities of the finest resolution at
fixed quantiles (25, 50, 75, 90, 97 and 99.5%), rounded to two significant digits: 9.9, 46,
250, 1,000, 3,300 and 9,200 records per 100 km². Every phase is drawn with the same classes,
so phases compare directly: Linebacker II, eleven days long, stays in the lightest classes.
The page was checked in a headless browser: the hexagons draw at every zoom, the phase
selector filters them, and hovering shows the cell's numbers.

**Data documentation.** `thor card` writes three documents from the filled store and the
stage summaries, so that no number in them is typed by hand:

* [`docs/datasheet.md`](datasheet.md): a *Datasheet for Datasets* (Gebru et al., 2021):
  motivation, composition, collection, preprocessing, uses, distribution and maintenance;
* [`docs/dataset_card.md`](dataset_card.md): a Hugging Face dataset card. To publish the
  data, copy it as `README.md` next to the Parquet files;
* [`docs/croissant.json`](croissant.json): MLCommons Croissant metadata with the
  Responsible-AI fields (limitations, biases, intended uses, imputation protocol), built and
  validated with `mlcroissant`. The copy in `data/processed/` resolves its relative paths,
  and the test suite reads records back through it.

The column list comes from the Parquet schema.

**Licence.** The derived data (cleaning, derived columns, quality flags, synthetic rows and
documentation) are released under CC BY 4.0 (`card.license`). The THOR records are a US
Government work (17 U.S.C. § 105) and stay in the public domain in the United States; the
licence adds no restriction to them, and the documents say so. The code is MIT-licensed.

**Release.** `thor release` publishes only the filled store: no PRIO-GRID, H3, map or
boundary data. It repacks the 124 monthly files into one Parquet file per year (11 files,
286 MB) with `year` and `month` stored as columns, so the Hugging Face viewer, `datasets` and
`pl.scan_parquet("hf://...")` read them without Hive partitioning. It writes the dataset card
(`README.md`), the datasheet and the Croissant file for that layout, then checks the folder
before anything is uploaded: the row counts of every subset (original, `impute`,
`temporal_gap`, `rebalance`) must match the store, `year` and `month` must agree with the
mission date on every row, no document may contain a local path, and the card's licence must
be the configured one. `--push` creates the repository private, unless `--public` is given;
an existing repository keeps its visibility, and an upload into a public one needs
`--public`.

## 14. Reproducibility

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

## 15. Deviations from the brief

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
| SDMetrics as published | its pin `pandas<3` overridden to `pandas>=3` (`[tool.uv] override-dependencies`) | the rest of the stack is on pandas 3. The quality, diagnostic and privacy metrics run under pandas 3.1.2 (tested); `NewRowSynthesis` builds a query string that leaves pandas-3 `str` values unquoted, so text columns are handed to SDMetrics as `object` |
| SDMetrics privacy metrics on the evaluation samples | 2,000 synthetic rows against 5,000 real and 5,000 holdout rows (`evaluate.sdmetrics.privacy_rows`, `privacy_reference_rows`) | DCR and new-row synthesis compare every synthetic row with every real row; on the 20,000-row samples a single metric ran for about 15 minutes |
| SDMetrics quality report as published | categorical x numerical pair trends also scored with the real data's bin edges for both tables; both scores reported | the report bins each table on its own, so a few out-of-theatre synthetic coordinates shift every bin (see [10](#10-evaluation)) |
| esda Gi\* permutation p-values (`p_sim`, or `alternative="two-sided"`) | two-sided p-values computed from esda's kept simulations (`keep_simulations=True`), ties counted on both sides, then `esda.fdr`; 9,999 permutations | the folded p-value counts ties on one side only, so in sparse phases cells of zeros among zeros came out as significant cold spots; the two-sided option gave p = 0.007 at z = 11.5, too coarse for a false-discovery cut over ~650 cells (see [11](#11-panels-hotspots-and-a-forecast-benchmark)) |
| Splink trained without labels (EM for m and u) | a fuzzy THOR-FAQ rule: m set in the config, u by an EM step that keeps m and the prior fixed (written in NumPy, then Splink scores) | unsupervised EM learns "same mission", not "duplicate" (see [3](#3-data-quality)); Splink's own EM with fixed m sets u to 0 for a level seen only among duplicates and stops, so the u step adds 0.5 to every level count |
| country borders bundled | Natural Earth 1:50m downloaded once to `data/external/` (skipped when offline) | public-domain data kept out of the repository |
| vector tiles built with tippecanoe, served as `.pmtiles` | hexagons encoded in Python (`mapbox-vector-tile`) and archived with the `pmtiles` writer | tippecanoe has no native Windows build. Hexagon polygons need no simplification or feature dropping, so a direct encoder gives the same tiles (223 tiles in about a minute) |
| Croissant metadata validated and read with `mlcroissant` | validated with `mlcroissant` 1.1.1; on Windows the test that reads records back through it normalises the paths its file filter sees | mlcroissant 1.1.1 matches FileSet globs against Windows paths (backslashes and a leading separator), so no local file matches there. The metadata is unchanged; the patch lives in the test only |
