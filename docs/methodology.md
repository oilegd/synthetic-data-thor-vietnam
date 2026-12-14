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
(country cells only when the median is ≥ 500). The median is taken twice: the months flagged
in the first pass, and the months before the record starts, would pull their neighbours'
expected volume down, so the second pass leaves them out. Two known *real* declines are listed
in `ingest.gaps.ignore` so that they are reported but never filled: the 37-day bombing pause
over North Vietnam (24 Dec 1965 – 31 Jan 1966) and everything after the fall of Saigon.

Every flagged cell gets a `cause` in `temporal_gaps.csv`:

| cause | meaning | filled by `thor fill` |
| --- | --- | --- |
| `out_of_coverage` | the whole month lies before `ingest.gaps.coverage_start` (1965-10-01) | no |
| `documented_loss` | the month is listed in `ingest.gaps.documented` | yes |
| `statistical` | far below the neighbouring months, no known reason | yes |

Both dates come from the archive that holds the source files. NARA's Reference Information
Paper 90 (part III) says of the Combat Air Activities File that its records "describe air
missions that flew between October 1965 and December 1970", and that "no known data exists
for November 1967". Flagged on the full file: 1965-07/08/09 (out of coverage: one or two
records each), 1967-11 (documented loss: 587 records), 1969-03 (statistical), and 14 month x
country cells, eight of them outside those months. A `statistical` flag is a signal of
probable under-recording, not a historical finding.

## 3. Data quality

`thor quality` runs about 100 checks on the processed store, grouped by the usual data-quality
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
partitioned store, so the 4.67 million rows are never loaded at once. The run takes under a
minute on the full file.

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
* *Coordinate precision.* `TGTORIGCOORDSFORMAT` names the format each coordinate was recorded
  in, and Table 1 of the THOR draft data dictionary (2016) gives the best accuracy each
  format allows: 1,868 m for degrees and minutes, 31 m for degrees, minutes and seconds,
  112 m and 11 m for three and four decimals of a degree, and 1 km, 100 m and 10 m for grid
  references of four, six and eight digits. The check counts the coordinates that do not use
  their format in full: both parts end in zeros (`174000N1054600E`, `49PCN09006700`), so the
  coordinate was written one step coarser. That happens by accident in 1 of 100 coordinates
  (1 of 3,600 for minutes or seconds), and the table sets the observed share next to it.
* *Load weights.* The recorded load weight (`WEAPONSLOADEDWEIGHT`) is set against the number
  of weapons times their unit weight, per source system (`quality.weights`). A weight
  recorded ten times too large leaves three traces, and each is a check: every figure of a
  system ends in zero; the median ratio of the recorded weight to count × unit weight is
  near 10, not 1; and heavy bombers carry more per aircraft than they can lift (over 50
  short tons, tested once on the recorded weight and once on count × unit weight). An added
  zero is the error behind the revision of the Cambodia tonnage from about 2.7 million to
  about 500,000 tons (Kiernan & Owen, 2015).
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
* *Accuracy.* Three kinds of published figures are compared with the data, all listed in
  [`config/references.yaml`](../config/references.yaml) with their source and a `verified`
  flag (whether this project read the source itself or took the figure from a secondary
  account):
  * **tonnage** per target country, against the tonnage proxy summed over the years the
    published total covers and no others;
  * **record counts** that other studies report for the same file: the number of rows, the
    filtering sequence of Yamada & Yamada (2021), and the records with coordinates per
    target country. Each count is a SQL condition on the processed columns. A condition on
    a column this layout lacks is reported as skipped, and a count outside its tolerance is
    reported as `info`, never as a warning: the condition is this project's reading of how
    the number was counted, so a difference is a prompt to look;
  * the reported **coverage gaps**.

  Two kinds of outside files are compared with the data when they are present
  (`scripts/fetch_data.py` fetches them; without them the checks report "skipped"):
  * the **THOR glossaries** of weapons and aircraft. Codes are compared on their letters and
    digits only, because the aircraft glossary writes `F-4` where the records write `F4`;
    the share spelled exactly as in the glossary is reported next to it. The files are read
    as published: lines end with a bare carriage return and a few bytes are Windows-1252,
    which a plain CSV reader takes for one endless line. Where a glossary states how many
    records carry a code, that count is compared with the count here (an entry listed twice
    counts once, two spellings of one code add up); where it states a weapon class, the
    derived class is compared with it through `quality.glossary_classes`;
  * **another copy of the Cambodia strikes**: Open Development Cambodia's list of 115,273
    struck sites (CC BY 3.0 IGO). Its metadata gives the lineage: the bombing database the
    US Embassy handed to the Cambodian government for ordnance clearance, prepared as a
    geodatabase at Yale. It descends from the same wartime records by another route, so it
    tests this copy's dates, coordinates and target countries, not the events. A site is
    *found* when a record of the same day lies within 1 km (a k-d tree over day and
    position; distances are great-circle). Three numbers are reported: the share of sites
    found (a warning below 95%), the share of those with a record in reach whose target
    country is Cambodia, and, in the other direction, the share of the records with Cambodia
    as target country that have a site in reach. The check needs the full file and is
    skipped on a sample.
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
* published totals at known ratios, and a total whose years cover only part of the data;
* published counts that match, differ, or name a column the data lack;
* a source system whose load weights are ten times count × unit weight, and bombers with
  250 tons each;
* glossaries written as the public files are (bare carriage returns, a Windows-1252 byte,
  hyphenated aircraft roots), with one count doubled, one weapon in the wrong class, one
  aircraft left out and one listed twice;
* coordinates written to the minute in a format that holds seconds;
* a sites file built from the fixture's own Cambodia records and moved 111 m north, which
  must be found, with 15 of its strikes relabelled to another country; and the same file a
  day late or three km off, which must not.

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
| published totals | tonnage proxy / published total, within the years each total covers: Laos 0.95, Cambodia 0.72. Both reported gaps (before October 1965, November 1967) are visible in the data |
| published counts | 4,670,420 rows, four more than the 4,670,416 Yamada & Yamada (2021) start from. Records with coordinates per target country are 1.5–4.4% above the counts in D. Farrell's public analysis of the same records (South Vietnam 1,658,623 vs 1,620,422; Laos 1,087,017 vs 1,041,519; North Vietnam 607,482 vs 581,897; Cambodia 147,097 vs 144,944). The paper's kinetic and non-kinetic counts need a column that only the 47-column layout has, and are skipped on this file |
| coordinate precision | 29% of the 3,540,261 coordinates with a format are written one step coarser than it allows. 94% of the 723,528 eight-digit grid references end in a zero in both parts, so they hold six digits: 100 m, not 10 m. 13% of the 1,517,864 degree-minute-second coordinates are given to the minute (1.9 km, not 31 m), against 0.03% by chance, and 18% of the six-digit grid references to the kilometre. The format is the best case, not the accuracy |
| glossaries | every weapon type is in the weapons glossary, and its record counts match this copy for all 291 types (288 to the row; 2,266,617 records here, 2,266,618 there). The aircraft glossary lists 98.9% of the records' aircraft once hyphens are ignored (0.2% as written); the rest are 85 variants such as `RB57`, `RA5` and `EC130`. Its counts match for 102 of 103 aircraft; the F-8 is listed twice there with twice the count here (149,954 vs 74,977). Its class column disagrees with the derived class for 16% of records: four guns (M-39, M-61, MK-11/MK-12, M-3; 309,068 records) and the MK-24 flare are filed under "bomb" |
| Cambodia sites file | 115,266 of its 115,273 sites (99.99%) have a record here on the same day within 1 km, at a median of 105 m. The offset depends on the format of the record's coordinate, which suggests that the two preparations convert coordinates differently: within a metre for 86% of the sites whose record holds an eight-digit grid reference, a median of 107 m (middle half 96 to 119 m, nearly all of it in latitude) for degrees, minutes and seconds (84% of the sites), and a steady 326 m in longitude for six-digit grid references. At 22% of the sites no record in reach has Cambodia as target country (South Vietnam at 19,344 sites, Laos at 8,427, none at 6,035). In the other direction, 85% of the 147,097 records with Cambodia as target country and a coordinate are in the file (74% of 1970's, 97% of 1973's). The file lists strikes with their ordnance: photo and infra-red reconnaissance flights are not in it |
| load weights | only SEADAB records a load weight (709,382 rows). All but 8 end in zero; the median ratio to count × unit weight is 10.6 (P10 8.8, P90 12.6); and 85% of its B-52 rows carry more than 50 tons per aircraft (median 98 tons), against 0.03% (median 10.8 tons) from count × unit weight. The recorded load weights are ten times too large, the error behind the Cambodia revision. No result here uses that column: the tonnage proxy is count × unit weight |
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
* **Split:** train ≤ 1970, validate 1971 (early stopping, Optuna and the choice of class
  weights), test ≥ 1972. A random 80/20 split is reported as an optimistic baseline.
* **Features:** date parts, aircraft, service, target country and type, period of day,
  coordinates, and three added in 1.1.0: the number of weapons delivered, the mission
  function and the source system. One extra fit without the three (`ml.ablation_features`)
  shows what they add.
* **Model:** LightGBM with native categorical features. Each categorical keeps at most 254
  levels; rare and unseen levels map to `__OTHER__`. Coordinates of rows with
  `is_valid_coord = false` are masked to missing rather than trusted; other numbers are
  left as they are.
* **Search:** Optuna (TPE) runs at most 30 trials, time-boxed to 15 min. Because the box is
  wall-clock time, the result depends on the machine. It is therefore stored
  (`reports/tables/ml_best_params.json`, with the trials next to it) and used again as long
  as the target, features, classes, split, row counts and seed are the same
  (`ml.optuna.reuse`).
* **Class weights:** every record is weighted by (n / (k · n_class))^p, with p = 0 (`none`),
  0.5 (`sqrt`) and 1 (`balanced`). Each weighting is fitted with early stopping, and the one
  with the best macro-F1 on the validation year is used. The table of all three is in the
  report, because weights trade accuracy for macro-F1.
* **Final fit:** the chosen weighting is refit on the training and validation years together
  with the number of trees early stopping chose, so the model that is scored has seen 1971.
  The random-split baseline is built the same way.
* **Metrics:** macro-F1 (headline), balanced accuracy and accuracy, a confusion matrix, and
  SHAP from `TreeExplainer` on 5,000 test rows. LightGBM's own `pred_contrib` is the fallback.
* **Results:** test macro-F1 is 0.409 on the time split (balanced accuracy 0.404) vs 0.614 on
  the random split. The gap is the cost of distribution shift: new aircraft, weapons and
  theatres after 1971. The time-based number is the honest one.

| what changed (one step per row) | validation macro-F1 | test macro-F1 | test accuracy |
| --- | ---: | ---: | ---: |
| without the three added features, trained on ≤ 1970 | 0.316 | 0.262 | 0.766 |
| with them, no class weights | **0.440** | 0.353 | 0.790 |
| with them, `sqrt` weights | 0.422 | 0.360 | 0.785 |
| with them, `balanced` weights | 0.384 | 0.339 | 0.730 |
| the scored model: no weights, fitted again on ≤ 1971 | – | **0.409** | 0.826 |

The first row is close to the 0.267 of dataset 1.0.0, so the gain comes from two steps: the
added features (+0.09) and the refit that includes 1971 (+0.06). Class weights were chosen
on the validation year, where no weighting wins; on the test years `sqrt` would have been
0.007 better, which the validation year could not know. The search completed 22 trials in
its 15 minutes.

**The time split is nearly a split by source system.** The records were merged from several
reporting systems that replaced each other, so "later years" also means "another system".
In the sample, SEADAB holds 5% of the rows up to 1970, 93% of 1971 and 90% of the test
years; the two CACTA files hold 93% of the rows up to 1970 and none afterwards. The
time-split score therefore measures transfer to another reporting system as much as to
another period, which is the situation `thor fill` is in when it imputes SEADAB records. It
is also why the refit helps: 1971 is the only training year recorded in the system of the
test years.

The fitted model, feature spec, class weights and tuned parameters are saved with joblib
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

**Licence:** giotto-ph and giotto-tda are **AGPLv3** and both are required: there is no
fallback backend. Because giotto-tda's scikit-learn pin is overridden (see "Deviations from
the brief"), the tests compare its persistence entropy and Wasserstein amplitude with plain
numpy implementations of the same definitions (they match within 1e-6).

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

**Training data.** A proportional stratified sample of 200,000 records, split at random into
training rows (80%) and holdout rows (20%). The holdout is the reference for the QA report
and the test set for TSTR. Four fully recorded months (`synth.holdout_months`: September of
1966, 1968, 1970 and 1972) are left out of the sample altogether, so the generator never sees
a record of them; section 10 fills them as if they were gaps.

**Column design:**

* The date is modelled as three categoricals (`year`, `month`, `day`). Any (year, month) can
  then be seeded during gap filling, even one that is absent from the training sample.
  Generated days are clipped to the month length.
* Coordinates are one `LATLON` column with MOSTLY AI's `TABULAR_LAT_LONG` encoding, null when
  `is_valid_coord` is false.
* `campaign_phase`, country, target type, aircraft, service, source system (`SOURCERECORD`),
  weapon type, period of day and mission function are categoricals; `NUMWEAPONSDELIVERED` is
  numeric.
* **Weapon class and unit weight are not generated.** In the real data every weapon type has
  exactly one class and one unit weight, so the generator learns the type only and the other
  two are looked up from the real records (`synth.derived_columns`, the table is written next
  to the generator). A synthetic row can then never pair a type with the class or weight of
  another type. The weight keeps the tonnage proxy computable for synthetic rows.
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

**What the 20-minute cap costs.** `config/long.yaml` trains `MOSTLY_AI/Medium` with a
240-minute cap in its own directories. The sample, the seed, the holdout rows and the
held-out months are those of the default profile, and TSTR uses the same classifier
parameters (the stored search result is copied to the long profile), so TRTR is the same
number in both runs. `scripts/compare_generators.py` reads the two summaries:

| | default | long |
| --- | ---: | ---: |
| model | Small | Medium |
| training | 22 min, 11 epochs, ended by the cap | 208 min, 78 epochs, stopped by itself |
| QA accuracy, overall (ceiling 98.7%) | 92.4% | 94.9% |
| QA accuracy, one / two / three columns | 96.1% / 92.7% / 88.6% | 97.3% / 95.0% / 92.3% |
| discriminator AUC, training vs synthetic | 0.673 | 0.566 |
| TSTR macro-F1 (TRTR 0.539) | 0.369 | 0.427 |
| TSTR / TRTR | 0.68 | 0.79 |
| campaign phase consistent with the date | 97.1% | 99.1% |
| DCR share / exact matches with training rows | 0.512 / 0.1% | 0.515 / 0.1% |
| generating 159,997 rows | 73 s | 183 s |

The long run was not ended by its cap. The engine lowered the learning rate four times and
stopped at epoch 78, five epochs after its best validation loss (41.02 at epoch 73); the
loss had been flat since about epoch 65. This is what the Medium model reaches on this
sample, and more time would not move it. The gain is largest where the default generator
is weakest, in three-column accuracy and in the discriminator, and the two copying
indicators stay where they were.

Model size and training time changed together, so the scores cannot be divided between
them. The engine's validation loss gives a hint: after 20 minutes the Medium model stood at
42.29 (7 epochs) and the Small one at 43.44 (11 epochs), and the Medium model then fell to
41.02. Size helps from the first minutes, and time adds about as much again. A run of the
Small model with the long cap would settle it (`config/long.yaml` says how).

Only the `synth` stage ran on the long profile. The fill, the evaluation of section 10 and
the released files still use the default generator, so whether the better generator also
imputes better is not measured here.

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
| `impute_draws` | on an imputed copy: how many generations of the record the next two columns compare |
| `impute_agreement` | on an imputed copy: share of the other generations with the same imputed categorical values as the stored one |
| `impute_spread_km` | on an imputed copy with a generated coordinate: median distance from the stored coordinate to those of the other generations |

Synthetic rows get new `RECORD_ID`s above the real maximum.

**(a) Imputation.** Records matching each target's SQL filter (`fill.impute.targets`) are
sampled per partition (capped at 50,000 per target) and passed to the generator as seeds with
all their known values. Only the null values of the target columns are generated. A record
matching several targets gets **one** copy with all of those columns imputed. Defaults: a
missing weapon type (and with it class and weight) on records that delivered weapons, and
invalid coordinates on records with a known target country.

* **Several generations, one stored.** Each record is generated `fill.impute.draws` times
  (10). One draw is stored, so the imputed values keep the spread the generator learned; a
  column filled with the most frequent of the ten would be too uniform. The other draws are
  not thrown away: `impute_agreement` and `impute_spread_km` say, per record, how far they
  agree with the stored one. Section 10 checks on masked values that a higher agreement
  does go with a higher accuracy.
* **The coordinate must fall in the recorded country.** The stored draw is the first whose
  coordinate lies in the record's `TGTCOUNTRY`, by the test and tolerance of `thor quality`
  (rasterised boundaries widened by 10 km, the 17th parallel between North and South
  Vietnam). Draws that fail do not count towards the three columns above. A record with no
  such draw gets no imputed coordinate; if nothing else was missing it gets no copy. The
  share that passes at the first draw is reported, so the correction is visible. The check
  is skipped, and said so in the report, when the boundary file is not available.
* **A derived column follows its source.** Class and weight are replaced where the *type* is
  missing, whatever they hold themselves.

The last point repairs a defect of dataset version 1.0.0. Every record without a weapon type
carries a unit weight of 0, not a missing weight. The generator of 1.0.0 modelled the weight
as a column of its own and was given that 0 as a known value, so it imputed what a weight of
0 goes with: 80% of the imputed weapon copies were non-ordnance (passengers, sensors, leaflet
hours), against 13% non-ordnance among the real records that delivered weapons, and every
copy kept the weight 0. The masking test of 1.0.0 hid the weight together with the type and
so did not see it.

*On the full file.* 49,999 sampled records get a weapon type. 7% of them are imputed as
non-ordnance (13% of the real records that delivered weapons and have a class) and 50% as
general-purpose bombs (48%). The other nine generations agree with the stored one for 30%
of the draws on average: for most records the generator is far from sure of the type, and
`impute_agreement` says for which. Of 50,003 sampled records without a valid coordinate, the
first generation falls in the recorded country for 46%, and one of the ten for 92% (45,954
records). The other 4,049 get no coordinate. Most of them name Thailand as target country,
where about 4% of the records get one (the file has 2,574 located targets in Thailand to
learn from), or Cambodia (about three quarters get one). The generations of one record lie a
median of 277 km from the stored one: an imputed coordinate says which part of the country,
at best.

**(b) Temporal gaps.** A flagged month that lies before the record starts (`cause`
`out_of_coverage`, section 2) is reported and not filled: generating records there would
extend the record backwards, not repair it (`ingest.gaps.fill_out_of_coverage` overrides
this).

For each of the other flagged months:

1. The deficit (rolling median − observed) is allocated across target countries in
   proportion to each country's own shortfall that month.
2. Month x country cells flagged on their own are added.
3. Seeds fix year, month, the target country, and days spread evenly over the month. The
   generator produces everything else.

`fill_gap_summary.csv` compares observed, expected and generated volumes for every gap;
`fill.temporal.max_rows` caps the total (with a logged scale factor).

**(c) Rebalancing (optional).** Classes of `fill.rebalance.column` below 2% of labelled
records are topped up towards that share (capped at 20,000 rows). The class is derived from
the weapon type, so the seed is a type, drawn with the frequencies the real records of that
class have. These rows exist to test whether augmentation helps rare-class ML. They are **excluded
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
* every synthetic row is fully flagged;
* the three `impute_` columns are set on imputed copies and nowhere else;
* wherever a weapon type was generated, class and weight are the ones the real records give
  that type.

## 10. Evaluation

`thor evaluate` asks how much the other stages can be trusted. Its eight parts are
independent (a ninth is opt-in); each one is skipped, with the reason in the report, when its
input is missing.

**Imputation: a masking test.** Real holdout rows (the 20% `thor synth` kept away from the
generator) with a known value have that value hidden and imputed again. Each task hides the
columns `thor fill` imputes together; for example, the weapon class is hidden together with
the weapon type and weight, because the type alone gives the class away. Six methods fill
the gaps:

* **mode**: the most frequent value (median coordinates);
* **hot deck**: a random donor from the same year, month and aircraft, else the same month,
  else any row;
* **LightGBM**: one gradient-boosted model per column, a single pass in the MissForest style.
  A tenth of its training rows is set aside to choose the number of rounds;
* **MICE**: chained equations (`IterativeImputer`), for coordinates and other numbers only;
* **MOSTLY AI**: the generator used exactly as the fill uses it: ten generations per row with
  every other column given, the stored draw chosen by the fill's own rule (for coordinates
  the first draw inside the row's country);
* **MOSTLY AI, consensus**: the value most of the ten generations agree on; for coordinates
  the most central draw (the one with the smallest total distance to the others).

Accuracy and macro-F1 measure row-by-row recovery. The total variation distance (TVD)
between the imputed and the true value distribution measures whether the filled data keep
the right *shares*, which is what any statistic computed on the filled store depends on.
The two pull apart: the mode is often right but has the worst TVD, while a random donor has
a low TVD and poor accuracy. The consensus buys accuracy with the same loss of spread, which
is why the fill stores a single draw. Coordinates are scored by the great-circle error.

*Which rows are masked.* Rows masked at random (`random`) are missing *completely at
random*. The values `thor fill` imputes are missing because a source system did not record
them: 96% of the records without a weapon type that delivered weapons come from one system
(SEADAB), in 1970–73. For the two columns the fill imputes there is therefore a second
design, `structured`: the masked rows are drawn so that their mix of source system, year and
aircraft matches the records the fill really imputes (the fill target that lists the
column). The report gives the distance between the two mixes before and after, and the share
of those records that lie in a stratum with a known holdout value at all. The structured
scores are the ones to read for the fill. Even they rest on rows whose value *was*
recorded; what could not be recorded stays out of reach of any masking test.

*Does the per-record agreement mean anything?* On the masked rows the truth is known, so
the stored draw is scored within bands of `impute_agreement` (categorical columns) and
`impute_spread_km` (coordinates). If the accuracy rises with the agreement, and the error
with the spread, the two columns of the filled store can be used to keep the surer
imputations.

**Gap filling: a backtest.** The central claim of the fill is that a generated month
resembles the month that was lost. It is tested on months that are not lost. The four months
of `synth.holdout_months` are fully recorded, and the generator never saw a record of them
(section 8). Each is treated as a gap:

1. Its count is set to zero and the gap detector runs again. The rolling median of the
   neighbouring months is the volume the fill would aim for; it is compared with the real
   count, next to the mean of the month before and after.
2. The fill plans and seeds the month as it does a real gap (same code: year, month, evenly
   spread days, the expected country mix) and generates up to 20,000 records.
3. The generated records are compared with a random sample of the real month: the mean total
   variation distance over the generated columns (a missing value counts as a value), the
   correlation of record counts per 0.5° cell, the share of points in cells where the real
   month has records, the share of valid coordinates and the tonnage per record.

Two yardsticks use the same reference sample and the same sample size. **Adjacent months**:
real records drawn from the month before and after, the simplest fill there is. A generated
month that scores like it adds nothing over copying the neighbours. **Split half**: a
second, disjoint sample of the real month, which is the score a perfect fill would get at
this sample size. The months were chosen by a rule fixed before any result (September of
every second year). None is flagged as a gap month, but the Laos records of September 1966
are flagged as a month x country gap, so the "real" month is itself short there and the
comparison is a little unfair to the generator in that month. One respect in which real gaps
are harder cannot be tested: they were not lost at random.

**Conformal prediction sets.** The `thor ml` booster is calibrated with split conformal
prediction on labelled rows from 1971 on that it never saw (rows drawn by `thor ml` are
excluded). The score is LAC (one minus the probability of the true class); APS (cumulative
probabilities, larger but more adaptive sets) is reported next to it. The thresholds are
taken in three ways:

* **One for all classes**, calibrated on 1971 and tested on the later years (through
  MAPIE). The promise is coverage on average over rows.
* **One per class** (Mondrian conformal prediction): each class is calibrated on its own
  rows, so the promise holds for each class. A class with fewer than 50 calibration rows
  (`evaluate.conformal.min_class_rows`) keeps the common threshold, and the report lists
  which classes that is. MAPIE has no such option for a fitted classifier, so the thresholds
  are computed here: the ⌈(n + 1) · level⌉-th smallest calibration score. A test requires
  the common-threshold sets to equal MAPIE's.
* **Recalibrated monthly**: each test month is calibrated on the labelled rows of the 12
  months before it (`rolling_months`), with one threshold for all classes and with one per
  class. This is what could be done in use if the labels of a month arrive before the next
  is predicted.

**Contrast:** the same rows shuffled into two random halves. These meet the exchangeability
assumption the coverage guarantee rests on; the time split does not. The gap between the two
is the price of drift. Besides the coverage over all rows, the report gives the coverage of
the worst-covered class, which is the number a per-class promise is about.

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

**Baselines.** A fidelity score needs a floor. Two samplers that learn almost nothing are
scored with the measures used for the trained generator (TSTR, SDMetrics quality and privacy,
mostlyai-qa accuracy, the quality checks), on samples of the same size:

* **independent**: every column drawn on its own from the training rows. Each column has
  exactly the right distribution and no relation to any other.
* **hot deck**: year, month and country drawn together as they occur, every other column
  drawn on its own within that stratum.

What the generator scores above them is what it learned. A measure on which all three are
close does not tell a model from a shuffle.

**Sampling sensitivity (opt-in).** Every synthetic row is drawn at temperature 1.0 and top-p
1.0, the distribution the generator learned. `thor evaluate --only sampling` (with
`evaluate.sampling.enabled`) scores samples drawn at lower temperatures and top-p values with
the same measures. It is a sensitivity table, not tuning: a setting chosen for its score
there would be chosen on the data it is scored on.

**Conformance.** The validity and consistency checks of `thor quality` (section 3) run on
real training rows and on synthetic rows over their common columns. A check that is worse on
synthetic rows is a defect the generator invents; one that is better is a real defect it
smooths away. The tonnage proxy (weapons delivered x unit weight) is compared next to them:
tons per record, and the shares of records and of tonnage held by the aircraft and the
source systems that carry the most.

**Integrity.** The filled-store invariants of `thor fill` are checked again.

**Results on the full file** ([`reports/evaluation.md`](../reports/evaluation.md)).

*Imputation*, 5,000 masked holdout rows per task. The two values the fill imputes are scored
on the `structured` rows, the other two on random rows:

| hidden value | LightGBM | MOSTLY AI, the stored draw | MOSTLY AI, consensus of ten | best distribution (TVD) |
| --- | --- | --- | --- | --- |
| weapon class (with type and weight) | accuracy 0.739, TVD 0.051 | accuracy 0.518, TVD 0.026 | accuracy 0.612, TVD 0.094 | **MOSTLY AI** 0.026 |
| coordinates | median 126 km | median 162 km | median 123 km | – |
| target type | accuracy 0.492, TVD 0.160 | accuracy 0.284, TVD 0.084 | accuracy 0.387, TVD 0.197 | **MOSTLY AI** 0.084 |
| mission function | accuracy 0.740, TVD 0.077 | accuracy 0.564, TVD 0.049 | accuracy 0.659, TVD 0.078 | **MOSTLY AI** 0.049 |

The generator is never the most accurate imputer: LightGBM recovers 74% of the hidden weapon
classes, the stored draw 52%. The stored draw keeps the shares of the values best in all
three tasks. A discriminative model buys its accuracy by predicting the common classes too
often (LightGBM's TVD on target type is 0.160), and so does the consensus of the ten draws:
it recovers 61% of the weapon classes at a TVD of 0.094. That is why the fill stores one
draw and reports the agreement next to it. The generator's draws differ from run to run, so
its rows move by a few hundredths between runs.

For coordinates every method is far off: the median error on the structured rows is 126 km
for LightGBM, 162 km for the stored draw, 123 km for the most central of the ten draws and
250 km for the mode, and at most 10% of the imputed points fall within 25 km of the truth.
An imputed coordinate is a plausible draw for the region and period, not a location.

*The two designs.* Matching the masked rows to the records the fill imputes moves the scores
little for the weapon class (stored draw 0.546 on random rows, 0.518 on structured ones;
LightGBM 0.725 and 0.739). The match itself is partial: the distance between the two mixes
of source system, year and aircraft falls from 0.85 to 0.53 for the weapon class and from
0.73 to 0.62 for coordinates, and only 44% of the records with an invalid coordinate lie in
a stratum that has a holdout row with a known coordinate at all (99.5% for the weapon
class). The coordinate scores describe less than half of what the fill imputes.

*Per-record agreement.* It carries information. On the structured rows the stored weapon
class is right for 30% of the records whose draws agree least (agreement under 0.2, 39% of
the rows) and for 92% of those whose draws agree most (0.8 and more, 11% of the rows),
rising in every band between. For coordinates the median error is 63 km where the other
draws lie a median of 10–50 km from the stored one (6% of the rows) and 264 km where they
lie 150 km or more away (55%). `impute_agreement` and `impute_spread_km` can therefore be
used to keep the surer imputations, and they say that most imputations are not sure.

*Gap backtest.* The number of records the fill would aim for, against the real count:

| hidden month | real records | the fill's target | error | mean of the two neighbours | error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1966-09 | 39,372 | 37,999 | −3.5% | 38,026 | −3.4% |
| 1968-09 | 102,244 | 51,672 | −49.5% | 61,098 | −40.2% |
| 1970-09 | 51,312 | 56,474 | +10.1% | 50,810 | −1.0% |
| 1972-09 | 48,946 | 49,070 | +0.3% | 53,666 | +9.6% |

Three of the four months are met within about 10%. September 1968 has twice the records of
the months around it, and no rule that looks at the neighbours can know that: the fill would
have restored half of it. A filled month has the volume of an ordinary month, not
necessarily of the month that was lost.

The content of the generated records, as the mean over the four months (up to 20,000
records per sample):

| sample | column TVD | cell correlation | points in the real month's cells | tons per record |
| --- | ---: | ---: | ---: | ---: |
| generated by the fill | 0.127 | 0.845 | 96.5% | 0.68 |
| real records of the two adjacent months | 0.070 | 0.944 | 99.3% | 1.30 |
| a second sample of the real month | 0.010 | 0.997 | 99.8% | 1.22 |

The generated month is further from the real one than the neighbouring months are, in the
column distributions and on the map. Only in September 1968, the month its neighbours
resemble least, do the two score alike (TVD 0.136 and 0.137). The generator is furthest off
on the weapon type (0.20), the mission function (0.19) and the weapon class (0.17), and its
records carry 0.6–0.8 tons each in every month, where the real months carry 1.0–1.7 (see
*Tonnage* below).

The claim this test was built for is therefore not supported: where the months on both
sides of a gap are recorded, real records drawn from them describe the lost month better
than generated ones (clearly in three of the four months, on the map in all four). The two
whole months the fill restores, 1967-11 and 1969-03, have such neighbours. The generated
rows are new records, not copies with another month's dates, and they give a plausible
monthly total and map. They should not be read as evidence of what was flown in those
months.

*Conformal sets.* Calibrated on 68,572 rows of 1971 and tested on 131,425 rows of 1972–75,
at 90% confidence with the LAC score:

| thresholds | calibrated on | coverage | worst-covered class | mean set size |
| --- | --- | ---: | ---: | ---: |
| one for all classes | 1971 | 87.1% | 0.4% | 1.13 |
| one per class | 1971 | 81.2% | 0.9% | 1.62 |
| one for all classes | the 12 months before each test month | 89.2% | 0.4% | 1.25 |
| one per class | the 12 months before each test month | 86.7% | 72.5% | 1.98 |
| one for all classes | shuffled rows | 90.1% | 0.7% | 1.23 |
| one per class | shuffled rows | 90.1% | 89.8% | 2.23 |

* **One threshold.** The average nearly survives the drift (87.1% against 90.1% on shuffled
  rows), but it hides two failures. By year, coverage is 83.8% in 1972 and 95.8% in 1974. By
  class, general-purpose bombs (92.2%) and non-ordnance (98.0%) are covered almost always,
  and guided bombs (0.4%), mines (0.9%) and other bombs (2.3%) almost never. APS sets are
  larger (1.69 classes, coverage 95.2%) and lift cluster munitions from 30.2% to 75.8% and
  incendiaries from 57.3% to 84.2%, but not the rarest classes (guided bombs 0.8%).
* **One threshold per class** keeps its promise where its assumption holds: on shuffled rows
  every class is covered at 89.8% or more, with sets almost twice as large. Calibrated on
  1971 and applied to the later years it does not. Guided bombs rise from 0.4% to 94.3%, but
  missiles fall from 86.0% to 66.8%, other bombs reach only 49.7%, and the coverage over all
  rows drops to 81.2%. Mines stay at 0.9%: 1971 has fewer than 50 labelled mine rows, so the
  class keeps the common threshold.
* **Recalibrated monthly**, the per-class thresholds cover every class at 72.5% or more and
  86.7% of all rows, with two classes per set on average. Only guided bombs (93.6%) and guns
  (91.5%) reach the 90% they were set for.

No variant gives 90% for every class in 1972–75. Per-class calibration repairs the rare
classes only as far as the calibration rows resemble the rows to come, and thresholds
learned on 1971 do not carry over to 1972. The set sizes say what the repair costs: sets
that cover the rare classes name two of the ten classes on average, not one.

*Spatial cross-validation.* Holding out whole 1° blocks lowers macro-F1 from 0.550 ± 0.019
(random folds) to 0.494 ± 0.019, a 10% drop, while accuracy hardly moves (0.717 vs 0.706).
The rare classes are spatially clustered, so part of their score under random folds is
memorised geography.

*SDMetrics.*

* **Quality.** The quality score is 0.894 as reported (column shapes 0.945, pair trends
  0.842) and 0.918 with shared bins (pair trends 0.892), and the diagnostic score is 1.000.
  The reported pair trend of aircraft against latitude (0.56) is an artefact: SDMetrics bins
  each table on its own, and synthetic coordinates outside the theatre stretch the synthetic
  bins. With the real bin edges for both tables the same pair scores 0.86, and a test pins
  the effect. The worst single column is the weapon type (0.833).
* **Privacy.** Overfitting protection is 0.990: synthetic rows are hardly closer to the
  training rows than to the holdout. The two DCR scores are computed on a random subsample
  of the rows and move in the second decimal from run to run (1.000 in the run before this
  one). New-row synthesis is 1.000. The DCR baseline protection of 0.334
  says that synthetic rows sit much closer to real rows than random data would, as expected
  for a distribution this concentrated. Year, month and aircraft reveal the target country
  about as well from synthetic as from real data (disclosure protection 0.588).

*Baselines.* 50,000 rows from each sampler, through the same functions:

| sampler | TSTR / TRTR | SDMetrics quality | pair trends | mostlyai-qa accuracy | targets outside their country |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOSTLY AI generator | 0.73 | 0.917 | 0.890 | 0.923 | 12.6% |
| hot deck (year, month, country) | 0.28 | 0.947 | 0.908 | 0.943 | 3.1% |
| independent columns | 0.12 | 0.846 | 0.706 | 0.841 | 58.0% |

The two fidelity scores do not tell a model from a shuffle. A sampler that knows only when
and where scores higher on both than the trained generator, and because it draws real
coordinates within the right country it leaves as few targets outside as the real rows do.
What the generator learned shows in the one measure that needs the relations between the
other columns: a classifier trained on its rows reaches 73% of the macro-F1 of one trained
on real rows, against 28% and 12% (with these 50,000 rows; 68% with the whole synthetic
sample in `thor synth`). The fidelity scores are a check on the marginals; the
claim that the synthetic rows carry the structure of the real ones rests on TSTR. New-row
synthesis is 1.000 for all three.

*Conformance.* One check is worse on synthetic rows (share higher by more than half a
percentage point): **country vs coordinates.** 12.8% of synthetic points lie outside the
recorded target country (3.0% of real ones). The fill tests every imputed coordinate
against the country and draws again (section 9); the `temporal_gap` and `rebalance` rows of
the filled store are generated whole and are not tested.

The weapon glossary checks, which found a contradicting weight or class in 2% of the
synthetic rows of dataset 1.0.0, now find none, because both are looked up from the type
(section 8). The generator also smooths away the real coordinate-precision defect (0.7% of
real coordinates are truncated, none of the synthetic ones).

*Tonnage.* A synthetic record carries 0.80 short tons of the tonnage proxy, a real one 1.32
(61%). Nearly all of the shortfall is one aircraft:

| records | share of records: real | synthetic | tons per record: real | synthetic | share of tonnage: real | synthetic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 100% | 100% | 1.32 | 0.80 | 100% | 100% |
| B-52 | 2.1% | 1.7% | 33.9 | 8.1 | 54% | 17% |
| F-4 | 20.5% | 24.7% | 1.02 | 1.05 | 16% | 32% |
| from SACCOACT | 1.8% | 0.6% | 33.2 | 15.1 | 45% | 12% |
| from SEADAB | 40.5% | 42.3% | 0.48 | 0.49 | 15% | 26% |

One real record in fifty is a B-52 record, and those records hold over half of the tonnage.
The generator makes nearly as many of them and gives them a quarter of the load. In the
real rows about two thirds of the B-52 records come from SACCOACT, the Strategic Air Command
system, with a weapon type and a count on almost every row. The generator puts most of its
B-52 rows under SEADAB instead and leaves about three quarters of them without a weapon
type (a fifth of the real ones), and a record without a weapon type has no tonnage. For the
other aircraft with the most tonnage the tons per record are within 10% of the real value.

Every column involved scores well on its own (source system 0.982, aircraft 0.914 in the
SDMetrics table). The error is in how three columns go together on 2% of the rows, and no
fidelity score weighs rows by what they carry. It is the same shortfall the gap backtest
shows (0.68 against 1.22 tons per record), so tonnage must not be summed over `temporal_gap`
or `rebalance` rows.

*Integrity.* All eight invariants hold on the full filled store.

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
* **Split.** It trains on years ≤ 1970 and stops early on 1971; the model that is scored
  is refit on both with that number of trees, and scored on 1972–75.
* **Baselines.** Persistence (last month), the mean of the last three months, seasonal (same
  month last year), the cell's mean over the training years, and zero everywhere.
* **Metrics.** Every method is read as a Poisson distribution around its prediction and
  scored the way the VIEWS prediction challenge scores its entries (Hegre et al., 2024):
  * **MAE** of the distribution's *median*. The mean is the wrong point forecast for an
    absolute error: with most cell-months at zero, the median of a low mean is 0 and the
    mean never is. The MAE of the mean is kept in the table for comparison;
  * **Poisson deviance** and RMSE of the mean;
  * **CRPS**, the continuous ranked probability score of the whole distribution, in closed
    form for the Poisson (it reduces to the absolute error for a forecast without spread);
  * the **interval score** of the central 90% interval (its width plus a penalty for every
    observation outside it) and the share of observations inside;
  * Spearman correlation, and precision@20: the share of each month's 20 busiest cells that
    are among the 20 predicted.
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

  | method | MAE (median) | CRPS | 90% interval score | coverage | Poisson deviance | Spearman | precision@20 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | LightGBM (Poisson) | 20.9 | 20.0 | 368 | 0.82 | **33.3** | 0.59 | 0.55 |
  | persistence (last month) | **18.7** | **17.9** | **330** | 0.83 | 57.7 | **0.76** | **0.58** |
  | mean of the last 3 months | 24.3 | 23.3 | 436 | 0.81 | 47.0 | 0.72 | 0.50 |
  | seasonal (same month last year) | 46.8 | 45.7 | 879 | 0.75 | 297.9 | 0.53 | 0.21 |
  | cell mean (training years) | 62.6 | 60.6 | 1,146 | 0.63 | 124.0 | 0.49 | 0.30 |
  | always zero | 29.5 | 29.5 | 589 | 0.82 | 1,542.3 | – | 0.00 |

  LightGBM still does not beat persistence: its MAE and CRPS are 12% worse, its rank
  correlation is lower, and its 90% intervals are scored worse. The refit that includes
  1971 lowered its MAE from 22.7 to 21.0, and scoring the median instead of the mean to
  20.9: not enough. Its Poisson deviance is the lowest of all, because persistence predicts zero
  for every cell that resumes activity. On the four distribution scores it beats the other
  four rules. Two things the table makes plain: always predicting zero has a lower absolute
  error than the seasonal rule and the cell mean, since most cell-months are empty, which is
  why an absolute error alone flatters a forecast of nothing; and no method's 90% interval
  holds 90% of the counts, because cell counts are far more dispersed than a Poisson. The
  model leans on the 3-month mean (51% of the gain), which lags behind the fall in activity
  in 1973. As with the TDA forecast of section 6, last month is the best single guess of
  next month in this record.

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
* **Records** (child, foreign key `mission_id` used as context): the other modelled columns.
  The generator learns how many records a mission has and how they vary within it.

**The target belongs to the mission.** Most real missions give all their records one target
coordinate, and a generator that draws a coordinate per record cannot reproduce that (the
first version did so and scattered the records of a mission a median of 89 km apart). With
`missions.target_in_mission` the mission table holds the target: the coordinate most of the
mission's records share. Each record then carries `AT_TARGET` (yes, no, or unknown when it
has no valid coordinate) and, when it is off the target, how many km north and east of it.
After generation the record coordinates are rebuilt from the mission's target and the
offsets, so the output tables have the same columns as before. The offsets are a flat-earth
step with an exact inverse: a real record gets its own coordinate back however far it lies
from the target.

**Looked-up columns.** As in section 8, the weapon class and unit weight are never generated:
the generator learns the weapon type, and the two are looked up in the real records
(`synth.derived_columns`). A looked-up column is placed in the table of its source column.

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
* the share of missions whose records share one target coordinate, and the shares whose
  records all lie within 1, 5 and 25 km of the mission's centroid (exact agreement is a
  hard test for a generator of continuous coordinates; the distances say how close it gets);
* the mostlyai-qa report with the missions as context.

**Results on the full file** ([`reports/missions.md`](../reports/missions.md)). The
generator learned from 24,000 training missions, with training capped at 15 minutes per
table, and generated 24,000 missions with 51,316 records:

| measure | real (holdout) | synthetic | shuffled |
| --- | ---: | ---: | ---: |
| records per mission: mean / single-record share | 2.13 / 48.8% | 2.14 / 47.5% | 2.13 / 48.8% |
| records agree on the target type | 70.8% | 69.1% | 11.1% |
| records agree on the weapon class | 32.9% | 31.2% | 19.8% |
| records agree on the weapon type | 24.5% | 25.2% | 17.3% |
| records share one target coordinate | 68.1% | 68.1% | 2.9% |
| all records within 1 km / 5 km / 25 km of the centroid | 77.7 / 81.1 / 88.8% | 75.2 / 77.3 / 83.8% | 0.0 / 0.2 / 2.1% |
| median target spread | 0 km | 0 km | 315 km |

* **Sizes.** The number of records per mission is reproduced (TVD 0.020).
* **Coordinates.** With the target in the mission table, synthetic missions share one
  coordinate exactly as often as real ones, and their records stay within 5 km nearly as
  often (77% against 81%). In dataset 1.0.0, where every record drew its own coordinate,
  7.4% of synthetic missions shared a coordinate and the median spread was 89 km. The
  missions that do spread are a little too wide: 84% stay within 25 km against 89%.
* **Coherence.** Target types now agree within a mission almost as often as in real
  missions (69% against 71%; 42% in 1.0.0), and weapon types as often (25% against 24%).
  Knowing which records are at the mission's target tells the generator which records
  describe the same strike.
* **mostlyai-qa.** Overall accuracy is 0.949 (univariate 0.977, bivariate 0.939, coherence
  0.970), up from 0.907.

The two-table generator is a separate output. `thor fill` still uses the single-table
generator of section 8: a gap is filled record by record, so a filled month has the right
kinds of records but no mission structure. Seeding whole missions is the natural next step.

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
* **Page.** MapLibre GL JS and the PMTiles protocol draw the hexagons as records per
  100 km² on a stepped single-hue scale. A selector switches between all years and the
  campaign phases, and hovering shows the cell's numbers.
* **Libraries.** The two scripts and the style sheet are written to `reports/site/vendor/`
  at the exact versions in the config (`site.maplibre_version`, `site.pmtiles_js_version`),
  with their licences (both BSD-3-Clause) and their SHA-256 in `site_summary.json`. They
  are downloaded once to `data/external/`. A published map therefore does not change when
  a CDN serves a new version, and does not depend on the CDN being reachable. Without a
  network at build time, or with `site.vendor: false`, the page loads the same versions
  from unpkg.

Any static host that honours HTTP range requests can serve the folder. Browsers refuse
range requests on `file://`, so `thor site --serve` starts a small range-capable server on
127.0.0.1.

On the full data the map counts 3,539,202 records (941 duplicate copies dropped) in 202
resolution-3, 905 resolution-4, 4,184 resolution-5 and 19,594 resolution-6 hexagons. The
archive holds 223 tiles in 0.8 MB. The legend cuts the densities of the finest resolution at
fixed quantiles (25, 50, 75, 90, 97 and 99.5%), rounded to two significant digits: 9.9, 46,
250, 1,000, 3,300 and 9,200 records per 100 km². Every phase is drawn with the same classes,
so phases compare directly: Linebacker II, eleven days long, stays in the lightest classes.
The page was checked in a headless browser: the hexagons draw at every zoom, the phase
selector filters them, and hovering shows the cell's numbers. With the bundled libraries it
was opened again from the local server: 864 hexagons are drawn at the opening zoom, the
archive is read by range requests, and the only requests that leave the machine are for the
basemap.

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
288 MB) with `year` and `month` stored as columns, so the Hugging Face viewer, `datasets` and
`pl.scan_parquet("hf://...")` read them without Hive partitioning. It adds one column for
readers, `coord_precision_m`: the accuracy the recorded coordinate format allows (section 3),
null where the coordinate is missing or was generated. It writes the dataset card
(`README.md`), the datasheet and the Croissant file for that layout, then checks the folder
before anything is uploaded: the row counts of every subset (original, `impute`,
`temporal_gap`, `rebalance`) must match the store, `year` and `month` must agree with the
mission date on every row, no document may contain a local path, and the card's licence must
be the configured one. `--push` creates the repository private, unless `--public` is given;
an existing repository keeps its visibility, and an upload into a public one needs
`--public`.

## 14. Reproducibility

* One config ([`config/default.yaml`](../config/default.yaml), seed 42) is validated with
  pydantic; unknown keys fail. `config/sample.yaml`, `config/fixture.yaml` and
  `config/long.yaml` (longer generator training, in its own directories) are overlays,
  and `--set key=value` overrides single keys.
* Each stage writes a marker (`data/processed/_stages/<stage>.json`) when it finishes. The
  marker holds a run id, a hash of the config sections the stage depends on (the seed always
  counts), a content hash of the YAML tables it reads, the name and size of its input files,
  and the run ids of the stages it reads from. A stage is skipped only while all of these
  still match and its outputs exist; otherwise it is rebuilt, and so are the stages that
  read from it. The stage list, with what each one depends on, is
  [`src/thor_synth/stages.py`](../src/thor_synth/stages.py); `thor status` prints the state
  of every stage and the reason a stale one would be rebuilt. `--force` rebuilds regardless.
* A marker is written only for a complete run: `thor fill --mode ...` and a `thor evaluate`
  with a failed part leave the stage to be rebuilt. Keys that cannot change a result
  (output folders of the generator, ports, the exit-code policy, thread counts) are left
  out of the hash, so moving the repository does not invalidate a run.
* `thor synth` keeps a separate key for the training itself. When only the classifier
  changed, the saved generator output is evaluated again and nothing is trained.
* `uv.lock` pins every package. On Linux, torch, torchvision and torchaudio come from the
  PyTorch CPU index, which avoids ~3 GB of unused CUDA libraries. All three must come from
  it: the torchvision and torchaudio wheels on PyPI are built for the CUDA torch and do not
  load next to the CPU one.
* MOSTLY AI training is not bit-for-bit reproducible across machines (multi-threaded CPU
  training). The exported generator zip is the reproducible artefact.
* The Optuna search is time-boxed, so the number of completed trials depends on the machine
  and its load: 22 trials in the run behind the committed reports, 29 and 30 in two earlier
  runs with fewer features (time-split test macro-F1 0.267 and 0.265). The result of a
  search is therefore stored in `reports/tables/ml_best_params.json` and used again while
  the target, features, classes, split, row counts and seed are unchanged, so a second
  `thor ml` reproduces the first. Delete the file, or set `ml.optuna.reuse: false`, to
  search again; raise `ml.optuna.timeout_seconds` well above the expected search time to
  fix the trial count at `ml.optuna.n_trials`.
* The runtime table in the README is one run of every stage with `--force`, on mains power.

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
| `fill.temporal.max_rows` 100,000 | 200,000 | the flagged deficit on the full file is ~113,000 (~153,000 if the months before the record starts were filled); the cap is a safety limit, not a target |
| MAPIE for every conformal set | MAPIE for the common threshold; thresholds per class and recalibrated monthly computed in `evaluate.py` | MAPIE 1.6 offers no class-conditional calibration for an already fitted classifier. A test requires the two to give the same sets where they overlap |
| SDMetrics as published | its pin `pandas<3` overridden to `pandas>=3` (`[tool.uv] override-dependencies`) | the rest of the stack is on pandas 3. The quality, diagnostic and privacy metrics run under pandas 3.1.2 (tested); `NewRowSynthesis` builds a query string that leaves pandas-3 `str` values unquoted, so text columns are handed to SDMetrics as `object` |
| SDMetrics privacy metrics on the evaluation samples | 2,000 synthetic rows against 5,000 real and 5,000 holdout rows (`evaluate.sdmetrics.privacy_rows`, `privacy_reference_rows`) | DCR and new-row synthesis compare every synthetic row with every real row; on the 20,000-row samples a single metric ran for about 15 minutes |
| SDMetrics quality report as published | categorical x numerical pair trends also scored with the real data's bin edges for both tables; both scores reported | the report bins each table on its own, so a few out-of-theatre synthetic coordinates shift every bin (see [10](#10-evaluation)) |
| esda Gi\* permutation p-values (`p_sim`, or `alternative="two-sided"`) | two-sided p-values computed from esda's kept simulations (`keep_simulations=True`), ties counted on both sides, then `esda.fdr`; 9,999 permutations | the folded p-value counts ties on one side only, so in sparse phases cells of zeros among zeros came out as significant cold spots; the two-sided option gave p = 0.007 at z = 11.5, too coarse for a false-discovery cut over ~650 cells (see [11](#11-panels-hotspots-and-a-forecast-benchmark)) |
| Splink trained without labels (EM for m and u) | a fuzzy THOR-FAQ rule: m set in the config, u by an EM step that keeps m and the prior fixed (written in NumPy, then Splink scores) | unsupervised EM learns "same mission", not "duplicate" (see [3](#3-data-quality)); Splink's own EM with fixed m sets u to 0 for a level seen only among duplicates and stops, so the u step adds 0.5 to every level count |
| country borders bundled | Natural Earth 1:50m downloaded once to `data/external/` (skipped when offline) | public-domain data kept out of the repository |
| vector tiles built with tippecanoe, served as `.pmtiles` | hexagons encoded in Python (`mapbox-vector-tile`) and archived with the `pmtiles` writer | tippecanoe has no native Windows build. Hexagon polygons need no simplification or feature dropping, so a direct encoder gives the same tiles (223 tiles in about a minute) |
| Croissant metadata validated and read with `mlcroissant` | validated with `mlcroissant` 1.1.1; on Windows the test that reads records back through it normalises the paths its file filter sees | mlcroissant 1.1.1 matches FileSet globs against Windows paths (backslashes and a leading separator), so no local file matches there. The metadata is unchanged; the patch lives in the test only |
