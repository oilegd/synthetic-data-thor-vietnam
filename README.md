# thor-vietnam-synth

A reproducible, laptop-sized pipeline for the US Air Force **THOR** Vietnam War bombing records
(1965–1975, 4.67 million rows, 2.6 GB CSV). It runs in twelve stages:

1. partitioned analytics that never load the full CSV into pandas;
2. a detailed **data-quality audit** (80 checks: contracts, duplicates, coverage per source
   system, coordinates vs country borders, published totals), tested by fault injection;
3. a LightGBM study with an honest time-based split;
4. topological data analysis of where targets were;
5. interactive and static maps;
6. a **MOSTLY AI** generator trained **locally** (no API key);
7. flagged, auditable filling of missing values and under-recorded months;
8. an **evaluation** of all of it: hidden holdout values imputed by MOSTLY AI and by simple
   baselines, conformal prediction sets for the classifier (MAPIE), spatial cross-validation
   and SDMetrics;
9. **cell-month panels** on PRIO-GRID and H3, with Getis-Ord Gi\* hotspots, Moran's I set
   against the topology, and a next-month forecast benchmark;
10. a **two-table MOSTLY AI generator** that keeps missions and their records together;
11. a **static web map** (one PMTiles file, no tile server) and machine-readable **data
    documentation**: a datasheet, a Hugging Face dataset card and Croissant metadata;
12. a **release** of the filled store as a Hugging Face dataset (CC BY 4.0), checked against
    the store before upload.

> **Read this first.** Synthetic and imputed records are statistical artefacts, not historical
> facts. Nothing in this repository may be used for unexploded-ordnance (UXO) survey or clearance,
> or for any real-world targeting or safety decision. For UXO information, contact the national
> mine action authorities (for example the Lao National Regulatory Authority for UXO/Mine
> Action, or Vietnam's VNMAC). See [Limitations and ethics](#limitations-and-ethics).

## Contents

[Motivation](#motivation) · [Pipeline](#pipeline) · [Quick start](#quick-start) ·
[Runtime and memory](#runtime-and-memory) · [Key results](#key-results) ·
[Configuration](#configuration) · [Library choices](#library-choices) · [Repository
layout](#repository-layout) · [Tests and CI](#tests-and-ci) · [Limitations and
ethics](#limitations-and-ethics) · [Credits and licence](#credits-and-licence)

## Motivation

THOR is one of the largest open historical military datasets. It is also messy:

* a few lines break CSV quoting;
* 24% of rows have unusable coordinates;
* half the rows have no usable weapon type;
* whole months are missing or badly under-recorded, because the records were merged from
  several 1960s source systems.

This project asks three questions on a 16 GB, CPU-only laptop:

1. **What does the record actually say?** Descriptive statistics, maps, and an ML model of
   weapon class evaluated on later years it has never seen.
2. **Does the *shape* of the targeted area carry information?** Persistent homology and Mapper,
   month by month.
3. **Can a synthetic data generator fill the holes without corrupting the record?** Every
   generated value is flagged, originals are never modified, and every figure can be rebuilt
   on real data only.

## Pipeline

```mermaid
flowchart LR
    raw["data/raw/*.csv<br/>2.6 GB, 85 columns"] --> ingest
    ingest["thor ingest<br/>sanitise, infer schema,<br/>clean, phases, gaps"] --> store[("data/processed/thor/<br/>Hive year=/month=<br/>zstd Parquet")]
    store --> quality["thor quality<br/>80 checks, duplicate flags,<br/>data_quality.md"]
    quality -. duplicate flags .-> flags[("data/processed/quality/<br/>duplicates.parquet")]
    store --> describe["thor describe<br/>lazy aggregates,<br/>tonnage proxy"]
    store --> ml["thor ml<br/>LightGBM, time split,<br/>Optuna, SHAP"]
    store --> tda["thor tda<br/>Vietoris-Rips per month,<br/>Mapper"]
    store --> map["thor map<br/>lonboard HTML, GeoParquet,<br/>datashader"]
    store --> synth["thor synth<br/>MOSTLY AI local,<br/>QA, TSTR"]
    ml -. tuned params .-> synth
    synth --> fill["thor fill<br/>impute, temporal gaps,<br/>rebalance"]
    ingest -. flagged gaps .-> fill
    fill --> filled[("data/processed/thor_filled/<br/>originals + flagged<br/>synthetic rows")]
    filled --> views["thor describe --view<br/>real / augmented / synthetic"]
    filled --> evaluate["thor evaluate<br/>masked imputation, MAPIE,<br/>spatial CV, SDMetrics"]
    ml -. model .-> evaluate
    store --> panel["thor panel<br/>PRIO-GRID / H3 panels,<br/>Gi*, Moran, forecast"]
    tda -. monthly features .-> panel
    store --> missions["thor synth-missions<br/>two-table MOSTLY AI,<br/>mission structure"]
    flags -.-> panel
    flags -.-> site["thor site<br/>H3 vector tiles,<br/>PMTiles + MapLibre"]
    store --> site
    filled --> card["thor card<br/>datasheet, dataset card,<br/>Croissant"]
    filled --> release["thor release<br/>yearly Parquet + card,<br/>Hugging Face Hub"]
```

Every stage writes tables (`reports/tables/`), figures (`reports/figures/`) and a short markdown
report (`reports/*.md`). Stages are idempotent: each one is skipped while its outputs exist and
its config is unchanged, unless you pass `--force`.

## Quick start

**Requirements:**

* [uv](https://docs.astral.sh/uv/);
* about 8 GB of free disk: the raw CSV (2.6 GB), a temporary sanitised copy during ingest
  (2.6 GB), the processed data (~0.6 GB) and the Python environment (2.2 GB);
* 16 GB RAM.

No GPU and no API keys are needed. Python 3.12 is installed by uv if missing.

```bash
git clone <this repository> thor-vietnam-synth && cd thor-vietnam-synth
uv sync                         # exact environment from uv.lock
```

**Download the data** (not included; `data/` is git-ignored). Get the Vietnam THOR CSV from one
of these sources:

* data.world, [datamil/vietnam-war-thor-data](https://data.world/datamil/vietnam-war-thor-data)
  (US Air Force / Defense Digital Service release);
* Kaggle, [usaf/vietnam-war-bombing-operations](https://www.kaggle.com/datasets/usaf/vietnam-war-bombing-operations).

Then save it as `data/raw/THOR_Vietnam_7_31_2013.csv`, or point `paths.raw_csv` at your file.
The pipeline was developed and run end to end on the data.mil release
`THOR_Vietnam_7_31_2013.csv`. The schema is inferred at runtime, so a re-packaged copy with
other columns should mostly work: a missing `WEAPONTYPECLASS` is derived, and dates are
parsed in several formats. Check `docs/schema.md` after `thor ingest`.

**Run it:**

```bash
uv run thor all                         # every stage, in order (~1 h 50 min on the full file)
uv run thor ingest                      # ...or stage by stage: ingest quality describe ml tda panel map
                                        #   synth synth-missions fill evaluate site card
uv run thor quality --fail-on error     # data-quality audit; exit code 1 if a contract is broken
uv run thor fill --mode temporal_gap    # only one fill mode
uv run thor describe --view augmented   # rebuild the descriptive report on real + filled rows
uv run thor evaluate --only imputation  # one part of the evaluation (see `thor evaluate --help`)
uv run thor site --serve                # build the web map and open it on http://127.0.0.1:8765
uv run thor release --push              # publish the filled store on the Hugging Face Hub (private first)

# smaller profiles
uv run thor make-sample                             # 1% random line sample -> data/raw/thor_sample_1pct.csv
uv run thor --config config/sample.yaml all         # outputs in data/sample/ and reports/sample/
uv run thor --config config/fixture.yaml all        # 2,000 fake rows, a few minutes

# one-off overrides
uv run thor --set ml.target=MFUNC_DESC --set ml.sample_size=200000 ml --force
```

`make help` lists the same commands as Makefile targets.

## Runtime and memory

Measured with `scripts/measure.py` (wall-clock time, peak RSS of the whole process tree), on the
full file, on a laptop with 12 logical CPUs, 16 GB RAM and no GPU:

| stage | what it does | wall-clock | peak RAM |
| --- | --- | ---: | ---: |
| `thor ingest` | sanitise 2.6 GB CSV, infer types, clean, benchmark engines, partition, gaps, schema.md | 1 min 11 s | 7.9 GB |
| `thor quality` | 79 checks: pandera contract, duplicate rules and Splink, coverage, validity, consistency, published totals | 3 min 48 s | 3.8 GB |
| `thor describe` | lazy aggregates, 6 figures, descriptive.md | 9 s | 1.5 GB |
| `thor ml` | 500k sample, Optuna (30 trials, 15 min box), final fit, SHAP | 11 min 30 s | 0.9 GB |
| `thor tda` | 95 monthly Rips diagrams (≤ 3,000 points each), Mapper, regression | 5 min 28 s | 0.7 GB |
| `thor panel` | PRIO-GRID and H3 cell-month panels, Gi\* (9,999 permutations), Moran's I, forecast benchmark | 1 min 29 s | 1.2 GB |
| `thor map` | 7 lonboard HTML pages, GeoParquet (3.5 M points), datashader images | 39 s | 2.0 GB |
| `thor synth` | 200k sample, MOSTLY AI training (20 min cap), 160k generated, QA, TSTR | 24 min 27 s | 8.0 GB |
| `thor synth-missions` | 30,000 missions, two-table MOSTLY AI training (15 min cap per table), generation, QA | ~40 min ² | 6.6 GB |
| `thor fill` | imputation (2 x 50k), temporal gaps, rebalancing, filled store, figures | 3 min 54 s | 3.4 GB |
| `thor evaluate` | 4 masking tasks x 5 imputers, MAPIE, spatial CV (5+5 folds), SDMetrics, conformance | 13 min 38 s ¹ | 1.6 GB |
| `thor site` | H3 counts at 4 resolutions, 223 vector tiles in one PMTiles file, MapLibre page | 1 min 20 s | 0.7 GB |
| `thor card` | datasheet, dataset card and Croissant metadata (validated) from the filled store | 1 min 8 s | 0.3 GB |
| `thor release` | 11 yearly Parquet files (286 MB), card, datasheet and Croissant for them, checks (without upload) | 2 min 21 s | 3.6 GB |
| **total** | | **~1 h 50 min** | |

¹ Sum of the stage's part timings. The measured run was paused by standby during spatial
cross-validation, which takes 4 min 22 s on its own (same results).

² Active time. The measured run took 3 h 5 min of wall-clock time, about 2 h 25 min of it in
standby (lid closed).

`thor synth` and `thor synth-missions` are dominated by the capped MOSTLY AI training runs
(`synth.max_training_time`, 20 min; `missions.max_training_time`, 15 min per table). Lower
them, or `synth.sample_size` and `missions.n_missions`, for a quicker run. No stage needs more than 8 GB,
so a 16 GB laptop keeps headroom. Keep the machine awake during long stages: a laptop that
goes into standby pauses the run (`scripts/measure.py` blocks Windows standby while it
measures).

## Key results

**The record** ([`reports/descriptive.md`](reports/descriptive.md)): 4,670,420 records from
1965-06 to 1975-06; 75.8% with a valid target coordinate; a tonnage proxy of 6.11 million
short tons. The proxy is a lower bound for the recorded rows, not an estimate of everything
dropped.

![Monthly records and tonnage with campaign phases](reports/figures/monthly_activity.png)

**Where** ([`reports/maps.md`](reports/maps.md)): log density of target coordinates by campaign
phase. The interactive lonboard pages, with a year slider, are written to `reports/maps/`
(large, not committed).

![Target density by campaign phase](reports/figures/density_by_phase.png)

**Can weapon class be predicted?** ([`reports/ml.md`](reports/ml.md)) LightGBM on 500,000
records, 10 classes:

| split | macro-F1 | balanced accuracy |
| --- | ---: | ---: |
| random 80/20 (optimistic) | 0.410 | 0.385 |
| **train ≤ 1970, validate 1971, test 1972+** | **0.267** | **0.278** |

The drop is distribution shift: new aircraft, weapons and theatres after 1971. Aircraft type
is the most important feature by mean |SHAP|.

**Shape** ([`reports/tda.md`](reports/tda.md)): monthly persistent homology tracks how
dispersed the target set was. The monthly median of separate clusters at 25 km is 99 in 1965
and 88 in 1966, 72–80 from 1967 to 1972, and 28 in the 1973 wind-down. The November 1967
recording gap shows up as a collapse in every feature. Topology does **not** improve a
next-month activity forecast: MAE 0.603 with TDA features vs 0.601 without, and both lose to
the naive last-month forecast (0.455).

![Monthly topological features](reports/figures/tda_timeseries.png)

**Synthetic data and gap filling** ([`reports/synthetic.md`](reports/synthetic.md)):

A MOSTLY AI TabularARGN generator, trained locally on 159,998 records (21 min on the CPU),
generated 159,998 synthetic records. Checked against 39,999 real holdout records:

| check | result |
| --- | ---: |
| QA overall accuracy (ceiling, training vs holdout: 98.7%) | 92.8% |
| discriminator AUC, training vs synthetic (0.5 = indistinguishable) | 0.666 |
| DCR share (~0.5 = no copying) / exact matches with training rows | 0.515 / 0.1% |
| campaign phase consistent with the generated date | 96.7% |
| weapon-class macro-F1 on real holdout: trained on real (TRTR) / on synthetic (TSTR) | 0.362 / 0.229 |

The marginals and pairwise relationships are close. A classifier trained on the synthetic
records, however, keeps only 63% of the macro-F1 of one trained on real records. That is
good enough to fill flagged holes, not to replace the record.

`thor fill` then writes `data/processed/thor_filled/`: the 4,670,420 original rows, unchanged,
plus 272,769 synthetic rows flagged with `is_synthetic`, `fill_mode` and `filled_columns`:

* **(a) imputation:** 99,993 imputed copies, one per sampled record. 49,999 come from the
  496,022 records that delivered weapons but have no weapon class, and 50,003 from the 950,866
  records with an invalid coordinate but a known target country. 99.9% of the imputed
  coordinates are valid.
* **(b) temporal gaps:** 152,776 records bring 5 flagged months (1965-07 to 1965-09, 1967-11,
  1969-03) and 5 further month × country cells up to their expected volume.
* **(c) rebalancing:** 20,000 records of the three rarest weapon classes. On the real holdout
  they did *not* help: macro-F1 0.357 without them vs 0.346 with them (balanced accuracy 0.339
  vs 0.341).

The `augmented` view (originals without an imputed copy, imputed copies and gap records) has
4,823,196 rows. All six invariant checks pass, including "original rows preserved".

![Real vs augmented monthly records](reports/figures/fill_monthly_real_vs_augmented.png)

**How far to trust it** ([`reports/evaluation.md`](reports/evaluation.md)):

* **Imputation.** Hidden holdout values were imputed again. MOSTLY AI is never the most
  accurate imputer (LightGBM recovers 73% of weapon classes, MOSTLY AI 51%), but it keeps
  the distribution of target types and mission functions best (TVD 0.070 and 0.038). An
  imputed coordinate is off by a median of 153 km (LightGBM: 108 km), so it is a plausible
  draw for the region, not a location.
* **Conformal sets.** At 90% confidence they cover 88.8% of the 1972–75 rows, but almost
  never the rare classes (guided bombs 0.4%, mines 0%). The guarantee is marginal, not per
  class.
* **Spatial cross-validation.** Holding out 1° blocks costs 14% of macro-F1 (0.353 →
  0.305).
* **SDMetrics.** Quality 0.925 with shared bins (0.867 as reported, see the methodology) and
  no sign of memorisation (DCR overfitting protection 0.994).
* **Conformance.** The checks of `thor quality` find what the generator invents: 2% of
  synthetic rows give a weapon type the wrong weight or class, and 11.6% of synthetic
  targets lie outside their recorded country (3.0% of real ones).

**Hotspots and a forecast benchmark** ([`reports/panel.md`](reports/panel.md)): records per
0.5° PRIO-GRID cell and per H3 hexagon, month by month (116 months). Getis-Ord Gi\* with 9,999
permutations and a 5% false-discovery rate finds the hot cells of each campaign phase. From
November 1968 to April 1972, 143 hot cells hold 96% of the records. Moran's I agrees on both grids within
0.05 in every phase, so the clustering is not an artefact of where cell edges fall. A
LightGBM next-month forecast per cell has a much lower Poisson deviance than last month's
value (33.6 vs 57.7), but a higher mean absolute error (22.7 vs 18.7). The test years
include the end of the US air war, which no training year resembles.

![Gi* hotspots per campaign phase](reports/figures/panel_hotspots.png)

**Missions kept together** ([`reports/missions.md`](reports/missions.md)): a two-table MOSTLY AI
generator (missions → records), trained on 24,000 missions and checked against 6,000 held-out
ones. *Shuffled* deals real records out at random to missions of the same sizes, which is
what a record-by-record generator would give.

| within one mission | real | synthetic | shuffled |
| --- | ---: | ---: | ---: |
| records agree on target type | 71.8% | 42.2% | 11.2% |
| records agree on the target coordinate | 69.4% | 7.4% | 3.5% |
| median target spread (km) | 0 | 89 | 303 |

Mission sizes match (TVD 0.021), and the QA overall accuracy is 0.907. The generator keeps
part of the mission structure but not the shared target.

**Web map** ([`reports/site/`](reports/site/)): `thor site --serve` opens records per H3
hexagon by campaign phase. It is one 0.8 MB PMTiles file and one HTML page, so any static
host can serve it, with no tile server or API key.

![Web map of records per hexagon](reports/figures/site_map.png)

**Data documentation**: `thor card` writes a [datasheet](docs/datasheet.md), a
[Hugging Face dataset card](docs/dataset_card.md) and [Croissant metadata](docs/croissant.json)
with the Responsible-AI fields. Every number in them comes from the data and the stage
summaries.

## Configuration

Everything lives in [`config/default.yaml`](config/default.yaml) (seed 42), validated with
pydantic, so typos fail loudly. Overlays: [`config/sample.yaml`](config/sample.yaml) and
[`config/fixture.yaml`](config/fixture.yaml). The settings you are most likely to change:

| key | default | meaning |
| --- | --- | --- |
| `ingest.bbox` | lat 5–25, lon 95–115 | valid coordinate box (zeros are always invalid) |
| `ingest.gaps.*` | 13-month median, 0.35 | gap detection, plus known real declines that are never filled |
| `ml.target` | `WEAPONTYPECLASS` | or `MFUNC_DESC` |
| `tda.max_points` / `max_edge_length_km` | 3,000 / 100 | per-month sample size and Rips threshold |
| `synth.max_training_time` | 20 (min) | laptop cap for MOSTLY AI training |
| `fill.impute.targets` | weapon class, coordinates | SQL filter + columns to impute |
| `fill.temporal.max_rows` | 200,000 | safety cap on generated gap records |
| `quality.*` | see the YAML | every data-quality threshold, the duplicate rules, Splink and boundary settings |
| `quality.fail_on` | `never` | `error` or `warn` makes `thor quality` exit with code 1 |
| `evaluate.*` | see the YAML | masking tasks and methods, conformal levels, spatial block size, SDMetrics sample sizes |
| `panel.h3_resolution` / `permutations` | 4 / 9,999 | hexagon size; Gi\* permutations (fine enough p-values for the FDR cut) |
| `panel.forecast.*` | train ≤ 1970, test 1972+ | forecast split, lags, LightGBM settings, k of precision@k |
| `missions.key` | date, mission id, aircraft | what one mission is; `missions.n_missions` (30,000) and `max_training_time` (15 min per table) |
| `site.zoom_resolutions` | zoom 3 → res 3 ... zoom 8 → res 6 | which H3 resolution the web map draws at each zoom |
| `card.homepage` / `version` | null / 1.0.0 | where the documented data are published, and their version |
| `card.license` | `cc-by-4.0` | licence of the derived data (the THOR records stay public domain) |
| `release.repo_id` / `private` | null / true | Hugging Face dataset id (null: your user + `card.name`); new repos are private |

Campaign phases ([`config/phases.yaml`](config/phases.yaml), with sources), the weapon-class
rules ([`config/weapon_classes.yaml`](config/weapon_classes.yaml)) and the published figures the
data are compared with ([`config/references.yaml`](config/references.yaml), each with its source
and whether it was verified) are plain YAML.

## Library choices

| need | library | why |
| --- | --- | --- |
| out-of-core data | **Polars** (lazy, streaming) | partitioned sink 5–8x faster than DuckDB in our runs (re-benchmarked at every ingest) |
| | **DuckDB** | benchmark alternative, `COPY ... PARTITION_BY` |
| storage | Parquet, Hive `year=/month=`, zstd | partition pruning, one month per file, 278 MB for the full file |
| ML | **LightGBM** + Optuna + SHAP | native categoricals, fast on CPU, early stopping, exact tree SHAP |
| TDA | **giotto-ph** (`ripser_parallel`, edge collapse) + **giotto-tda** | fastest multi-core Vietoris–Rips on CPU; features and Mapper in one stack |
| maps | **lonboard** | millions of points in a static HTML file (deck.gl, GPU in the browser) |
| | **datashader** + contextily | exact log-density rasters, built partition by partition |
| | GeoParquet 1.1 (GeoArrow) | portable vector export for GIS tools |
| data quality | **pandera** (Polars backend) | declarative contract built from the inferred schema, validated batch by batch |
| | **Splink** (DuckDB) | Fellegi–Sunter scoring of near-duplicates within one flight and weapon |
| | Natural Earth 1:50m + shapely | public-domain borders, rasterised once for a fast point-in-country test |
| synthetic data | **MOSTLY AI SDK, local mode** | TabularARGN on CPU, conditional seeding and imputation, QA report; no API key, no upload |
| evaluation | **MAPIE** | split-conformal prediction sets around the trained LightGBM booster |
| | **SDMetrics** | quality, diagnostic and privacy (DCR, disclosure) metrics: a second opinion next to mostlyai-qa |
| | scikit-learn `IterativeImputer`, LightGBM | MICE and MissForest-style baselines for the imputation benchmark |
| spatial statistics | **esda** + **libpysal** | Getis-Ord Gi\* (permutation inference, kept simulations) and Moran's I |
| | **polars-h3** | H3 cells, neighbours, parents and boundaries inside Polars expressions |
| web map | **pmtiles** + **mapbox-vector-tile** | vector tiles in one file that any static host can serve with range requests |
| | MapLibre GL JS + PMTiles JS | the page's renderer, loaded from unpkg (no API key) |
| data documentation | **mlcroissant** | builds and validates Croissant metadata with the Responsible-AI fields |
| release | **huggingface_hub** | creates the dataset repository and uploads the checked files |
| CLI / config / logs | Typer, OmegaConf + pydantic, loguru + rich | small, typed, readable |

Where a library's current API forced a workaround (giotto-tda vs scikit-learn and plotly,
lonboard and contextily changes, the MOSTLY AI local server binding), the change and the reason
are in [`docs/methodology.md`](docs/methodology.md#15-deviations-from-the-brief).

## Repository layout

```text
config/            default.yaml, sample.yaml, fixture.yaml, phases.yaml, weapon_classes.yaml,
                   references.yaml
src/thor_synth/    cli, config, io, ingest, quality, describe, ml, tda, panel, maps, synth,
                   missions, fill, evaluate, webmap, card, release, plotting
notebooks/         01_eda, 02_tda, 03_synthetic (thin: everything is imported from src)
tests/             2,000-row fake fixture (+ generator script) and pytest suites
docs/              schema.md (generated at ingest), methodology.md, datasheet.md,
                   dataset_card.md, croissant.json (generated by `thor card`)
reports/           markdown reports, tables and figures from the full-data run
scripts/           measure.py (runtime/memory), run_notebooks.py
data/              raw/, interim/, processed/ (git-ignored)
```

## Tests and CI

```bash
uv run pytest            # fast suite on the fixture (~20 min on the laptop); no MOSTLY AI training
uv run pytest -m slow    # only the slow tests: tiny MOSTLY AI runs, one and two tables, locally
uv run ruff check . && uv run ruff format --check .
```

The tests cover:

* the CSV sanitiser, schema inference, date parsing and quarantine, the coordinate box, the
  partition manifest and gap detection;
* campaign-phase assignment and validation, and the weapon-class rules (Polars expression vs
  Python twin);
* the tonnage proxy, ML feature encoding, TDA, maps, and the model-frame round trip;
* the filled-store **invariants**: originals unchanged value for value, counts add up across
  views, imputed copies change only their filled columns, and temporal rows land in flagged
  gaps;
* every **data-quality check, by fault injection**: each check passes on a clean copy of the
  fixture and must report exactly the rows of a defect planted on purpose (a dropped column,
  an impossible coordinate, a placeholder count, a clock time of `2575`, a copy from another
  source system, a 100 m near-duplicate for Splink, a target in the wrong country of a fake
  border file, a missing source-month, ...);
* the **evaluation** metrics on hand-computed values, and each baseline on a planted signal
  (LightGBM must recover a column the others determine, MICE a linear coordinate); MAPIE
  must reach its nominal coverage on a toy problem, SDMetrics must run under pandas 3, and
  the conformance check must flag a defect a generator invents;
* the **panels**: PRIO-GRID ids against known cells, Gi\* on a planted hotspot and on a
  sparse surface (no cold spots from ties), Moran's I on random vs smooth surfaces, a forecast
  that must beat persistence on an autoregressive panel and may only use past months;
* the **two-table generator**: coherence, spread and size measures on planted missions, the
  shuffled baseline, the column assignment and the split by mission (a stub generator keeps
  these fast);
* the **web map and data documentation**: tile maths against the slippy-map formula, a
  hexagon on every tile it touches, byte ranges from the local server, valid YAML in the
  dataset card, and Croissant records read back through `mlcroissant`;
* the **release**: the yearly files hold exactly the filled store, the checks catch a dropped
  row, a wrong month, a local path and a wrong licence, and the upload (against a fake Hub)
  creates a private repository and never uploads into a public one without `--public`.

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs ruff and the fast
tests on every push and pull request.

## Limitations and ethics

* **Not for UXO or safety decisions.** THOR records what was *reported*: target coordinates
  are mission-planning or reported locations with unknown error, and many are missing or wrong.
  Synthetic and imputed values are plausible draws from a statistical model, not reconstructions.
  None of it says where ordnance actually fell or still lies. Use national mine action
  authorities and their survey data for anything on the ground.
* **The record has biases.** Coverage depends on which source systems survived and were
  merged. Gaps, coding changes and duplicated reporting are part of the data. A model trained
  on it reproduces those biases; filling a gap shows what a *typical* month looked like in the
  record, not what happened.
* **Every synthetic value is flagged.** Use `is_synthetic`, `fill_mode`, `filled_columns` and
  `source_record_id`, and report results on the `real` view unless you explicitly study the
  augmented data.
* **Human context.** These rows describe bombing that killed and injured very many people in
  Vietnam, Laos and Cambodia, and unexploded ordnance still causes casualties today. Treat the
  data with that weight.
* **Statistical caveats:**
  * the tonnage proxy is a lower bound;
  * the TDA result is negative for forecasting, and the cell-level forecast loses to
    last month's value on mean absolute error;
  * Gi\* hotspots and the web map count recorded target coordinates, so they show where the
    surviving records place targets as much as where bombs fell;
  * TSTR shows what a model trained on synthetic data loses compared with real data;
  * synthetic missions keep target types together better than shuffled records, but scatter
    their targets (median spread 89 km against 0 km in real missions);
  * MOSTLY AI training on a CPU is capped (20 minutes for `thor synth`, 15 minutes per table
    for `thor synth-missions`), so the generators are not tuned to convergence.

## Credits and licence

* **Data:** THOR (Theater History of Operations Reports), US Air Force, released by data.mil
  (Defense Digital Service). Please credit "USAF / data.mil THOR" when using it.
* **Citing:** [`CITATION.cff`](CITATION.cff) (GitHub's *Cite this repository*); please also
  credit the THOR source.
* **Released data:** CC BY 4.0 for this project's contributions (cleaning, derived columns,
  flags, synthetic rows, documentation). The THOR records themselves are a US Government work
  (17 U.S.C. § 105) and stay in the public domain in the United States.
* **Code:** MIT ([`LICENSE`](LICENSE)). Note that the TDA stage depends on **giotto-ph** and
  **giotto-tda**, which are **AGPLv3**: if you distribute or serve software that includes
  them, AGPL obligations apply to that combined work.
* **Synthetic data:** generated with the open-source [MOSTLY AI Synthetic Data
  SDK](https://github.com/mostly-ai/mostlyai) in local mode.
* **Basemaps:** Esri World Gray Canvas (static images) and OpenFreeMap / OpenStreetMap
  contributors (interactive maps and the web map), with attribution on every figure.
* **Grids:** PRIO-GRID cell ids (Tollefsen, Strand & Buhaug, 2012, *Journal of Peace
  Research* 49(2)) and Uber's H3 hexagons. The web map uses MapLibre GL JS and PMTiles JS.
