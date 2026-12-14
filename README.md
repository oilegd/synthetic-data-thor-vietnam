# thor-vietnam-synth

A reproducible, laptop-sized pipeline for the US Air Force **THOR** Vietnam War bombing records
(1965–1975, 4.67 million rows, 2.6 GB CSV). It runs in twelve stages:

1. partitioned analytics that never load the full CSV into pandas;
2. a detailed **data-quality audit** (99 checks: contracts, duplicates, coverage per source
   system, coordinates vs country borders, load weights, published totals and counts, the THOR
   glossaries and a second copy of the Cambodia strikes), tested by fault injection;
3. a LightGBM study with an honest time-based split;
4. topological data analysis of where targets were;
5. interactive and static maps;
6. a **MOSTLY AI** generator trained **locally** (no API key);
7. flagged, auditable filling of missing values and under-recorded months;
8. an **evaluation** of all of it: fully recorded months hidden from the generator and
   filled like gaps, hidden holdout values imputed by MOSTLY AI and by simple baselines, two
   trivial generators as a floor for every score, conformal prediction sets for the
   classifier, spatial cross-validation and SDMetrics;
9. **cell-month panels** on PRIO-GRID and H3, with Getis-Ord Gi\* hotspots, Moran's I set
   against the topology, and a next-month forecast benchmark scored the way the VIEWS
   prediction challenge scores its entries;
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
layout](#repository-layout) · [Tests and CI](#tests-and-ci) · [Publishing](#publishing) ·
[Limitations and ethics](#limitations-and-ethics) · [Credits and licence](#credits-and-licence)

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
    store --> quality["thor quality<br/>99 checks, duplicate flags,<br/>data_quality.md"]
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
    filled --> evaluate["thor evaluate<br/>gap backtest, masked imputation,<br/>conformal sets, spatial CV, baselines"]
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
report (`reports/*.md`). A stage is skipped while it is up to date, and rebuilt when something
it depends on changed: its part of the config or the seed, a YAML table it reads
(`phases.yaml`, `weapon_classes.yaml`, `references.yaml`), its input file, or an earlier stage
it reads from. `thor status` lists every stage with the reason it would be rebuilt, and
`--force` rebuilds regardless.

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

**Download the data** (not included; `data/` is git-ignored). The public copy is on Kaggle:
[usaf/vietnam-war-bombing-operations](https://www.kaggle.com/datasets/usaf/vietnam-war-bombing-operations).
It holds the records (`THOR_Vietnam_Bombing_Operations.csv`, 47 columns, 4,670,416 rows), the
weapons and aircraft glossaries, and the 2016 draft data dictionary. data.world, the other
former source, retired its open-data catalogue on 13 July 2026.

One command fetches the files, with no account, and the next runs the pipeline on them:

```bash
uv run python scripts/fetch_data.py --records   # records (1.6 GB), glossaries, Cambodia sites file
uv run thor --set paths.raw_csv=data/raw/THOR_Vietnam_Bombing_Operations.csv all
```

Or save the CSV and the two glossary files in `data/raw/` by hand. Without `--records` the
script fetches only the three small reference files: the two glossaries, and Open
Development Cambodia's list of the sites struck in Cambodia (33 MB, CC BY 3.0 IGO).
`thor quality` uses them when they are there and reports their checks as skipped when they
are not.

**Two layouts.** The numbers in this README come from the original data.mil release,
`THOR_Vietnam_7_31_2013.csv` (85 columns, 4,670,420 rows), which is the default
`paths.raw_csv`; no public download of that file is known to remain. The schema is inferred
at runtime, and the test-suite runs ingest, the data-quality audit, the descriptive
statistics, the classifier and the fill on a fixture written in the 47-column layout. Expect
these differences with the public file:

* it ships its own `WEAPONTYPECLASS`, which is kept as it is (the 85-column release has none,
  so the class is derived with `config/weapon_classes.yaml`);
* it lacks, among others, the Indian-1960 coordinates and the numeric weapon code, so the
  checks that need them are reported as "skipped";
* it has 4,670,416 rows, four fewer than the data.mil release, so counts will differ
  slightly from the ones below.

Check `docs/schema.md` after `thor ingest`.

**Run it:**

```bash
uv run thor all                         # every stage, in order (~2 h 15 min on the full file)
uv run thor status                      # which stages are up to date, and why the others are not
uv run thor all --from fill             # from one stage to the end (also --until, and --only a b)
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
uv run thor --config config/fixture.yaml all        # 2,000 fake rows, about 10 minutes

# longer generator training (about 4 hours; outputs in data/long/ and reports/long/, see config/long.yaml)
uv run thor --config config/long.yaml all --only ingest --only ml --only synth
uv run python scripts/compare_generators.py config/default.yaml config/long.yaml

# one-off overrides
uv run thor --set ml.target=MFUNC_DESC --set ml.sample_size=200000 ml --force
```

`make help` lists the same commands as Makefile targets.

## Runtime and memory

Measured with `scripts/measure.py` (wall-clock time, peak RSS of the whole process tree), on the
full file, on a laptop with 12 logical CPUs, 16 GB RAM and no GPU:

| stage | what it does | wall-clock | peak RAM |
| --- | --- | ---: | ---: |
| `thor ingest` | sanitise 2.6 GB CSV, infer types, clean, benchmark engines, partition, gaps, schema.md | 1 min 12 s | 6.8 GB |
| `thor quality` | 99 checks: pandera contract, duplicate rules and Splink, coverage, validity, consistency, load weights, published totals and counts, glossaries, Cambodia sites | 37 s | 4.2 GB |
| `thor describe` | lazy aggregates, 6 figures, descriptive.md | 7 s | 1.5 GB |
| `thor ml` | 500k sample, Optuna (15 min box), three class weightings, one ablation, the final fits, SHAP | 32 min 45 s | 1.3 GB |
| `thor tda` | 95 monthly Rips diagrams (≤ 3,000 points each), Mapper, regression | 6 min 26 s | 0.7 GB |
| `thor panel` | PRIO-GRID and H3 cell-month panels, Gi\* (9,999 permutations), Moran's I, forecast benchmark | 1 min 7 s | 1.2 GB |
| `thor map` | 7 lonboard HTML pages, GeoParquet (3.5 M points), datashader images | 37 s | 2.2 GB |
| `thor synth` | 200k sample, MOSTLY AI training (20 min cap), 160k generated, QA, TSTR | 25 min 39 s | 7.4 GB |
| `thor synth-missions` | 30,000 missions, two-table MOSTLY AI training (15 min cap per table), generation, QA | 35 min 5 s | 7.4 GB |
| `thor fill` | imputation (2 x 50k records, ten generations each), temporal gaps, rebalancing, filled store, figures | 10 min 14 s | 3.3 GB |
| `thor evaluate` | gap backtest, 4 masking tasks x 6 imputers, conformal sets, spatial CV (5+5 folds), SDMetrics, two baseline generators, conformance | 20 min 17 s | 4.2 GB |
| `thor site` | H3 counts at 4 resolutions, 223 vector tiles in one PMTiles file, MapLibre page and libraries | 14 s | 0.8 GB |
| `thor card` | datasheet, dataset card and Croissant metadata (validated) from the filled store | 5 s | 0.3 GB |
| `thor release` | 11 yearly Parquet files (288 MB), card, datasheet and Croissant for them, checks (without upload) | 20 s | 3.6 GB |
| **total** | | **~2 h 15 min** | |

`thor synth` and `thor synth-missions` are dominated by the capped MOSTLY AI training runs
(`synth.max_training_time`, 20 min; `missions.max_training_time`, 15 min per table), and
`thor ml` by the time-boxed search (`ml.optuna.timeout_seconds`; a second run reuses the
stored result and skips it). Lower them, or `synth.sample_size` and `missions.n_missions`,
for a quicker run. The long profile ([`config/long.yaml`](config/long.yaml): ingest, `ml`
with the stored search result, and `synth` with the Medium model) took 3 h 55 min and
7.8 GB. No stage needs more than 8 GB, so a 16 GB laptop keeps headroom. Run long
stages on mains power and keep the machine awake: a laptop that goes into standby pauses the
run (`scripts/measure.py` blocks Windows standby while it measures), and on battery the same
stages take several times longer.

## Key results

**The record** ([`reports/descriptive.md`](reports/descriptive.md)): 4,670,420 records from
1965-06 to 1975-06; 75.8% with a valid target coordinate; a tonnage proxy of 6.11 million
short tons. The proxy is a lower bound for the recorded rows, not an estimate of everything
dropped.

![Monthly records and tonnage with campaign phases](reports/figures/monthly_activity.png)

**The record against outside files** ([`reports/data_quality.md`](reports/data_quality.md)).
Three checks compare the record with files other people prepared:

* **The THOR glossaries.** Every weapon type is in the weapons glossary, and the glossary's
  record counts match this copy for all 291 types (288 of them to the row). The aircraft
  glossary writes `F-4` where the records write `F4`: as written, 0.2% of records match it;
  on letters and digits, 98.9% do. Its class column files four guns with 309,068 records
  (M-39, M-61, MK-11/12, M-3) under "bomb", one reason this project derives its own classes.
* **A second copy of the Cambodia strikes.** Open Development Cambodia publishes 115,273
  struck sites, prepared by other people from the same wartime databases. All but 7 have a
  record here on the same day within 1 km (median 105 m), so dates and coordinates survived
  both routes. But at 22% of those sites no record within reach names Cambodia as its
  target country (most name South Vietnam or Laos): the country column is not a border.
* **Coordinate precision.** The format a coordinate was written in limits its accuracy, from
  10 m (8-digit grid reference) to 1.9 km (degrees and minutes). 29% of coordinates end in
  zeros in both parts, one step coarser than their format: 94% of the 8-digit grid references
  hold 6 digits (100 m), and 13% of the degree-minute-second coordinates are given to the
  minute. The released files state the format's limit per record (`coord_precision_m`).

**Where** ([`reports/maps.md`](reports/maps.md)): log density of target coordinates by campaign
phase. The interactive lonboard pages, with a year slider, are written to `reports/maps/`
(large, not committed).

![Target density by campaign phase](reports/figures/density_by_phase.png)

**Can weapon class be predicted?** ([`reports/ml.md`](reports/ml.md)) LightGBM on 500,000
records, 10 classes:

| split | macro-F1 | balanced accuracy |
| --- | ---: | ---: |
| random 80/20 (optimistic) | 0.614 | 0.585 |
| **train ≤ 1971, test 1972+** | **0.409** | **0.404** |

The drop is distribution shift: new aircraft, weapons and theatres after 1971, and a new
reporting system. One source system (SEADAB) holds 90% of the test rows and 5% of the rows up
to 1970, so the time split is nearly a split by source system. What moved the score since
dataset 1.0.0 (0.267): three added features (weapons delivered, mission function, source
system) take a model trained on years ≤ 1970 from 0.262 to 0.353, and fitting it again with
1971 included, the first year recorded mostly in that system, gives 0.409. Class weights
were tried and not chosen: on the validation year they lower macro-F1. Aircraft type is the
most important feature by mean |SHAP|.

**Shape** ([`reports/tda.md`](reports/tda.md)): monthly persistent homology tracks how
dispersed the target set was. The monthly median of separate clusters at 25 km is 99 in 1965
and 88 in 1966, 72–80 from 1967 to 1972, and 28 in the 1973 wind-down. The November 1967
recording gap shows up as a collapse in every feature. Topology does **not** improve a
next-month activity forecast: MAE 0.603 with TDA features vs 0.601 without, and both lose to
the naive last-month forecast (0.455).

![Monthly topological features](reports/figures/tda_timeseries.png)

**Synthetic data and gap filling** ([`reports/synthetic.md`](reports/synthetic.md)):

A MOSTLY AI TabularARGN generator, trained locally on 159,997 records (22 min on the CPU),
generated 159,997 synthetic records. Checked against 39,999 real holdout records:

| check | result |
| --- | ---: |
| QA overall accuracy (ceiling, training vs holdout: 98.7%) | 92.4% |
| discriminator AUC, training vs synthetic (0.5 = indistinguishable) | 0.673 |
| DCR share (~0.5 = no copying) / exact matches with training rows | 0.512 / 0.1% |
| campaign phase consistent with the generated date | 97.1% |
| weapon types whose class or weight contradicts the type (2% of rows in 1.0.0) | 0 |
| weapon-class macro-F1 on real holdout: trained on real (TRTR) / on synthetic (TSTR) | 0.539 / 0.369 |

The marginals and pairwise relationships are close. A classifier trained on the synthetic
records, however, keeps only 68% of the macro-F1 of one trained on real records. That is
good enough to fill flagged holes, not to replace the record. Class and unit weight are no
longer generated: the generator learns the weapon type and the two are looked up in the real
records, so a synthetic row cannot contradict itself.

**What the 20-minute cap costs.** [`config/long.yaml`](config/long.yaml) trains the Medium
model on the same sample with a 4-hour cap. Training stopped by itself after 208 minutes,
when the validation loss no longer improved:

| generator | training | QA accuracy | discriminator AUC | TSTR / TRTR macro-F1 | phase consistent | DCR share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default: Small, 20-minute cap | 22 min, ended by the cap | 92.4% | 0.673 | 0.68 | 97.1% | 0.512 |
| long: Medium, 240-minute cap | 208 min, stopped by itself | 94.9% | 0.566 | 0.79 | 99.1% | 0.515 |

The larger model and about ten times the training time close 2.5 of the 6.3 points to the
QA ceiling (98.7%) and a third of the TSTR gap; the copying indicator does not move. Model
size and training time changed together, so the table cannot say which did how much. The
fill, the evaluation and the released files below still come from the 20-minute generator.

`thor fill` then writes `data/processed/thor_filled/`: the 4,670,420 original rows, unchanged,
plus 229,082 synthetic rows flagged with `is_synthetic`, `fill_mode` and `filled_columns`:

* **(a) imputation:** 95,944 imputed copies, one per sampled record, each generated ten
  times. One generation is stored; `impute_agreement` and `impute_spread_km` say how far the
  other nine agree with it.
  * 49,999 copies come from the 496,022 records that delivered weapons but have no weapon
    type. 7% of them are imputed as non-ordnance, against 13% of the real records with a
    known class; in dataset 1.0.0 it was 80%, a defect described in the methodology.
  * 45,954 come from 50,003 sampled records with an invalid coordinate but a known target
    country (950,866 in the file). A coordinate is stored only if it falls in that country:
    the first generation does for 46% of the records, one of the ten for 92%. The other
    4,049 records, most of them with Thailand or Cambodia as target country, get none.
* **(b) temporal gaps:** 113,138 records bring 2 flagged months (1967-11, which the archive
  documents as lost, and 1969-03) and 8 further month × country cells up to their expected
  volume. Three flagged months before the record starts (1965-07 to 1965-09) are reported,
  not filled: generating records there would extend the record, not repair it.
* **(c) rebalancing:** 20,000 records of the three rarest weapon classes. On the real holdout
  they did *not* help: macro-F1 0.534 without them vs 0.502 with them (balanced accuracy 0.506
  vs 0.530).

The `augmented` view (originals without an imputed copy, imputed copies and gap records) has
4,783,558 rows. All eight invariant checks pass, including "original rows preserved".

![Real vs augmented monthly records](reports/figures/fill_monthly_real_vs_augmented.png)

**How far to trust it** ([`reports/evaluation.md`](reports/evaluation.md)):

* **Gap filling, tested on months that are not lost.** Four fully recorded months the
  generator never saw were treated as gaps and filled. The volume the fill aims for is
  within about 10% of the real count in three of them, and half of it in September 1968, a
  month twice as busy as its neighbours. The generated records are further from the real
  month than real records taken from the month before and after: mean distance between
  column distributions 0.127 against 0.070, correlation of records per grid cell 0.85
  against 0.94. Where a gap has recorded neighbours, copying them would describe it better.
  The generated rows give a plausible total and map, not evidence of what was flown.
* **Imputation.** Hidden holdout values were imputed again, on rows chosen to resemble the
  records the fill imputes. MOSTLY AI is never the most accurate imputer (LightGBM recovers
  74% of weapon classes, the stored MOSTLY AI draw 52%), but the stored draw keeps the
  shares of the classes better (TVD 0.026 against 0.051). The agreement among the ten draws
  says how far to trust one record: the stored class is right for 92% of the records with an
  agreement of 0.8 or more and for 30% of those under 0.2. An imputed coordinate is off by a
  median of 162 km (LightGBM: 126 km), so it is a plausible draw for the region, not a
  location.
* **Conformal sets.** With one threshold, calibrated on 1971, the 90% sets cover 87.1% of
  the 1972–75 rows but almost never the rare classes (guided bombs 0.4%). One threshold per
  class repairs that on shuffled rows (every class at 89.8% or more), not across years:
  even recalibrated every month, the worst class is covered at 72.5%, and the sets name two
  classes on average instead of one.
* **Spatial cross-validation.** Holding out 1° blocks costs 10% of macro-F1 (0.550 →
  0.494).
* **SDMetrics, and a floor for it.** Quality 0.918 with shared bins (0.894 as reported, see
  the methodology) and no sign of memorisation (DCR overfitting protection 0.990). A sampler
  that knows only year, month and country scores 0.947, so this score does not tell a model
  from a shuffle. Training a classifier on 50,000 rows of each does: it reaches 73% of the
  real-data macro-F1 on the generator's rows and 28% on the sampler's.
* **Conformance.** The checks of `thor quality` find what the generator invents. No
  synthetic row gives a weapon type the wrong weight or class any more (2% did in 1.0.0);
  12.8% of synthetic targets lie outside their recorded country (3.0% of real ones).
* **Tonnage.** A synthetic record carries 0.80 tons of the tonnage proxy, a real one 1.32.
  B-52 records hold 54% of the real tonnage; the generator makes nearly as many of them
  (1.7% of rows against 2.1%) with a quarter of the load (8 against 34 tons per record).
  Do not sum tonnage over synthetic rows or filled months.

**Hotspots and a forecast benchmark** ([`reports/panel.md`](reports/panel.md)): records per
0.5° PRIO-GRID cell and per H3 hexagon, month by month (116 months). Getis-Ord Gi\* with 9,999
permutations and a 5% false-discovery rate finds the hot cells of each campaign phase. From
November 1968 to April 1972, 143 hot cells hold 96% of the records. Moran's I agrees on both grids within
0.05 in every phase, so the clustering is not an artefact of where cell edges fall. A
LightGBM next-month forecast per cell is scored the way the VIEWS prediction challenge scores
its entries. On absolute error, CRPS, interval score and deviance it beats four simple rules
(three-month mean, same month last year, the cell's mean, zero), but not last month's value:

| next-month forecast | MAE (of the median) | CRPS | 90% interval score | Poisson deviance |
| --- | ---: | ---: | ---: | ---: |
| LightGBM (Poisson) | 20.9 | 20.0 | 368 | **33.3** |
| last month's value | **18.7** | **17.9** | **330** | 57.7 |

The test years include the end of the US air war, which no training year resembles.

![Gi* hotspots per campaign phase](reports/figures/panel_hotspots.png)

**Missions kept together** ([`reports/missions.md`](reports/missions.md)): a two-table MOSTLY AI
generator (missions → records), trained on 24,000 missions and checked against 6,000 held-out
ones. *Shuffled* deals real records out at random to missions of the same sizes, which is
what a record-by-record generator would give.

| within one mission | real | synthetic | shuffled |
| --- | ---: | ---: | ---: |
| records agree on target type | 70.8% | 69.1% | 11.1% |
| records agree on the target coordinate | 68.1% | 68.1% | 2.9% |
| all records within 5 km of the mission's centre | 81.1% | 77.3% | 0.2% |
| records agree on weapon type | 24.5% | 25.2% | 17.3% |
| median target spread (km) | 0 | 0 | 315 |

Mission sizes match (TVD 0.020), and the QA overall accuracy is 0.949. The target is stored
once per mission, and each record says "at the target" or how many km off. With a coordinate
drawn per record, as in dataset 1.0.0, 7.4% of the synthetic missions shared a coordinate and
their records lay a median of 89 km apart.

**Web map** ([`reports/site/`](reports/site/)): `thor site --serve` opens records per H3
hexagon by campaign phase. It is one 0.8 MB PMTiles file, one HTML page and the two map
libraries next to it, so any static host can serve it, with no tile server, CDN or API key.

![Web map of records per hexagon](reports/figures/site_map.png)

**Data documentation**: `thor card` writes a [datasheet](docs/datasheet.md), a
[Hugging Face dataset card](docs/dataset_card.md) and [Croissant metadata](docs/croissant.json)
with the Responsible-AI fields. Every number in them comes from the data and the stage
summaries.

## Configuration

Everything lives in [`config/default.yaml`](config/default.yaml) (seed 42), validated with
pydantic, so typos fail loudly. Overlays: [`config/sample.yaml`](config/sample.yaml),
[`config/fixture.yaml`](config/fixture.yaml) and [`config/long.yaml`](config/long.yaml)
(the Medium model with hours of training, in its own directories). The settings you are most
likely to change:

| key | default | meaning |
| --- | --- | --- |
| `ingest.bbox` | lat 5–25, lon 95–115 | valid coordinate box (zeros are always invalid) |
| `ingest.gaps.*` | 13-month median, 0.35 | gap detection, plus known real declines that are never filled |
| `ingest.gaps.coverage_start` / `documented` | 1965-10-01 / 1967-11 | why a month is short: before the record starts (reported, not filled) or a loss the archive documents |
| `ml.target` | `WEAPONTYPECLASS` | or `MFUNC_DESC` |
| `ml.class_weights` | none, sqrt, balanced | class weightings compared on the validation year; the one with the best macro-F1 is used |
| `ml.ablation_features` | weapon count, mission function, source system | features left out in one extra fit, to show what they add |
| `ml.optuna.reuse` | true | reuse the stored search result (`ml_best_params.json`) while data, features and split are unchanged |
| `tda.max_points` / `max_edge_length_km` | 3,000 / 100 | per-month sample size and Rips threshold |
| `synth.max_training_time` | 20 (min) | laptop cap for MOSTLY AI training |
| `synth.derived_columns` | class and weight from the weapon type | columns that are looked up from the real records, never generated |
| `synth.holdout_months` | September 1966, 68, 70, 72 | recorded months the generator never sees; `thor evaluate` fills them like gaps and compares |
| `fill.impute.targets` | weapon type, coordinates | SQL filter + columns to impute |
| `fill.impute.draws` / `country_check` | 10 / true | generations per imputed record (one is stored, the rest give `impute_agreement` and `impute_spread_km`); keep only coordinates inside the record's country |
| `fill.temporal.max_rows` | 200,000 | safety cap on generated gap records |
| `quality.*` | see the YAML | every data-quality threshold, the duplicate rules, Splink and boundary settings |
| `quality.weights.*` | B-52, 50 tons per aircraft | load-weight checks per source system: trailing zeros, recorded weight against count × unit weight, loads no bomber could carry |
| `quality.cambodia_sites.*` | 1 km, 95% | a site of the Cambodia file is found when a record of the same day lies this close; the share that must be found |
| `quality.glossary_classes` | six bomb classes → BOMB, non-ordnance → SUPPORT | how the derived weapon classes map to the classes of the weapons glossary |
| `quality.fail_on` | `never` | `error` or `warn` makes `thor quality` exit with code 1 |
| `evaluate.*` | see the YAML | masking tasks, methods and designs, the gap backtest, the baseline generators, conformal levels, spatial block size, SDMetrics sample sizes |
| `evaluate.conformal.min_class_rows` / `rolling_months` | 50 / 12 | calibration rows a class needs for a threshold of its own; how many past months the monthly recalibration uses |
| `panel.h3_resolution` / `permutations` | 4 / 9,999 | hexagon size; Gi\* permutations (fine enough p-values for the FDR cut) |
| `panel.forecast.*` | train ≤ 1970, test 1972+ | forecast split, lags, LightGBM settings, k of precision@k |
| `missions.key` | date, mission id, aircraft | what one mission is; `missions.n_missions` (30,000) and `max_training_time` (15 min per table) |
| `missions.target_in_mission` | true | the mission holds the target coordinate and each record says "at the target" or how many km off; false: every record draws its own coordinate |
| `site.zoom_resolutions` | zoom 3 → res 3 ... zoom 8 → res 6 | which H3 resolution the web map draws at each zoom |
| `site.vendor` | true | write MapLibre GL JS and PMTiles JS next to the page at the versions in the YAML (downloaded once); false: the page loads them from unpkg |
| `card.homepage` / `version` | null / 1.1.0 | where the documented data are published, and their version |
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
| evaluation | **MAPIE** | split-conformal prediction sets around the trained LightGBM booster; the per-class and monthly recalibrated thresholds are computed in `evaluate.py` and tested against it |
| | **SDMetrics** | quality, diagnostic and privacy (DCR, disclosure) metrics: a second opinion next to mostlyai-qa |
| | scikit-learn `IterativeImputer`, LightGBM | MICE and MissForest-style baselines for the imputation benchmark |
| spatial statistics | **esda** + **libpysal** | Getis-Ord Gi\* (permutation inference, kept simulations) and Moran's I |
| | **polars-h3** | H3 cells, neighbours, parents and boundaries inside Polars expressions |
| web map | **pmtiles** + **mapbox-vector-tile** | vector tiles in one file that any static host can serve with range requests |
| | MapLibre GL JS + PMTiles JS | the page's renderer; both files are written next to the page at fixed versions, so the map needs no CDN and no API key |
| data documentation | **mlcroissant** | builds and validates Croissant metadata with the Responsible-AI fields |
| release | **huggingface_hub** | creates the dataset repository and uploads the checked files |
| CLI / config / logs | Typer, OmegaConf + pydantic, loguru + rich | small, typed, readable |

Where a library's current API forced a workaround (giotto-tda vs scikit-learn and plotly,
lonboard and contextily changes, the MOSTLY AI local server binding), the change and the reason
are in [`docs/methodology.md`](docs/methodology.md#15-deviations-from-the-brief).

## Repository layout

```text
config/            default.yaml, sample.yaml, fixture.yaml, long.yaml, phases.yaml,
                   weapon_classes.yaml, references.yaml
src/thor_synth/    cli, config, io, stages (the stage list), geo (distances, country borders),
                   ingest, quality, describe, ml, tda, panel, maps, synth, missions, fill,
                   baselines (two trivial generators), evaluate, webmap, card, release, plotting
notebooks/         01_eda, 02_tda, 03_synthetic (thin: everything is imported from src)
tests/             2,000-row fake fixture (+ generator script, also for the 47-column public
                   layout) and pytest suites
docs/              schema.md (generated at ingest), methodology.md, datasheet.md,
                   dataset_card.md, croissant.json (generated by `thor card`)
reports/           markdown reports, tables and figures from the full-data run
scripts/           fetch_data.py (public input and reference files), measure.py
                   (runtime/memory), compare_generators.py (scores against training time
                   across profiles), run_notebooks.py
data/              raw/, interim/, processed/ (git-ignored)
```

## Tests and CI

```bash
uv run pytest            # fast suite on the fixture (~6 min on the laptop); no MOSTLY AI training
uv run pytest -m slow    # only the slow tests: tiny MOSTLY AI runs, one and two tables, locally
uv run ruff check . && uv run ruff format --check .
```

The tests cover:

* the CSV sanitiser, schema inference, date parsing and quarantine, the coordinate box, the
  partition manifest and gap detection;
* the **stage markers**: a changed config key, YAML table or upstream stage rebuilds exactly
  the stages that depend on it; a partial fill and a failed evaluation are never recorded as
  done; a changed classifier re-evaluates the generator without training it again;
* the **public 47-column layout**: the same fake rows written with the public file's header
  go through ingest, the audit, the statistics, the classifier and the fill;
* campaign-phase assignment and validation, and the weapon-class rules (Polars expression vs
  Python twin);
* the tonnage proxy, ML feature encoding, TDA, maps, the model-frame round trip, and report
  tables that come out in the same row order on every run;
* the **classifier**: class weights on known counts, a rare class that only the weighted fit
  finds, and a stored search result that is used again only for the same data and features;
* the **looked-up columns**: the generator is asked for the weapon type only, class and
  weight come from the real mapping, and no imputed or rebalanced row contradicts its type;
* the **draws**: every seed row comes back once per draw, the stored draw is the first one
  inside the recorded country, and no coordinate is stored when none is;
* the filled-store **invariants**: originals unchanged value for value, counts add up across
  views, imputed copies change only their filled columns, and temporal rows land in flagged
  gaps;
* every **data-quality check, by fault injection**: each check passes on a clean copy of the
  fixture and must report exactly the rows of a defect planted on purpose (a dropped column,
  an impossible coordinate, a placeholder count, a clock time of `2575`, a copy from another
  source system, a 100 m near-duplicate for Splink, a target in the wrong country of a fake
  border file, a missing source-month, a source system whose load weights are ten times too
  heavy, a bomber with a load it could not carry, a glossary with a doubled count, a sites
  file a day late or three km off, ...); published record counts and tonnage are compared on
  the stated subset and years only; the glossaries are read as the public files are written
  (bare carriage returns, `F-4` for `F4`);
* the **evaluation** metrics on hand-computed values, and each baseline on a planted signal
  (LightGBM must recover a column the others determine and stop at its best round, MICE a
  linear coordinate); the gap backtest must never let the generator see the months it hides;
  SDMetrics must run under pandas 3; the conformance check must flag a defect a generator
  invents, and the tonnage comparison must show which aircraft a tonnage shortfall comes from;
* the **conformal sets**: MAPIE must reach its nominal coverage on a toy problem, the
  project's own thresholds must give the same sets as MAPIE, a threshold per class must cover
  a rare class that the common threshold misses, and monthly recalibration must follow a
  planted drift;
* the **panels**: PRIO-GRID ids against known cells, Gi\* on a planted hotspot and on a
  sparse surface (no cold spots from ties), Moran's I on random vs smooth surfaces, the
  Poisson CRPS and interval score on hand-computed values, a forecast that must beat
  persistence on an autoregressive panel and may only use past months;
* the **two-table generator**: coherence, spread and size measures on planted missions, the
  shuffled baseline, the column assignment, the split by mission, and the round trip from
  record coordinates to "at the target or so many km off" and back (a stub generator keeps
  these fast);
* the **web map and data documentation**: tile maths against the slippy-map formula, a
  hexagon on every tile it touches, byte ranges from the local server, the two map libraries
  written next to the page, valid YAML in the dataset card, and Croissant records read back
  through `mlcroissant`;
* the **release**: the yearly files hold exactly the filled store plus `coord_precision_m`
  (set for recorded coordinates only), the checks catch a dropped row, a wrong month, a
  local path and a wrong licence, and the upload (against a fake Hub)
  creates a private repository and never uploads into a public one without `--public`.

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs ruff and the fast
tests on Linux and Windows for every push and pull request, and once a week. A second job runs
the whole pipeline on the fixture with a real (tiny) MOSTLY AI training, then checks with
`thor status --check` that every stage is up to date and that a second run rebuilds nothing.

## Publishing

Nothing in this repository publishes by itself. The pieces are in place, and each step below
is the owner's decision:

1. **Default branch and tag.** The work is on `feat/pipeline`; create `main` from it, make it
   the default branch, and tag the commit whose reports you want cited (`v0.1.0` matches
   `pyproject.toml` and `CITATION.cff`).
2. **Web map on GitHub Pages.** Run `thor site`, commit `reports/site/`, then in the
   repository settings set Pages → Source to "GitHub Actions" and add the Actions variable
   `PAGES_ENABLED = true`. [`pages.yml`](.github/workflows/pages.yml) deploys the folder as
   it is on every change to it; until then the workflow does nothing.
3. **A DOI.** Switch the repository on in Zenodo before publishing a GitHub release; Zenodo
   reads `CITATION.cff`. Add the DOI there afterwards.
4. **The data.** `uv run hf auth login`, set `release.repo_id` (default: your user name and
   `card.name`) and `card.homepage` to the dataset's address, run `thor card` and
   `thor release` again so the card names its home, look at
   `data/processed/release/thor-vietnam-filled/`, then `thor release --push`. The repository
   is created private; `--public` is a separate, explicit step.

## Limitations and ethics

* **Not for UXO or safety decisions.** THOR records what was *reported*: target coordinates
  are mission-planning or reported locations with unknown error, and many are missing or wrong.
  Their format alone limits them to between 10 m and 1.9 km, and three in ten are written
  more coarsely than that.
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
  * the tonnage proxy is a lower bound, and synthetic rows carry about 40% less of it per
    record than real rows, because B-52 loads are not reproduced;
  * the TDA result is negative for forecasting, and the cell-level forecast loses to
    last month's value on absolute error, CRPS and interval score;
  * a generated month resembles the real month *less* than records copied from the two
    neighbouring months do (the gap backtest), and the volume a gap is filled to can be far
    off when the month was unusual (half the real count for September 1968);
  * an imputed coordinate is a draw for the region, not a location: on hidden real
    coordinates the median error is well over 100 km;
  * Gi\* hotspots and the web map count recorded target coordinates, so they show where the
    surviving records place targets as much as where bombs fell;
  * TSTR shows what a model trained on synthetic data loses compared with real data;
  * conformal sets keep their promise, on average or per class, only for rows like the
    calibration rows; calibrated on 1971, no variant keeps it for every class in 1972–75;
  * MOSTLY AI training on a CPU is capped (20 minutes for `thor synth`, 15 minutes per table
    for `thor synth-missions`), so the generators are not tuned to convergence.
    [`config/long.yaml`](config/long.yaml) trains a larger model to convergence in its own
    directories (3.5 hours), and `scripts/compare_generators.py` sets the two side by side:
    QA accuracy rises from 92.4% to 94.9% and the TSTR share from 68% to 79%. The fill and
    the released files were not rebuilt with that generator.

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
