---
pretty_name: "THOR Vietnam: cleaned, quality-checked records with flagged gap filling"
license: cc-by-4.0
language:
- en
size_categories:
- 1M<n<10M
task_categories:
- tabular-classification
tags:
- history
- geospatial
- synthetic-data
- data-quality
configs:
- config_name: default
  data_files:
  - split: train
    path: "thor_filled/**/*.parquet"
---
# THOR Vietnam: cleaned, quality-checked records with flagged gap filling

> **Not for operational use.** Not for unexploded-ordnance (UXO) clearance, demining, or any real-world targeting or safety decision. Data: USAF Theater History of Operations Reports (THOR), Vietnam, published on data.mil.

4,670,420 original THOR Vietnam records (1965-06-01 to 1975-12-09), cleaned and typed, plus 229,082 synthetic rows that are flagged on every row (`is_synthetic`, `fill_mode`, `filled_columns`). Original rows are never modified. Built with the open-source `thor-vietnam-synth` pipeline; the synthetic rows come from a MOSTLY AI generator trained locally (no data left the machine).

## Loading

```python
import polars as pl

lf = pl.scan_parquet("thor_filled/**/*.parquet", hive_partitioning=True)
real = lf.filter(~pl.col("is_synthetic"))  # original records only
# best estimate: originals without an imputed copy, imputed copies, gap records
augmented = lf.filter(
    (~pl.col("is_synthetic") & ~pl.col("has_imputed_version"))
    | pl.col("fill_mode").is_in(["impute", "temporal_gap"])
)
```

## Rows

| subset | rows |
|---|---:|
| original records | 4,670,420 |
| synthetic, `impute` | 95,944 |
| synthetic, `rebalance` | 20,000 |
| synthetic, `temporal_gap` | 113,138 |
| total | 4,899,502 |

`impute` rows are copies of an original record with the missing values generated (`source_record_id` points to it, and the original has `has_imputed_version = true`). `temporal_gap` rows fill months the source systems under-recorded. `rebalance` rows exist for machine-learning experiments only. Leave them out of any statistic.

## Quality

`datasheet.md` sums up the data-quality audit and the imputation benchmark; the pipeline's `reports/data_quality.md` (duplicates, coverage, validity, consistency) and `reports/evaluation.md` (imputation accuracy, conformal coverage, SDMetrics) have the details. In short: synthetic values are plausible draws, not recovered truth.

## Columns

THOR source columns keep the names and values of the `THOR_Vietnam_7_31_2013` export (after typing and cleaning); the columns this pipeline adds or relies on are described.

| column | type | description |
|---|---|---|
| `RECORD_ID` | Int64 | 0-based line number in the sanitised CSV; stable record key |
| `SOURCERECORD` | String | THOR source column |
| `SOURCEID` | String | THOR source column |
| `MSNDATE` | Date | mission date |
| `CONFLICT` | String | THOR source column |
| `THEATER` | String | THOR source column |
| `COUNTRYFLYINGMISSION` | String | country flying the mission |
| `MILSERVICE` | String | military service flying the mission |
| `NUMBEREDAIRFORCE` | String | THOR source column |
| `AIRFORCEGROUP` | String | THOR source column |
| `AIRFORCESQDN` | String | THOR source column |
| `UNIT` | String | flying unit |
| `CALLSIGN` | String | mission callsign |
| `AIRCRAFT_ORIGINAL` | String | THOR source column |
| `AIRCRAFT_ROOT` | String | aircraft type (root designation) |
| `MISSIONID` | String | mission number (reused across units and days) |
| `MFUNC` | String | THOR source column |
| `MFUNC_DESC` | String | mission function |
| `SERVICESUPPORTED` | String | THOR source column |
| `OPERATIONSUPPORTED` | String | THOR source column |
| `TAKEOFFLOCATION` | String | take-off base |
| `TAKEOFFLATDEG` | String | THOR source column |
| `TAKEOFFLATDECIMAL` | String | THOR source column |
| `TAKEOFFLATDD_DDD` | Float64 | THOR source column |
| `TAKEOFFLONDEG` | String | THOR source column |
| `TAKEOFFLONDECIMAL` | String | THOR source column |
| `TAKEOFFLONDDD_DDD` | Float64 | THOR source column |
| `FLTHOURS` | Int64 | THOR source column |
| `NUMOFACFT` | Int64 | number of aircraft |
| `TGTPRIORITY` | String | THOR source column |
| `TGTLOCATIONNAME` | String | THOR source column |
| `TGTLATDEG_IND60` | String | THOR source column |
| `TGTLATDECIMAL_IND60` | String | THOR source column |
| `TGTLATDD_DDD_IND60` | Float64 | THOR source column |
| `TGTLONDEG_IND60` | String | THOR source column |
| `TGTLONDECIMAL_IND60` | String | THOR source column |
| `TGTLONDDD_DDD_IND60` | Float64 | THOR source column |
| `TGTORIGCOORDS` | String | THOR source column |
| `TGTORIGCOORDSFORMAT` | String | THOR source column |
| `TGTORIGCOORDSPRECISION` | String | THOR source column |
| `TGTCOUNTRY` | String | target country as recorded |
| `TGTTYPE` | String | target type as recorded |
| `TGTID` | String | THOR source column |
| `TGTINDUSTRY` | String | THOR source column |
| `TGTCONTROL` | String | THOR source column |
| `TGTWEATHER` | String | THOR source column |
| `TGTCLOUDCOVER` | String | THOR source column |
| `TGTCLOUDBASE` | String | THOR source column |
| `WEAPONTYPE` | String | weapon type |
| `NUMWEAPONSLOADED` | Int64 | THOR source column |
| `NUMWEAPONSJETTISONED` | Int64 | THOR source column |
| `NUMWEAPONSRETURNED` | Int64 | THOR source column |
| `NUMWEAPONSDELIVERED` | Int64 | number of weapons delivered |
| `WEAPONSLOADEDWEIGHT` | Int64 | THOR source column |
| `WEAPONSJETTISONEDWEIGHT` | Int64 | THOR source column |
| `WEAPONSRETURNEDWEIGHT` | Int64 | THOR source column |
| `WEAPONSDELIVEREDWEIGHT` | Int64 | THOR source column |
| `DELIVERYTACTIC` | String | THOR source column |
| `SIGHTINGNAVMETHOD` | String | THOR source column |
| `RELEASEFLTSPEED` | String | THOR source column |
| `RELEASEALTITUDE` | String | THOR source column |
| `PERIODOFDAY` | String | period of day code |
| `TIMEONTARGET` | String | time on target (HHMM) |
| `TIMEOFFTARGET` | String | THOR source column |
| `WEAPONIMPACT` | String | THOR source column |
| `RESULTSBDA` | String | THOR source column |
| `COMMENTS` | String | THOR source column |
| `SORTIEDUPLICATE` | String | THOR source column |
| `VISIBILITY` | String | THOR source column |
| `KMLLATDEGDECIMAL` | Float64 | THOR source column |
| `KMLLONDEGDECIMAL` | Float64 | THOR source column |
| `KMLDATETIME` | String | THOR source column |
| `ADDITIONALINFO` | String | THOR source column |
| `ID` | Int64 | THOR source column |
| `TGTLATROUNDPT25` | Float64 | THOR source column |
| `TGTLONROUNDPT25` | Float64 | THOR source column |
| `GUNMISSILEBOMBTYPE` | Int64 | THOR source column |
| `TGTLATROUNDPT125` | Float64 | THOR source column |
| `TGTLONROUNDPT125` | Float64 | THOR source column |
| `WEAPONTYPEWEIGHT` | Int64 | unit weight of the weapon type, pounds |
| `TGTLATDEG_WGS84` | String | THOR source column |
| `TGTLATDECIMAL_WGS84` | String | THOR source column |
| `TGTLATDD_DDD_WGS84` | Float64 | target latitude, decimal degrees, WGS84 |
| `TGTLONDEG_WGS84` | String | THOR source column |
| `TGTLONDECIMAL_WGS84` | String | THOR source column |
| `TGTLONDDD_DDD_WGS84` | Float64 | target longitude, decimal degrees, WGS84 |
| `is_valid_coord` | Boolean | target lat/lon present, non-zero and inside the SE-Asia bounding box |
| `campaign_phase` | String | campaign phase id from config/phases.yaml |
| `WEAPONTYPECLASS` | String | weapon class derived from WEAPONTYPE (config/weapon_classes.yaml) |
| `is_synthetic` | Boolean | true for rows made by the generator (thor fill); false for original records |
| `fill_mode` | String | impute, temporal_gap or rebalance for synthetic rows; null for original records |
| `filled_columns` | String | comma-separated columns whose values came from the generator |
| `source_record_id` | Int64 | for imputed copies: RECORD_ID of the original record that was copied |
| `has_imputed_version` | Boolean | true for original records that have an imputed synthetic copy |
| `impute_draws` | Int16 | imputed copies: how many generations of the record the two columns below compare |
| `impute_agreement` | Float32 | imputed copies: share of the other generations with the same imputed categorical values as the stored one (1 = the generator always gave this value) |
| `impute_spread_km` | Float32 | imputed copies with a generated coordinate: median distance (km) from the stored coordinate to those of the other generations |

## Licence and citation

- **Licence.** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for this dataset: the cleaning, derived columns, quality flags, synthetic rows and documentation.
- **Source records.** THOR is a US Government work (17 U.S.C. § 105), in the public domain in the United States; the licence adds no restriction to the original records.
- **Credit.** USAF Theater History of Operations Reports (THOR), Vietnam, published on data.mil; and this dataset (Dataset version 1.1.0, built with thor-vietnam-synth 0.1.0).
- **Code.** The `thor-vietnam-synth` pipeline that builds it is MIT-licensed.
