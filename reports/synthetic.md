# Synthetic THOR records

> **Synthetic records are statistical artefacts, not historical facts.** They mimic the joint distribution of the recorded data and inherit its biases. They must **not** be used for unexploded-ordnance (UXO) survey or clearance, or for any real-world targeting or safety decision. Every synthetic row carries `is_synthetic = true`.

## 1. Synthetic sample (`thor synth`)

A MOSTLY AI TabularARGN generator (`MOSTLY_AI/Small`, **local mode**, no API key) was trained on 159,997 records (a proportional stratified sample of the processed data): 21.9 min wall-clock including data analysis and encoding (the training step itself is capped at 20.0 min). 159,997 synthetic records were generated in 73 s. 39,999 real records were held out for the QA reference and the TSTR evaluation.

Modelled columns: `year` (TABULAR_CATEGORICAL), `month` (TABULAR_CATEGORICAL), `day` (TABULAR_CATEGORICAL), `campaign_phase` (TABULAR_CATEGORICAL), `TGTCOUNTRY` (TABULAR_CATEGORICAL), `TGTTYPE` (TABULAR_CATEGORICAL), `AIRCRAFT_ROOT` (TABULAR_CATEGORICAL), `MILSERVICE` (TABULAR_CATEGORICAL), `SOURCERECORD` (TABULAR_CATEGORICAL), `WEAPONTYPE` (TABULAR_CATEGORICAL), `PERIODOFDAY` (TABULAR_CATEGORICAL), `MFUNC_DESC` (TABULAR_CATEGORICAL), `NUMWEAPONSDELIVERED` (TABULAR_NUMERIC_AUTO), `LATLON` (TABULAR_LAT_LONG). Never generated, but looked up in the real records from the column they are a function of: `WEAPONTYPECLASS` (from `WEAPONTYPE`), `WEAPONTYPEWEIGHT` (from `WEAPONTYPE`).

| Check | Value |
|---|---|
| Overall accuracy (mostlyai-qa, 1 - TVD averaged over uni/bi/trivariate) | 92.4% |
| ... reference: training vs holdout (max achievable) | 98.7% |
| Univariate / bivariate accuracy | 96.1% / 92.7% |
| Discriminator AUC, training vs synthetic (0.5 = indistinguishable) | 0.673 |
| DCR share (synthetic rows closer to training than to holdout; ~0.5 = no copying) | 0.512 |
| Identical matches to training rows (IMS) / training vs holdout reference | 0.1% / 0.3% |
| Campaign phase consistent with the generated date | 97.1% |
| Records dated in a month with no real record (year, month and day are modelled separately) | 0.05% (86 records) |
| Valid coordinates, real vs synthetic | 75.4% vs 79.4% |
| TRTR macro-F1 / balanced accuracy (real holdout) | 0.539 / 0.509 |
| TSTR macro-F1 / balanced accuracy (real holdout) | 0.369 / 0.354 |
| TSTR / TRTR macro-F1 | 0.685 |

Full QA report (HTML, written locally by `thor synth`; too large to commit): [`synthetic_qa.html`](synthetic_qa.html)

![marginals](figures/synth_marginals.png)

![tstr](figures/synth_tstr.png)

![density](figures/density_real_vs_synthetic.png)

## 2. Gap filling (`thor fill`)

Store: `../data/processed/thor_filled` (126 partitions). 4,670,420 original rows are kept unchanged (`is_synthetic = false`). Synthetic rows by mode: `impute` 95,944, `temporal_gap` 113,138, `rebalance` 20,000. The *augmented* view (originals without an imputed copy + imputed copies + temporal-gap rows) has 4,783,558 rows.

Select subsets with `thor_synth.io.view(scan_filled(cfg), 'real' | 'augmented' | 'synthetic')`, or rebuild the descriptive charts on a view with `thor describe --view augmented`.

Invariant checks: original_rows_preserved OK, one_copy_per_imputed_record OK, augmented_adds_up OK, total_adds_up OK, record_ids_unique OK, synthetic_rows_fully_flagged OK, draw_columns_on_imputed_copies_only OK, derived_columns_follow_their_source OK.

### (a) Imputation

| Target | Filter | Imputed columns | Matching records | Selected (cap) | Imputed copies | Non-null after (%) |
|---|---|---|---|---|---|---|
| missing_weapon_class | `WEAPONTYPECLASS IS NULL AND NUMWEAPONSDELIVERED > 0` | WEAPONTYPECLASS, WEAPONTYPE, WEAPONTYPEWEIGHT | 496,022 | 49,999 | 49,999 | WEAPONTYPECLASS 100.0, WEAPONTYPE 100.0, WEAPONTYPEWEIGHT 100.0 |
| invalid_coords | `NOT is_valid_coord AND TGTCOUNTRY IS NOT NULL` | LATLON | 950,866 | 50,003 | 45,954 | TGTLATDD_DDD_WGS84 100.0, TGTLONDDD_DDD_WGS84 100.0; valid coordinates 100.0 |

Each imputed copy keeps every other column of its source record (`source_record_id`). Only the null values of the listed columns are generated, conditional on the known ones.

Every record was generated 10 times. One draw is stored, so the imputed values keep the spread of the generator. The other draws say how sure it was: `impute_agreement` is the share of them with the same categorical values as the stored draw, `impute_spread_km` the median distance of their coordinates from the stored one.

| Target | Mean agreement | Median spread (km) |
|---|---|---|
| missing_weapon_class | 0.30 | - |
| invalid_coords | - | 277.1 |

`invalid_coords`: a generated coordinate is stored only if it falls in the record's `TGTCOUNTRY` (same test and tolerance as `thor quality`). Of 50,003 records, the first draw passed for 46.30% (23,149 records); within 10 draws 45,954 got a coordinate, and 4,049 were left without one.

### (b) Temporal gaps

Generated 113,138 records for the flagged gaps (scale factor 1.000; 1.0 = the full deficit, smaller when capped by `fill.temporal.max_rows`).

| Gap | Why it is short | Observed | Expected | Generated | Observed + generated / expected |
|---|---|---|---|---|---|
| 1965-10 LAOS | far below the neighbouring months | 1,170 | 6,303 | 5,133 | 1.00 |
| 1966-08 LAOS | far below the neighbouring months | 1,198 | 5,012 | 3,814 | 1.00 |
| 1966-09 LAOS | far below the neighbouring months | 1,587 | 5,012 | 3,425 | 1.00 |
| 1967-11 (all countries) | a primary source reports the records as lost | 587 | 50,754 | 50,168 | 1.00 |
| 1968-11 NORTH VIETNAM | far below the neighbouring months | 1,713 | 10,600 | 8,888 | 1.00 |
| 1969-03 (all countries) | far below the neighbouring months | 12,937 | 48,763 | 35,826 | 1.00 |
| 1969-11 NORTH VIETNAM | far below the neighbouring months | 652 | 1,878 | 1,226 | 1.00 |
| 1969-12 NORTH VIETNAM | far below the neighbouring months | 544 | 1,878 | 1,334 | 1.00 |
| 1971-08 NORTH VIETNAM | far below the neighbouring months | 304 | 1,018 | 714 | 1.00 |
| 1972-03 NORTH VIETNAM | far below the neighbouring months | 669 | 3,278 | 2,610 | 1.00 |

**Reported, not filled.** The record starts on 1965-10-01 (NARA Reference Information Paper 90, part III: the Combat Air Activities File (CACTA) describes missions flown between October 1965 and December 1970). Flagged months before that date are outside the record, so nothing is generated for them: 1965-07 (1 records), 1965-08 (1 records), 1965-09 (2 records). Set `ingest.gaps.fill_out_of_coverage: true` to fill them anyway.

### (c) Rebalancing (ML augmentation demo, not part of the augmented view)

| Class | Real records | Generated |
|---|---|---|
| GUIDED_BOMB | 1,101 | 7,182 |
| OTHER_BOMB | 3,561 | 6,783 |
| MINE | 8,165 | 6,035 |

Their dates are generated, not seeded: 0.05% (10 records) fall in months without any real record.

LightGBM on the synth training split, evaluated on the real holdout: macro-F1 0.534 (real only) vs 0.502 (real + rebalancing rows); balanced accuracy 0.506 vs 0.530. Per-class details: `tables/fill_rebalance_effect.json`.

![monthly](figures/fill_monthly_real_vs_augmented.png)

![gaps](figures/fill_gaps.png)

![gap_month](figures/density_gap_fill.png)

![imputed_classes](figures/fill_imputed_classes.png)

![imputed_coords](figures/density_imputed_coords.png)

### Limitations

* The generator learns from the recorded data, including its biases. It cannot recover what was never recorded: a filled gap shows what a *typical* month would have looked like, not what happened.
* Expected volumes come from a rolling median. Real operational changes (pauses, surges) are excluded through `ingest.gaps.ignore` only where they are configured.
* Imputed coordinates are plausible locations for a record's context, not reconstructed targets. **Never use them for UXO survey, clearance or any safety decision.**

