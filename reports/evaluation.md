# Evaluation

How well do the imputations recover hidden values, how honest are the classifier's uncertainty estimates, and how close are the synthetic rows to the real ones? Data: USAF Theater History of Operations Reports (THOR), Vietnam, published on data.mil. **The synthetic and filled data must not be used for unexploded-ordnance clearance or any real-world targeting or safety decision.**

| part | status | seconds |
|---|---|---|
| imputation | done | 404.9 |
| conformal | done | 19.6 |
| spatial_cv | done | 261.5 |
| sdmetrics | done | 122.8 |
| conformance | done | 6.9 |
| integrity | done | 1.9 |

## Imputation: masked holdout values

*Result kept from an earlier run (this run used `--only` for other parts).*

Real holdout rows (never seen by the generator) with a known value; the hidden columns are set to null, imputed and compared with the truth (5,000 rows per task; baselines learn from 50,000 training rows). Accuracy and macro-F1 score row-by-row recovery; TVD (total variation distance) scores whether the imputed values have the right *distribution*, which matters more for statistics on the filled data. A low TVD with a modest accuracy is what a good generative imputer should show: plausible values, not the single most likely one.

| task | method | n | accuracy | macro_f1 | tvd | median_km | p90_km | share_within_km | seconds | note |
|---|---|---|---|---|---|---|---|---|---|---|
| WEAPONTYPECLASS | mode | 5000 | 0.421 | 0.059 | 0.579 |  |  |  | 0.060 |  |
| WEAPONTYPECLASS | hot_deck | 5000 | 0.428 | 0.252 | 0.033 |  |  |  | 0.080 |  |
| WEAPONTYPECLASS | lightgbm | 5000 | 0.726 | 0.499 | 0.064 |  |  |  | 91.020 |  |
| WEAPONTYPECLASS | mice |  |  |  |  |  |  |  |  | not applicable to a categorical column |
| WEAPONTYPECLASS | mostly_ai | 5000 | 0.505 | 0.302 | 0.063 |  |  |  | 64.830 |  |
| LATLON | mode | 5000 |  |  |  | 232 | 611 | 0.015 | 0.020 |  |
| LATLON | hot_deck | 5000 |  |  |  | 209 | 636 | 0.081 | 0.030 |  |
| LATLON | lightgbm | 5000 |  |  |  | 108 | 299 | 0.072 | 5.750 |  |
| LATLON | mice | 5000 |  |  |  | 175 | 373 | 0.022 | 4.180 |  |
| LATLON | mostly_ai | 5000 |  |  |  | 153 | 541 | 0.067 | 38.110 |  |
| TGTTYPE | mode | 5000 | 0.252 | 0.004 | 0.748 |  |  |  | 0.050 |  |
| TGTTYPE | hot_deck | 5000 | 0.258 | 0.084 | 0.133 |  |  |  | 0.090 |  |
| TGTTYPE | lightgbm | 5000 | 0.489 | 0.110 | 0.169 |  |  |  | 73.970 |  |
| TGTTYPE | mice |  |  |  |  |  |  |  |  | not applicable to a categorical column |
| TGTTYPE | mostly_ai | 5000 | 0.291 | 0.090 | 0.070 |  |  |  | 40.250 |  |
| MFUNC_DESC | mode | 5000 | 0.224 | 0.006 | 0.776 |  |  |  | 0.140 |  |
| MFUNC_DESC | hot_deck | 5000 | 0.452 | 0.221 | 0.081 |  |  |  | 0.070 |  |
| MFUNC_DESC | lightgbm | 5000 | 0.735 | 0.291 | 0.094 |  |  |  | 46.630 |  |
| MFUNC_DESC | mice |  |  |  |  |  |  |  |  | not applicable to a categorical column |
| MFUNC_DESC | mostly_ai | 5000 | 0.584 | 0.302 | 0.038 |  |  |  | 38.280 |  |

![Imputation accuracy](figures/eval_imputation.png)

Holdout values are missing *completely at random* here (we hid them); the values `thor fill` imputes are missing for a reason (a source system that did not record them), so these scores are an upper bound on the accuracy there. Coordinates count as near within 25 km.

## Conformal prediction sets (MAPIE)

*Result kept from an earlier run (this run used `--only` for other parts).*

The `thor ml` classifier (WEAPONTYPECLASS) gives a *set* of classes per row that should contain the true class with the stated confidence. Calibrated on 68,572 rows from 1971 that the model never saw, tested on 131,425 rows from 1972 on (point macro-F1 0.270). The random split shuffles the same rows, which makes calibration and test exchangeable, the assumption conformal guarantees rest on. The gap between the two rows is the cost of drift.

| split | score | confidence | n | coverage | mean_set_size | singleton_share | empty_share |
|---|---|---|---|---|---|---|---|
| time (1971 -> 1972+) | lac | 0.800 | 131,425 | 0.817 | 1.230 | 0.797 | 0.000 |
| time (1971 -> 1972+) | lac | 0.900 | 131,425 | 0.888 | 1.829 | 0.580 | 0.000 |
| time (1971 -> 1972+) | lac | 0.950 | 131,425 | 0.945 | 2.436 | 0.483 | 0.000 |
| random (same rows, shuffled) | lac | 0.800 | 99,999 | 0.799 | 1.220 | 0.802 | 0.000 |
| random (same rows, shuffled) | lac | 0.900 | 99,999 | 0.900 | 2.027 | 0.518 | 0.000 |
| random (same rows, shuffled) | lac | 0.950 | 99,999 | 0.950 | 2.616 | 0.439 | 0.000 |
| time (1971 -> 1972+) | aps | 0.800 | 131,425 | 0.868 | 1.699 | 0.613 | 0.000 |
| time (1971 -> 1972+) | aps | 0.900 | 131,425 | 0.921 | 2.233 | 0.527 | 0.000 |
| time (1971 -> 1972+) | aps | 0.950 | 131,425 | 0.960 | 2.913 | 0.266 | 0.000 |
| random (same rows, shuffled) | aps | 0.800 | 99,999 | 0.874 | 1.800 | 0.563 | 0.000 |
| random (same rows, shuffled) | aps | 0.900 | 99,999 | 0.934 | 2.462 | 0.459 | 0.000 |
| random (same rows, shuffled) | aps | 0.950 | 99,999 | 0.970 | 3.274 | 0.154 | 0.000 |

![Coverage by year](figures/eval_conformal_coverage.png)

### Coverage by test year

| score | confidence | year | n | coverage | mean_set_size | empty_share | singleton_share |
|---|---|---|---|---|---|---|---|
| lac | 0.800 | 1972 | 76,400 | 0.766 | 1.311 | 0.000 | 0.727 |
| lac | 0.800 | 1973 | 32,143 | 0.850 | 1.161 | 0.000 | 0.860 |
| lac | 0.800 | 1974 | 17,413 | 0.950 | 1.031 | 0.000 | 0.969 |
| lac | 0.800 | 1975 | 5469 | 0.921 | 1.133 | 0.000 | 0.867 |
| lac | 0.900 | 1972 | 76,400 | 0.853 | 2.096 | 0.000 | 0.460 |
| lac | 0.900 | 1973 | 32,143 | 0.924 | 1.646 | 0.000 | 0.681 |
| lac | 0.900 | 1974 | 17,413 | 0.958 | 1.169 | 0.000 | 0.859 |
| lac | 0.900 | 1975 | 5469 | 0.937 | 1.275 | 0.000 | 0.767 |
| lac | 0.950 | 1972 | 76,400 | 0.934 | 2.841 | 0.000 | 0.366 |
| lac | 0.950 | 1973 | 32,143 | 0.957 | 2.130 | 0.000 | 0.562 |
| lac | 0.950 | 1974 | 17,413 | 0.971 | 1.496 | 0.000 | 0.775 |
| lac | 0.950 | 1975 | 5469 | 0.951 | 1.575 | 0.000 | 0.715 |
| aps | 0.800 | 1972 | 76,400 | 0.833 | 1.923 | 0.000 | 0.504 |
| aps | 0.800 | 1973 | 32,143 | 0.894 | 1.540 | 0.000 | 0.710 |
| aps | 0.800 | 1974 | 17,413 | 0.954 | 1.157 | 0.000 | 0.854 |
| aps | 0.800 | 1975 | 5469 | 0.928 | 1.244 | 0.000 | 0.785 |
| aps | 0.900 | 1972 | 76,400 | 0.901 | 2.600 | 0.000 | 0.393 |
| aps | 0.900 | 1973 | 32,143 | 0.942 | 1.953 | 0.000 | 0.649 |
| aps | 0.900 | 1974 | 17,413 | 0.962 | 1.361 | 0.000 | 0.822 |
| aps | 0.900 | 1975 | 5469 | 0.951 | 1.519 | 0.000 | 0.738 |
| aps | 0.950 | 1972 | 76,400 | 0.951 | 3.321 | 0.000 | 0.193 |
| aps | 0.950 | 1973 | 32,143 | 0.971 | 2.611 | 0.000 | 0.307 |
| aps | 0.950 | 1974 | 17,413 | 0.982 | 1.989 | 0.000 | 0.407 |
| aps | 0.950 | 1975 | 5469 | 0.954 | 1.940 | 0.000 | 0.610 |

### Coverage by true class (time split)

| score | confidence | class | n | coverage | mean_set_size | empty_share | singleton_share |
|---|---|---|---|---|---|---|---|
| lac | 0.900 | CLUSTER | 7003 | 0.616 | 3.301 | 0.000 | 0.056 |
| lac | 0.900 | GP_BOMB | 38,450 | 1.000 | 2.042 | 0.000 | 0.416 |
| lac | 0.900 | GUIDED_BOMB | 265 | 0.004 | 3.581 | 0.000 | 0.064 |
| lac | 0.900 | GUN | 4642 | 0.450 | 1.855 | 0.000 | 0.539 |
| lac | 0.900 | INCENDIARY | 2837 | 0.361 | 2.386 | 0.000 | 0.299 |
| lac | 0.900 | MINE | 109 | 0.000 | 3.073 | 0.000 | 0.101 |
| lac | 0.900 | MISSILE | 8147 | 0.960 | 3.526 | 0.000 | 0.000 |
| lac | 0.900 | NON_ORDNANCE | 62,703 | 0.981 | 1.156 | 0.000 | 0.871 |
| lac | 0.900 | OTHER_BOMB | 519 | 0.000 | 3.626 | 0.000 | 0.004 |
| lac | 0.900 | ROCKET | 6750 | 0.221 | 2.814 | 0.000 | 0.269 |
| aps | 0.900 | CLUSTER | 7003 | 0.775 | 4.109 | 0.000 | 0.021 |
| aps | 0.900 | GP_BOMB | 38,450 | 1.000 | 2.559 | 0.000 | 0.332 |
| aps | 0.900 | GUIDED_BOMB | 265 | 0.004 | 4.147 | 0.000 | 0.023 |
| aps | 0.900 | GUN | 4642 | 0.606 | 2.447 | 0.000 | 0.426 |
| aps | 0.900 | INCENDIARY | 2837 | 0.869 | 3.442 | 0.000 | 0.000 |
| aps | 0.900 | MINE | 109 | 0.000 | 4.330 | 0.000 | 0.018 |
| aps | 0.900 | MISSILE | 8147 | 0.994 | 4.533 | 0.000 | 0.000 |
| aps | 0.900 | NON_ORDNANCE | 62,703 | 0.984 | 1.289 | 0.000 | 0.842 |
| aps | 0.900 | OTHER_BOMB | 519 | 0.000 | 4.243 | 0.000 | 0.000 |
| aps | 0.900 | ROCKET | 6750 | 0.314 | 3.494 | 0.000 | 0.228 |

## Spatial cross-validation

99,995 labelled rows with coordinates in 127 blocks of 1° x 1°; 5 folds, 300 rounds, parameters from thor ml (tuned). Random folds put neighbouring targets in both training and test data; block folds hold whole areas out. The gap between the two is how much of the score comes from spatial autocorrelation.

| scheme | macro_f1_mean | macro_f1_sd | accuracy_mean |
|---|---|---|---|
| random K-fold | 0.353 | 0.008 | 0.535 |
| spatial blocks (1 deg) | 0.305 | 0.029 | 0.530 |

| scheme | fold | n_test | test_blocks | macro_f1 | balanced_accuracy | accuracy |
|---|---|---|---|---|---|---|
| random K-fold | 1 | 19,999 | 94 | 0.362 | 0.330 | 0.532 |
| random K-fold | 2 | 19,999 | 93 | 0.358 | 0.327 | 0.536 |
| random K-fold | 3 | 19,999 | 95 | 0.355 | 0.326 | 0.533 |
| random K-fold | 4 | 19,999 | 94 | 0.350 | 0.322 | 0.535 |
| random K-fold | 5 | 19,999 | 99 | 0.341 | 0.314 | 0.538 |
| spatial blocks (1 deg) | 1 | 19,999 | 24 | 0.327 | 0.299 | 0.589 |
| spatial blocks (1 deg) | 2 | 19,999 | 25 | 0.302 | 0.273 | 0.475 |
| spatial blocks (1 deg) | 3 | 19,999 | 26 | 0.288 | 0.264 | 0.523 |
| spatial blocks (1 deg) | 4 | 19,999 | 27 | 0.268 | 0.259 | 0.513 |
| spatial blocks (1 deg) | 5 | 19,999 | 25 | 0.341 | 0.315 | 0.551 |

![Spatial CV](figures/eval_spatial_cv.png)

## SDMetrics (second opinion on the synthetic sample)

*Result kept from an earlier run (this run used `--only` for other parts).*

Training rows vs synthetic rows (20,000 each; coordinates as two numbers). Quality score 0.867 as reported, 0.925 with shared bins (below); diagnostic score 1.000. Pairs whose real association is too weak to compare are left out.

*Shared bins.* SDMetrics' quality report cuts every numerical column into ten equal-width bins separately in the real and in the synthetic table, then compares bin numbers. A few synthetic coordinates far outside the theatre stretch the synthetic bins, so bin 3 means different longitudes in the two tables. The 6 categorical x numerical pairs are therefore scored again with the real data's bin edges for both tables (the metric's own behaviour when called directly): pair trends 0.780 as reported, 0.897 with shared bins.

| property | score |
|---|---|
| Column Shapes | 0.953 |
| Column Pair Trends | 0.780 |
| Data Validity | 1.000 |
| Data Structure | 1.000 |
| Constraint Validity |  |

### Columns, worst first

| Column | Metric | Score |
|---|---|---|
| WEAPONTYPE | TVComplement | 0.859 |
| AIRCRAFT_ROOT | TVComplement | 0.927 |
| MFUNC_DESC | TVComplement | 0.932 |
| TGTCOUNTRY | TVComplement | 0.937 |
| TGTTYPE | TVComplement | 0.947 |
| MILSERVICE | TVComplement | 0.949 |
| WEAPONTYPECLASS | TVComplement | 0.950 |
| NUMWEAPONSDELIVERED | KSComplement | 0.951 |
| LON | KSComplement | 0.959 |
| LAT | KSComplement | 0.970 |
| year | TVComplement | 0.973 |
| campaign_phase | TVComplement | 0.974 |
| WEAPONTYPEWEIGHT | KSComplement | 0.975 |
| day | TVComplement | 0.976 |
| month | TVComplement | 0.984 |
| PERIODOFDAY | TVComplement | 0.994 |

### Column pairs, worst first (by the shared-bin score)

| Column 1 | Column 2 | Metric | Score | Score (shared bins) | Real Correlation | Synthetic Correlation | Real Association | Meets Threshold? |
|---|---|---|---|---|---|---|---|---|
| AIRCRAFT_ROOT | MFUNC_DESC | ContingencySimilarity | 0.830 | 0.830 |  |  | 0.374 | True |
| AIRCRAFT_ROOT | LAT | ContingencySimilarity | 0.430 | 0.849 |  |  | 0.316 | True |
| TGTCOUNTRY | AIRCRAFT_ROOT | ContingencySimilarity | 0.852 | 0.852 |  |  | 0.467 | True |
| MILSERVICE | WEAPONTYPE | ContingencySimilarity | 0.866 | 0.866 |  |  | 0.414 | True |
| campaign_phase | AIRCRAFT_ROOT | ContingencySimilarity | 0.867 | 0.867 |  |  | 0.310 | True |
| TGTCOUNTRY | MFUNC_DESC | ContingencySimilarity | 0.883 | 0.883 |  |  | 0.536 | True |
| TGTTYPE | LAT | ContingencySimilarity | 0.450 | 0.883 |  |  | 0.309 | True |
| WEAPONTYPECLASS | MFUNC_DESC | ContingencySimilarity | 0.884 | 0.884 |  |  | 0.306 | True |
| WEAPONTYPE | PERIODOFDAY | ContingencySimilarity | 0.891 | 0.891 |  |  | 0.339 | True |
| AIRCRAFT_ROOT | MILSERVICE | ContingencySimilarity | 0.894 | 0.894 |  |  | 0.688 | True |

### Privacy

2,000 synthetic rows against 5,000 real (and holdout) rows. DCR = distance to the closest record: *baseline protection* compares synthetic rows with random data (1 = as far from the real rows as random data), *overfitting protection* checks that synthetic rows are not closer to the training rows than to the holdout. *New row synthesis* is the share of synthetic rows that copy no real row. *Disclosure protection* asks how well year, month, AIRCRAFT_ROOT reveal TGTCOUNTRY. THOR is public, non-personal historical data; these numbers describe memorisation, not a privacy risk.

| metric | score |
|---|---|
| dcr_baseline_protection | 0.356 |
| dcr_overfitting_protection | 0.994 |
| new_row_synthesis | 1.000 |
| disclosure_protection | 0.624 |

## Conformance: data-quality checks on synthetic rows

*Result kept from an earlier run (this run used `--only` for other parts).*

The validity and consistency checks of `thor quality`, run on 159,998 real training rows and 159,998 synthetic rows over the columns both have. A synthetic share well above the real one means the generator invents a defect; a lower one means it smooths a real defect away. 3 checks are worse on synthetic rows.

| check | real_status | real_share | synthetic_status | synthetic_share |
|---|---|---|---|---|
| validity.date_range | pass | 0.000 | pass | 0.000 |
| validity.quarantined_dates | info | 0.000 | info | 0.000 |
| validity.coords_physical | pass | 0.000 | pass | 0.000 |
| validity.coords_in_bbox | pass | 0.000 | pass | 0.000 |
| validity.coord_precision | pass | 0.007 | pass | 0.000 |
| validity.range.NUMWEAPONSDELIVERED | warn | 0.000 | warn | 0.001 |
| validity.range.WEAPONTYPEWEIGHT | pass | 0.000 | pass | 0.000 |
| validity.placeholder.NUMWEAPONSDELIVERED | warn | 0.000 | pass | 0.000 |
| validity.domain.PERIODOFDAY | pass | 0.000 | pass | 0.000 |
| validity.domain.TGTCOUNTRY | warn | 0.000 | warn | 0.000 |
| validity.phase_out_of_range | info | 0.000 | info | 0.000 |
| validity.weapon_unclassified | pass | 0.000 | pass | 0.002 |
| consistency.partition_keys | pass | 0.000 | pass | 0.000 |
| consistency.phase_vs_date | pass | 0.000 | pass | 0.000 |
| consistency.valid_coord_flag | pass | 0.000 | pass | 0.000 |
| consistency.fd.WEAPONTYPE->WEAPONTYPEWEIGHT | pass | 0.000 | warn | 0.857 |
| consistency.fd.WEAPONTYPE->WEAPONTYPECLASS | pass | 0.000 | warn | 0.969 |
| consistency.country_vs_coordinates | warn | 0.030 | warn | 0.116 |

## Filled-store integrity

*Result kept from an earlier run (this run used `--only` for other parts).*

Invariants: **pass**.

| invariant | holds |
|---|---|
| original_rows_preserved | True |
| one_copy_per_imputed_record | True |
| augmented_adds_up | True |
| total_adds_up | True |
| record_ids_unique | True |
| synthetic_rows_fully_flagged | True |

| rows | count |
|---|---|
| original | 4,670,420 |
| real_in_filled | 4,670,420 |
| augmented | 4,823,196 |
| total | 4,943,189 |
| synthetic_impute | 99,993 |
| synthetic_rebalance | 20,000 |
| synthetic_temporal_gap | 152,776 |
