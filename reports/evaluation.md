# Evaluation

How well do the imputations recover hidden values, how honest are the classifier's uncertainty estimates, and how close are the synthetic rows to the real ones? Data: USAF Theater History of Operations Reports (THOR), Vietnam, published on data.mil. **The synthetic and filled data must not be used for unexploded-ordnance clearance or any real-world targeting or safety decision.**

| part | status | seconds |
|---|---|---|
| imputation | done | 306.2 |
| gap_backtest | done | 132.2 |
| conformal | done | 63.0 |
| spatial_cv | done | 132.8 |
| sdmetrics | done | 56.3 |
| baselines | done | 490.4 |
| conformance | done | 7.1 |
| integrity | done | 1.2 |

## Imputation: masked holdout values

Real holdout rows (never seen by the generator) with a known value; the hidden columns are set to null, imputed and compared with the truth (5,000 rows per task; baselines learn from 50,000 training rows). Accuracy and macro-F1 score row-by-row recovery; TVD (total variation distance) scores whether the imputed values have the right *distribution*, which matters more for statistics on the filled data. A low TVD with a modest accuracy is what a good generative imputer should show: plausible values, not the single most likely one.

| task | design | method | n | accuracy | macro_f1 | tvd | median_km | p90_km | share_within_km | seconds | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WEAPONTYPECLASS | random | mode | 5000 | 0.418 | 0.059 | 0.582 |  |  |  | 0.040 |  |
| WEAPONTYPECLASS | random | hot_deck | 5000 | 0.416 | 0.271 | 0.044 |  |  |  | 0.070 |  |
| WEAPONTYPECLASS | random | lightgbm | 5000 | 0.725 | 0.474 | 0.066 |  |  |  | 4.730 |  |
| WEAPONTYPECLASS | random | mice |  |  |  |  |  |  |  |  | not applicable to a categorical column |
| WEAPONTYPECLASS | random | mostly_ai | 5000 | 0.546 | 0.358 | 0.015 |  |  |  | 36.150 |  |
| WEAPONTYPECLASS | random | mostly_ai_consensus | 5000 | 0.639 | 0.403 | 0.074 |  |  |  | 36.140 |  |
| WEAPONTYPECLASS | structured | mode | 5000 | 0.426 | 0.060 | 0.574 |  |  |  | 0.020 |  |
| WEAPONTYPECLASS | structured | hot_deck | 5000 | 0.398 | 0.272 | 0.109 |  |  |  | 0.030 |  |
| WEAPONTYPECLASS | structured | lightgbm | 5000 | 0.739 | 0.498 | 0.051 |  |  |  | 4.460 |  |
| WEAPONTYPECLASS | structured | mice |  |  |  |  |  |  |  |  | not applicable to a categorical column |
| WEAPONTYPECLASS | structured | mostly_ai | 5000 | 0.518 | 0.326 | 0.026 |  |  |  | 36.030 |  |
| WEAPONTYPECLASS | structured | mostly_ai_consensus | 5000 | 0.612 | 0.380 | 0.094 |  |  |  | 36.020 |  |
| LATLON | random | mode | 5000 |  |  |  | 234 | 612 | 0.017 | 0.020 |  |
| LATLON | random | hot_deck | 5000 |  |  |  | 224 | 646 | 0.072 | 0.030 |  |
| LATLON | random | lightgbm | 5000 |  |  |  | 111 | 304 | 0.069 | 3.100 |  |
| LATLON | random | mice | 5000 |  |  |  | 178 | 375 | 0.025 | 4.050 |  |
| LATLON | random | mostly_ai | 5000 |  |  |  | 144 | 516 | 0.081 | 34.010 |  |
| LATLON | random | mostly_ai_consensus | 5000 |  |  |  | 105 | 420 | 0.102 | 34.010 |  |
| LATLON | structured | mode | 5000 |  |  |  | 250 | 602 | 0.015 | 0.010 |  |
| LATLON | structured | hot_deck | 5000 |  |  |  | 231 | 649 | 0.084 | 0.020 |  |
| LATLON | structured | lightgbm | 5000 |  |  |  | 126 | 336 | 0.051 | 2.990 |  |
| LATLON | structured | mice | 5000 |  |  |  | 183 | 394 | 0.023 | 3.820 |  |
| LATLON | structured | mostly_ai | 5000 |  |  |  | 162 | 561 | 0.064 | 33.960 |  |
| LATLON | structured | mostly_ai_consensus | 5000 |  |  |  | 123 | 459 | 0.086 | 33.960 |  |
| TGTTYPE | random | mode | 5000 | 0.243 | 0.003 | 0.757 |  |  |  | 0.020 |  |
| TGTTYPE | random | hot_deck | 5000 | 0.256 | 0.080 | 0.108 |  |  |  | 0.030 |  |
| TGTTYPE | random | lightgbm | 5000 | 0.492 | 0.115 | 0.160 |  |  |  | 11.480 |  |
| TGTTYPE | random | mice |  |  |  |  |  |  |  |  | not applicable to a categorical column |
| TGTTYPE | random | mostly_ai | 5000 | 0.284 | 0.075 | 0.084 |  |  |  | 36.150 |  |
| TGTTYPE | random | mostly_ai_consensus | 5000 | 0.387 | 0.093 | 0.197 |  |  |  | 36.140 |  |
| MFUNC_DESC | random | mode | 5000 | 0.230 | 0.006 | 0.770 |  |  |  | 0.020 |  |
| MFUNC_DESC | random | hot_deck | 5000 | 0.457 | 0.225 | 0.063 |  |  |  | 0.040 |  |
| MFUNC_DESC | random | lightgbm | 5000 | 0.740 | 0.309 | 0.077 |  |  |  | 19.440 |  |
| MFUNC_DESC | random | mice |  |  |  |  |  |  |  |  | not applicable to a categorical column |
| MFUNC_DESC | random | mostly_ai | 5000 | 0.564 | 0.305 | 0.049 |  |  |  | 71.230 |  |
| MFUNC_DESC | random | mostly_ai_consensus | 5000 | 0.659 | 0.333 | 0.078 |  |  |  | 71.210 |  |

![Imputation accuracy](figures/eval_imputation.png)

`mostly_ai` is the generator used as `thor fill` uses it: 10 generations per row, of which one is kept (for coordinates the first that falls in the row's stated country; the country test was applied). `mostly_ai_consensus` is the value most of those generations agree on (for coordinates the most central one): a better single guess, but a column filled with it loses the spread of the real values. Coordinates count as near within 25 km.

### Which rows are masked

In the `random` design the masked rows are a random sample of the holdout rows with a known value. The values `thor fill` imputes are missing for a reason (a source system that did not record them), so the `structured` design draws the masked rows to match the records the fill really imputes, by `SOURCERECORD`, `year`, `AIRCRAFT_ROOT`. It is the design to read for those columns. `strata_distance` is the total variation distance between the masked rows and those records (0 = the same mix); `reachable_share` is the share of those records in a stratum that has a holdout row with a known value at all. Even the structured rows had a recorded value, so what cannot be recorded stays out of reach of any masking test.

| task | design | fill_target | n | strata_distance | reachable_share |
|---|---|---|---|---|---|
| WEAPONTYPECLASS | random | missing_weapon_class | 5000 | 0.846 | 0.995 |
| WEAPONTYPECLASS | structured | missing_weapon_class | 5000 | 0.533 | 0.995 |
| LATLON | random | invalid_coords | 5000 | 0.731 | 0.444 |
| LATLON | structured | invalid_coords | 5000 | 0.620 | 0.444 |
| TGTTYPE | random |  | 5000 |  |  |
| MFUNC_DESC | random |  | 5000 |  |  |

### Does the per-record agreement mean anything?

Every imputed copy in the filled store carries `impute_agreement` (share of the other generations with the same categorical values as the stored one) and `impute_spread_km` (median distance of their coordinates from the stored one). On the masked rows the truth is known, so the stored draw can be scored within each band of those two measures:

| task | design | measure | bin | n | share | accuracy | median_km | share_within_km |
|---|---|---|---|---|---|---|---|---|
| WEAPONTYPECLASS | random | impute_agreement | 0-0.2 | 1945 | 0.389 | 0.329 |  |  |
| WEAPONTYPECLASS | random | impute_agreement | 0.2-0.4 | 1120 | 0.224 | 0.515 |  |  |
| WEAPONTYPECLASS | random | impute_agreement | 0.4-0.6 | 794 | 0.159 | 0.674 |  |  |
| WEAPONTYPECLASS | random | impute_agreement | 0.6-0.8 | 670 | 0.134 | 0.803 |  |  |
| WEAPONTYPECLASS | random | impute_agreement | 0.8-1 | 471 | 0.094 | 0.938 |  |  |
| WEAPONTYPECLASS | structured | impute_agreement | 0-0.2 | 1933 | 0.387 | 0.302 |  |  |
| WEAPONTYPECLASS | structured | impute_agreement | 0.2-0.4 | 1051 | 0.210 | 0.443 |  |  |
| WEAPONTYPECLASS | structured | impute_agreement | 0.4-0.6 | 820 | 0.164 | 0.613 |  |  |
| WEAPONTYPECLASS | structured | impute_agreement | 0.6-0.8 | 653 | 0.131 | 0.824 |  |  |
| WEAPONTYPECLASS | structured | impute_agreement | 0.8-1 | 543 | 0.109 | 0.923 |  |  |
| LATLON | random | impute_spread_km | 0-10 km | 4 | 0.001 |  | 67.265 | 0.250 |
| LATLON | random | impute_spread_km | 10-50 km | 434 | 0.087 |  | 55.649 | 0.226 |
| LATLON | random | impute_spread_km | 50-150 km | 2145 | 0.432 |  | 101 | 0.094 |
| LATLON | random | impute_spread_km | 150 km and more | 2381 | 0.480 |  | 251 | 0.042 |
| LATLON | structured | impute_spread_km | 0-10 km | 1 | 0.000 |  | 232 | 0.000 |
| LATLON | structured | impute_spread_km | 10-50 km | 287 | 0.058 |  | 62.826 | 0.174 |
| LATLON | structured | impute_spread_km | 50-150 km | 1945 | 0.391 |  | 102 | 0.078 |
| LATLON | structured | impute_spread_km | 150 km and more | 2745 | 0.551 |  | 264 | 0.042 |
| TGTTYPE | random | impute_agreement | 0-0.2 | 2176 | 0.435 | 0.100 |  |  |
| TGTTYPE | random | impute_agreement | 0.2-0.4 | 1347 | 0.269 | 0.248 |  |  |
| TGTTYPE | random | impute_agreement | 0.4-0.6 | 765 | 0.153 | 0.434 |  |  |
| TGTTYPE | random | impute_agreement | 0.6-0.8 | 406 | 0.081 | 0.670 |  |  |
| TGTTYPE | random | impute_agreement | 0.8-1 | 306 | 0.061 | 0.866 |  |  |
| MFUNC_DESC | random | impute_agreement | 0-0.2 | 928 | 0.186 | 0.091 |  |  |
| MFUNC_DESC | random | impute_agreement | 0.2-0.4 | 751 | 0.150 | 0.317 |  |  |
| MFUNC_DESC | random | impute_agreement | 0.4-0.6 | 774 | 0.155 | 0.503 |  |  |
| MFUNC_DESC | random | impute_agreement | 0.6-0.8 | 941 | 0.188 | 0.719 |  |  |
| MFUNC_DESC | random | impute_agreement | 0.8-1 | 1606 | 0.321 | 0.892 |  |  |

## Gap filling: backtest on recorded months

Can the fill restore a month it has never seen? 1966-09, 1968-09, 1970-09, 1972-09 are fully recorded, and no record of them was in the generator's training data (`synth.holdout_months`). Each is treated as lost: the gap detector estimates how many records are missing from the neighbouring months, and the fill seeds and generates them exactly as it does for a real gap. The generated records are then compared with a random sample of the records that exist.

### Volume

`expected_by_detector` is the volume the fill aims for (the centred rolling median without the month); `adjacent_months_mean` is the mean of the month before and after. The errors are relative to the real count.

| month | real | detected_as_gap | expected_by_detector | detector_error | adjacent_months_mean | adjacent_error |
|---|---|---|---|---|---|---|
| 1966-09 | 39,372 | True | 37,999 | -0.035 | 38,026 | -0.034 |
| 1968-09 | 102,244 | True | 51,672 | -0.495 | 61,098 | -0.402 |
| 1970-09 | 51,312 | True | 56,474 | 0.101 | 50,810 | -0.010 |
| 1972-09 | 48,946 | True | 49,070 | 0.003 | 53,666 | 0.096 |

### Content

Three samples of the same size are compared with the same reference sample of the real month: `generator` (the fill), `adjacent_months` (real records drawn from the month before and after: the simplest fill there is) and `split_half` (a second, disjoint sample of the real month: what a perfect fill would score at this sample size). `tvd_mean` is the mean total variation distance over the generated columns (0 = same distribution; a missing value counts as a value). `cell_correlation` is the correlation of record counts per 0.5-degree cell, `share_in_real_cells` the share of points in cells where the real month has records. Mean over the months:

| method | months | tvd_mean | cell_correlation | share_in_real_cells | valid_coord_share | tons_per_record |
|---|---|---|---|---|---|---|
| generator | 4 | 0.127 | 0.845 | 0.966 | 0.843 | 0.677 |
| adjacent_months | 4 | 0.070 | 0.944 | 0.993 | 0.762 | 1.298 |
| split_half | 4 | 0.010 | 0.997 | 0.998 | 0.771 | 1.218 |
| real (reference) | 4 |  |  |  | 0.774 | 1.223 |

Read from the table: on column distributions the generator is further from the real month than the neighbouring months are (tvd_mean 0.127 against 0.070; two halves of the real month score 0.010); on the map the generator is further from the real month than the neighbouring months are (cell_correlation 0.845 against 0.944; two halves of the real month score 0.997).

Per month and column: `tables/eval_gap_backtest.csv`. A fill that scores like `adjacent_months` adds nothing over copying the neighbouring months; the distance to `split_half` is what no method can close. The real gaps are harder than these months in one respect: they were not lost at random.

## Conformal prediction sets

The `thor ml` classifier (WEAPONTYPECLASS) gives a *set* of classes per row that should contain the true class with the stated confidence. Calibrated on 68,572 rows from 1971 outside the sample the model was trained on, tested on 131,425 rows from 1972 on (point macro-F1 0.413). The random split shuffles the same rows, which makes calibration and test exchangeable, the assumption conformal guarantees rest on. The gap between the two is the cost of drift.

Three ways to calibrate are compared:

* **one threshold for all classes** (MAPIE, scores `lac` and `aps`): the coverage holds on average over rows, so a rare class can be left out of every set while the average still looks right;
* **one threshold per class** (LAC score, computed here): each class is calibrated on its own rows and the coverage holds for each class, at the price of larger sets. A class with fewer than 50 calibration rows keeps the common threshold (here: MINE);
* **recalibrated monthly**: the thresholds for a test month come from the 12 months before it, which needs the labels of each month before the next is predicted (131,425 test rows have enough rows before them).

`lowest_class_coverage` is the coverage of the worst-covered class among those with at least 50 test rows.

| split | score | thresholds | confidence | n | coverage | lowest_class_coverage | mean_set_size | singleton_share | empty_share |
|---|---|---|---|---|---|---|---|---|---|
| time (1971 -> 1972+) | lac | one for all classes | 0.800 | 131,425 | 0.793 | 0.000 | 0.892 | 0.892 | 0.108 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | 131,425 | 0.871 | 0.004 | 1.129 | 0.870 | 0.002 |
| time (1971 -> 1972+) | lac | one for all classes | 0.950 | 131,425 | 0.915 | 0.004 | 1.364 | 0.730 | 0.000 |
| random (same rows, shuffled) | lac | one for all classes | 0.800 | 99,999 | 0.799 | 0.000 | 0.898 | 0.897 | 0.102 |
| random (same rows, shuffled) | lac | one for all classes | 0.900 | 99,999 | 0.901 | 0.007 | 1.228 | 0.795 | 0.000 |
| random (same rows, shuffled) | lac | one for all classes | 0.950 | 99,999 | 0.952 | 0.013 | 1.600 | 0.642 | 0.000 |
| time (1971 -> 1972+) | aps | one for all classes | 0.800 | 131,425 | 0.921 | 0.004 | 1.415 | 0.714 | 0.000 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | 131,425 | 0.952 | 0.008 | 1.690 | 0.637 | 0.000 |
| time (1971 -> 1972+) | aps | one for all classes | 0.950 | 131,425 | 0.971 | 0.011 | 1.952 | 0.595 | 0.000 |
| random (same rows, shuffled) | aps | one for all classes | 0.800 | 99,999 | 0.939 | 0.013 | 1.486 | 0.679 | 0.000 |
| random (same rows, shuffled) | aps | one for all classes | 0.900 | 99,999 | 0.968 | 0.020 | 1.824 | 0.584 | 0.000 |
| random (same rows, shuffled) | aps | one for all classes | 0.950 | 99,999 | 0.982 | 0.020 | 2.174 | 0.533 | 0.000 |
| time (1971 -> 1972+) | lac | one per class | 0.800 | 131,425 | 0.710 | 0.000 | 1.160 | 0.719 | 0.078 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | 131,425 | 0.812 | 0.009 | 1.622 | 0.618 | 0.019 |
| time (1971 -> 1972+) | lac | one per class | 0.950 | 131,425 | 0.878 | 0.009 | 2.288 | 0.398 | 0.000 |
| random (same rows, shuffled) | lac | one per class | 0.800 | 99,999 | 0.803 | 0.796 | 1.596 | 0.595 | 0.056 |
| random (same rows, shuffled) | lac | one per class | 0.900 | 99,999 | 0.901 | 0.898 | 2.232 | 0.543 | 0.003 |
| random (same rows, shuffled) | lac | one per class | 0.950 | 99,999 | 0.950 | 0.946 | 2.881 | 0.476 | 0.000 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.800 | 131,425 | 0.796 | 0.000 | 0.927 | 0.893 | 0.090 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | 131,425 | 0.892 | 0.004 | 1.245 | 0.793 | 0.006 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.950 | 131,425 | 0.939 | 0.004 | 1.565 | 0.677 | 0.000 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.800 | 131,425 | 0.767 | 0.599 | 1.462 | 0.652 | 0.061 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | 131,425 | 0.867 | 0.725 | 1.984 | 0.612 | 0.006 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.950 | 131,425 | 0.928 | 0.780 | 2.536 | 0.530 | 0.000 |

![Coverage by year](figures/eval_conformal_coverage.png)

### Coverage by test year

| split | score | thresholds | confidence | year | n | coverage | mean_set_size | empty_share | singleton_share |
|---|---|---|---|---|---|---|---|---|---|
| time (1971 -> 1972+) | lac | one for all classes | 0.800 | 1972 | 76,400 | 0.734 | 0.851 | 0.149 | 0.851 |
| time (1971 -> 1972+) | lac | one for all classes | 0.800 | 1973 | 32,143 | 0.837 | 0.927 | 0.073 | 0.927 |
| time (1971 -> 1972+) | lac | one for all classes | 0.800 | 1974 | 17,413 | 0.937 | 0.986 | 0.014 | 0.986 |
| time (1971 -> 1972+) | lac | one for all classes | 0.800 | 1975 | 5469 | 0.893 | 0.969 | 0.031 | 0.969 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | 1972 | 76,400 | 0.838 | 1.155 | 0.002 | 0.843 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | 1973 | 32,143 | 0.891 | 1.101 | 0.002 | 0.897 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | 1974 | 17,413 | 0.958 | 1.076 | 0.000 | 0.925 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | 1975 | 5469 | 0.928 | 1.094 | 0.000 | 0.907 |
| time (1971 -> 1972+) | lac | one for all classes | 0.950 | 1972 | 76,400 | 0.893 | 1.444 | 0.000 | 0.677 |
| time (1971 -> 1972+) | lac | one for all classes | 0.950 | 1973 | 32,143 | 0.929 | 1.296 | 0.000 | 0.779 |
| time (1971 -> 1972+) | lac | one for all classes | 0.950 | 1974 | 17,413 | 0.972 | 1.186 | 0.000 | 0.842 |
| time (1971 -> 1972+) | lac | one for all classes | 0.950 | 1975 | 5469 | 0.957 | 1.215 | 0.000 | 0.819 |
| time (1971 -> 1972+) | aps | one for all classes | 0.800 | 1972 | 76,400 | 0.903 | 1.527 | 0.000 | 0.650 |
| time (1971 -> 1972+) | aps | one for all classes | 0.800 | 1973 | 32,143 | 0.934 | 1.326 | 0.000 | 0.774 |
| time (1971 -> 1972+) | aps | one for all classes | 0.800 | 1974 | 17,413 | 0.967 | 1.158 | 0.000 | 0.853 |
| time (1971 -> 1972+) | aps | one for all classes | 0.800 | 1975 | 5469 | 0.953 | 1.195 | 0.000 | 0.826 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | 1972 | 76,400 | 0.942 | 1.880 | 0.000 | 0.561 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | 1973 | 32,143 | 0.962 | 1.528 | 0.000 | 0.710 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | 1974 | 17,413 | 0.976 | 1.272 | 0.000 | 0.794 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | 1975 | 5469 | 0.968 | 1.316 | 0.000 | 0.782 |
| time (1971 -> 1972+) | aps | one for all classes | 0.950 | 1972 | 76,400 | 0.964 | 2.214 | 0.000 | 0.515 |
| time (1971 -> 1972+) | aps | one for all classes | 0.950 | 1973 | 32,143 | 0.976 | 1.731 | 0.000 | 0.666 |
| time (1971 -> 1972+) | aps | one for all classes | 0.950 | 1974 | 17,413 | 0.984 | 1.381 | 0.000 | 0.766 |
| time (1971 -> 1972+) | aps | one for all classes | 0.950 | 1975 | 5469 | 0.982 | 1.403 | 0.000 | 0.757 |
| time (1971 -> 1972+) | lac | one per class | 0.800 | 1972 | 76,400 | 0.681 | 1.225 | 0.073 | 0.670 |
| time (1971 -> 1972+) | lac | one per class | 0.800 | 1973 | 32,143 | 0.711 | 1.080 | 0.098 | 0.754 |
| time (1971 -> 1972+) | lac | one per class | 0.800 | 1974 | 17,413 | 0.807 | 1.045 | 0.069 | 0.831 |
| time (1971 -> 1972+) | lac | one per class | 0.800 | 1975 | 5469 | 0.802 | 1.094 | 0.048 | 0.837 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | 1972 | 76,400 | 0.800 | 1.779 | 0.013 | 0.540 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | 1973 | 32,143 | 0.794 | 1.463 | 0.030 | 0.685 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | 1974 | 17,413 | 0.879 | 1.309 | 0.024 | 0.786 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | 1975 | 5469 | 0.863 | 1.362 | 0.009 | 0.773 |
| time (1971 -> 1972+) | lac | one per class | 0.950 | 1972 | 76,400 | 0.877 | 2.597 | 0.000 | 0.305 |
| time (1971 -> 1972+) | lac | one per class | 0.950 | 1973 | 32,143 | 0.860 | 2.021 | 0.000 | 0.458 |
| time (1971 -> 1972+) | lac | one per class | 0.950 | 1974 | 17,413 | 0.910 | 1.614 | 0.000 | 0.635 |
| time (1971 -> 1972+) | lac | one per class | 0.950 | 1975 | 5469 | 0.902 | 1.674 | 0.000 | 0.596 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.800 | 1972 | 76,400 | 0.761 | 0.925 | 0.094 | 0.888 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.800 | 1973 | 32,143 | 0.863 | 1.001 | 0.026 | 0.948 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.800 | 1974 | 17,413 | 0.832 | 0.843 | 0.157 | 0.843 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.800 | 1975 | 5469 | 0.788 | 0.800 | 0.200 | 0.800 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | 1972 | 76,400 | 0.868 | 1.294 | 0.000 | 0.756 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | 1973 | 32,143 | 0.931 | 1.313 | 0.000 | 0.773 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | 1974 | 17,413 | 0.936 | 1.004 | 0.020 | 0.956 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | 1975 | 5469 | 0.862 | 0.914 | 0.086 | 0.914 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.950 | 1972 | 76,400 | 0.923 | 1.689 | 0.000 | 0.609 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.950 | 1973 | 32,143 | 0.967 | 1.585 | 0.000 | 0.689 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.950 | 1974 | 17,413 | 0.968 | 1.155 | 0.000 | 0.867 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.950 | 1975 | 5469 | 0.915 | 1.031 | 0.003 | 0.963 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.800 | 1972 | 76,400 | 0.741 | 1.611 | 0.055 | 0.578 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.800 | 1973 | 32,143 | 0.781 | 1.375 | 0.065 | 0.715 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.800 | 1974 | 17,413 | 0.849 | 1.115 | 0.063 | 0.813 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.800 | 1975 | 5469 | 0.784 | 0.979 | 0.114 | 0.801 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | 1972 | 76,400 | 0.851 | 2.256 | 0.006 | 0.519 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | 1973 | 32,143 | 0.870 | 1.821 | 0.004 | 0.692 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | 1974 | 17,413 | 0.920 | 1.341 | 0.003 | 0.802 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | 1975 | 5469 | 0.890 | 1.202 | 0.022 | 0.827 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.950 | 1972 | 76,400 | 0.925 | 2.914 | 0.000 | 0.448 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.950 | 1973 | 32,143 | 0.919 | 2.371 | 0.000 | 0.565 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.950 | 1974 | 17,413 | 0.956 | 1.548 | 0.000 | 0.737 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.950 | 1975 | 5469 | 0.940 | 1.378 | 0.000 | 0.796 |

### Coverage by true class (time splits)

| split | score | thresholds | confidence | class | n | coverage | mean_set_size | empty_share | singleton_share |
|---|---|---|---|---|---|---|---|---|---|
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | CLUSTER | 7003 | 0.302 | 1.373 | 0.010 | 0.619 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | GP_BOMB | 38,450 | 0.922 | 1.132 | 0.002 | 0.866 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | GUIDED_BOMB | 265 | 0.004 | 1.434 | 0.015 | 0.536 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | GUN | 4642 | 0.701 | 1.344 | 0.000 | 0.664 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | INCENDIARY | 2837 | 0.573 | 1.575 | 0.004 | 0.420 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | MINE | 109 | 0.009 | 1.220 | 0.009 | 0.771 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | MISSILE | 8147 | 0.860 | 1.191 | 0.006 | 0.798 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | NON_ORDNANCE | 62,703 | 0.980 | 1.034 | 0.000 | 0.966 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | OTHER_BOMB | 519 | 0.023 | 1.316 | 0.025 | 0.642 |
| time (1971 -> 1972+) | lac | one for all classes | 0.900 | ROCKET | 6750 | 0.520 | 1.292 | 0.002 | 0.707 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | CLUSTER | 7003 | 0.758 | 3.244 | 0.000 | 0.040 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | GP_BOMB | 38,450 | 0.990 | 1.821 | 0.000 | 0.561 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | GUIDED_BOMB | 265 | 0.008 | 3.325 | 0.000 | 0.015 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | GUN | 4642 | 0.939 | 2.139 | 0.000 | 0.313 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | INCENDIARY | 2837 | 0.842 | 2.966 | 0.000 | 0.008 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | MINE | 109 | 0.018 | 2.495 | 0.000 | 0.174 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | MISSILE | 8147 | 0.968 | 2.692 | 0.000 | 0.264 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | NON_ORDNANCE | 62,703 | 0.985 | 1.101 | 0.000 | 0.916 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | OTHER_BOMB | 519 | 0.121 | 3.183 | 0.000 | 0.012 |
| time (1971 -> 1972+) | aps | one for all classes | 0.900 | ROCKET | 6750 | 0.783 | 2.558 | 0.000 | 0.123 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | CLUSTER | 7003 | 0.573 | 2.918 | 0.000 | 0.081 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | GP_BOMB | 38,450 | 0.852 | 1.786 | 0.001 | 0.567 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | GUIDED_BOMB | 265 | 0.943 | 2.955 | 0.000 | 0.038 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | GUN | 4642 | 0.930 | 2.093 | 0.003 | 0.351 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | INCENDIARY | 2837 | 0.837 | 2.841 | 0.000 | 0.048 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | MINE | 109 | 0.009 | 2.028 | 0.000 | 0.303 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | MISSILE | 8147 | 0.668 | 2.596 | 0.000 | 0.008 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | NON_ORDNANCE | 62,703 | 0.844 | 1.042 | 0.037 | 0.899 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | OTHER_BOMB | 519 | 0.497 | 3.050 | 0.000 | 0.013 |
| time (1971 -> 1972+) | lac | one per class | 0.900 | ROCKET | 6750 | 0.643 | 2.559 | 0.006 | 0.086 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | CLUSTER | 7003 | 0.433 | 1.903 | 0.004 | 0.361 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | GP_BOMB | 38,450 | 0.942 | 1.270 | 0.013 | 0.768 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | GUIDED_BOMB | 265 | 0.004 | 2.155 | 0.000 | 0.245 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | GUN | 4642 | 0.795 | 1.588 | 0.011 | 0.511 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | INCENDIARY | 2837 | 0.651 | 1.841 | 0.002 | 0.232 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | MINE | 109 | 0.009 | 1.541 | 0.000 | 0.560 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | MISSILE | 8147 | 0.895 | 1.387 | 0.002 | 0.690 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | NON_ORDNANCE | 62,703 | 0.980 | 1.046 | 0.003 | 0.952 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | OTHER_BOMB | 519 | 0.067 | 1.667 | 0.012 | 0.495 |
| time, recalibrated monthly on the 12 months before | lac | one for all classes | 0.900 | ROCKET | 6750 | 0.541 | 1.531 | 0.009 | 0.519 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | CLUSTER | 7003 | 0.827 | 4.003 | 0.000 | 0.042 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | GP_BOMB | 38,450 | 0.875 | 2.270 | 0.001 | 0.536 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | GUIDED_BOMB | 265 | 0.936 | 4.098 | 0.000 | 0.008 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | GUN | 4642 | 0.915 | 2.632 | 0.003 | 0.277 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | INCENDIARY | 2837 | 0.883 | 3.731 | 0.000 | 0.013 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | MINE | 109 | 0.725 | 3.073 | 0.000 | 0.028 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | MISSILE | 8147 | 0.731 | 3.665 | 0.000 | 0.003 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | NON_ORDNANCE | 62,703 | 0.888 | 1.089 | 0.011 | 0.917 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | OTHER_BOMB | 519 | 0.755 | 3.734 | 0.000 | 0.023 |
| time, recalibrated monthly on the 12 months before | lac | one per class | 0.900 | ROCKET | 6750 | 0.787 | 3.131 | 0.001 | 0.094 |

## Spatial cross-validation

99,995 labelled rows with coordinates in 127 blocks of 1° x 1°; 5 folds, 300 rounds, parameters from thor ml (tuned). Random folds put neighbouring targets in both training and test data; block folds hold whole areas out. The gap between the two is how much of the score comes from spatial autocorrelation.

| scheme | macro_f1_mean | macro_f1_sd | accuracy_mean |
|---|---|---|---|
| random K-fold | 0.550 | 0.019 | 0.717 |
| spatial blocks (1 deg) | 0.494 | 0.019 | 0.706 |

| scheme | fold | n_test | test_blocks | macro_f1 | balanced_accuracy | accuracy |
|---|---|---|---|---|---|---|
| random K-fold | 1 | 19,999 | 94 | 0.568 | 0.528 | 0.716 |
| random K-fold | 2 | 19,999 | 93 | 0.542 | 0.507 | 0.717 |
| random K-fold | 3 | 19,999 | 95 | 0.572 | 0.526 | 0.715 |
| random K-fold | 4 | 19,999 | 94 | 0.530 | 0.497 | 0.723 |
| random K-fold | 5 | 19,999 | 99 | 0.537 | 0.501 | 0.713 |
| spatial blocks (1 deg) | 1 | 19,999 | 24 | 0.508 | 0.488 | 0.749 |
| spatial blocks (1 deg) | 2 | 19,999 | 25 | 0.474 | 0.451 | 0.667 |
| spatial blocks (1 deg) | 3 | 19,999 | 26 | 0.474 | 0.442 | 0.690 |
| spatial blocks (1 deg) | 4 | 19,999 | 27 | 0.499 | 0.468 | 0.702 |
| spatial blocks (1 deg) | 5 | 19,999 | 25 | 0.517 | 0.494 | 0.725 |

![Spatial CV](figures/eval_spatial_cv.png)

## SDMetrics (second opinion on the synthetic sample)

Training rows vs synthetic rows (20,000 each; coordinates as two numbers). Quality score 0.894 as reported, 0.918 with shared bins (below); diagnostic score 1.000. Pairs whose real association is too weak to compare are left out.

*Shared bins.* SDMetrics' quality report cuts every numerical column into ten equal-width bins separately in the real and in the synthetic table, then compares bin numbers. A few synthetic coordinates far outside the theatre stretch the synthetic bins, so bin 3 means different longitudes in the two tables. The 4 categorical x numerical pairs are therefore scored again with the real data's bin edges for both tables (the metric's own behaviour when called directly): pair trends 0.842 as reported, 0.892 with shared bins.

| property | score |
|---|---|
| Column Shapes | 0.945 |
| Column Pair Trends | 0.842 |
| Data Validity | 1.000 |
| Data Structure | 1.000 |
| Constraint Validity |  |

### Columns, worst first

| Column | Metric | Score |
|---|---|---|
| WEAPONTYPE | TVComplement | 0.833 |
| WEAPONTYPECLASS | TVComplement | 0.882 |
| MFUNC_DESC | TVComplement | 0.901 |
| AIRCRAFT_ROOT | TVComplement | 0.914 |
| MILSERVICE | TVComplement | 0.930 |
| TGTCOUNTRY | TVComplement | 0.933 |
| TGTTYPE | TVComplement | 0.934 |
| LAT | KSComplement | 0.956 |
| NUMWEAPONSDELIVERED | KSComplement | 0.961 |
| LON | KSComplement | 0.969 |
| WEAPONTYPEWEIGHT | KSComplement | 0.973 |
| month | TVComplement | 0.976 |
| campaign_phase | TVComplement | 0.976 |
| year | TVComplement | 0.978 |
| day | TVComplement | 0.980 |
| SOURCERECORD | TVComplement | 0.982 |
| PERIODOFDAY | TVComplement | 0.987 |

### Column pairs, worst first (by the shared-bin score)

| Column 1 | Column 2 | Metric | Score | Score (shared bins) | Real Correlation | Synthetic Correlation | Real Association | Meets Threshold? |
|---|---|---|---|---|---|---|---|---|
| AIRCRAFT_ROOT | MFUNC_DESC | ContingencySimilarity | 0.795 | 0.795 |  |  | 0.380 | True |
| TGTCOUNTRY | AIRCRAFT_ROOT | ContingencySimilarity | 0.831 | 0.831 |  |  | 0.429 | True |
| WEAPONTYPECLASS | MFUNC_DESC | ContingencySimilarity | 0.846 | 0.846 |  |  | 0.312 | True |
| TGTCOUNTRY | MFUNC_DESC | ContingencySimilarity | 0.854 | 0.854 |  |  | 0.493 | True |
| AIRCRAFT_ROOT | LAT | ContingencySimilarity | 0.562 | 0.860 |  |  | 0.315 | True |
| AIRCRAFT_ROOT | MILSERVICE | ContingencySimilarity | 0.862 | 0.862 |  |  | 0.639 | True |
| TGTCOUNTRY | TGTTYPE | ContingencySimilarity | 0.866 | 0.866 |  |  | 0.327 | True |
| campaign_phase | AIRCRAFT_ROOT | ContingencySimilarity | 0.869 | 0.869 |  |  | 0.313 | True |
| MILSERVICE | MFUNC_DESC | ContingencySimilarity | 0.872 | 0.872 |  |  | 0.358 | True |
| PERIODOFDAY | MFUNC_DESC | ContingencySimilarity | 0.873 | 0.873 |  |  | 0.436 | True |

### Privacy

2,000 synthetic rows against 5,000 real (and holdout) rows. DCR = distance to the closest record: *baseline protection* compares synthetic rows with random data (1 = as far from the real rows as random data), *overfitting protection* checks that synthetic rows are not closer to the training rows than to the holdout. *New row synthesis* is the share of synthetic rows that copy no real row. *Disclosure protection* asks how well year, month, AIRCRAFT_ROOT reveal TGTCOUNTRY. THOR is public, non-personal historical data; these numbers describe memorisation, not a privacy risk.

| metric | score |
|---|---|
| dcr_baseline_protection | 0.334 |
| dcr_overfitting_protection | 0.990 |
| new_row_synthesis | 1.000 |
| disclosure_protection | 0.588 |

## What generators score that learn almost nothing

A fidelity score needs a floor. `independent` draws every column on its own from the training rows: each column has exactly the right distribution and no relation to any other. `hot_deck` draws `year`, `month`, `TGTCOUNTRY` together as they occur and every other column on its own within that stratum: it knows when and where, nothing else. Neither is a model. Each sample, and the trained generator's (`mostly_ai`), has 50,000 rows and goes through the same functions. What `mostly_ai` scores above the two is what the generator learned; a measure on which all three are close does not tell them apart.

| generator | macro_f1_ratio | tstr_macro_f1 | sd_quality | column_shapes | pair_trends | qa_accuracy | new_row_synthesis | dcr_overfitting_protection | outside_stated_country | checks_worse_than_real |
|---|---|---|---|---|---|---|---|---|---|---|
| mostly_ai | 0.732 | 0.405 | 0.917 | 0.944 | 0.890 | 0.923 | 1.000 | 1.000 | 0.126 | 1 |
| independent | 0.117 | 0.065 | 0.846 | 0.986 | 0.706 | 0.841 | 1.000 | 1.000 | 0.580 | 1 |
| hot_deck | 0.277 | 0.153 | 0.947 | 0.986 | 0.908 | 0.943 | 1.000 | 1.000 | 0.031 | 0 |

`macro_f1_ratio`: a classifier trained on the sample against one trained on the real rows, both tested on the real holdout (TSTR / TRTR). `sd_quality`: SDMetrics column shapes and pair trends (shared bins). `qa_accuracy`: mostlyai-qa. `new_row_synthesis`: share of rows that copy no training row. `outside_stated_country`: share of coordinates outside the row's country. `checks_worse_than_real`: data-quality checks that fail more often than on the real rows.

## Conformance: data-quality checks on synthetic rows

The validity and consistency checks of `thor quality`, run on 159,997 real training rows and 159,997 synthetic rows over the columns both have. A synthetic share well above the real one means the generator invents a defect; a lower one means it smooths a real defect away. 1 checks are worse on synthetic rows.

| check | real_status | real_share | synthetic_status | synthetic_share |
|---|---|---|---|---|
| validity.date_range | pass | 0.000 | pass | 0.000 |
| validity.quarantined_dates | info | 0.000 | info | 0.000 |
| validity.coords_physical | pass | 0.000 | pass | 0.000 |
| validity.coords_in_bbox | pass | 0.000 | pass | 0.001 |
| validity.coord_precision | pass | 0.007 | pass | 0.000 |
| validity.range.NUMWEAPONSDELIVERED | warn | 0.001 | warn | 0.000 |
| validity.range.WEAPONTYPEWEIGHT | pass | 0.000 | pass | 0.000 |
| validity.placeholder.NUMWEAPONSDELIVERED | warn | 0.000 | warn | 0.000 |
| validity.domain.PERIODOFDAY | pass | 0.000 | pass | 0.000 |
| validity.domain.TGTCOUNTRY | warn | 0.000 | warn | 0.000 |
| validity.phase_out_of_range | info | 0.000 | info | 0.000 |
| validity.weapon_unclassified | pass | 0.000 | pass | 0.000 |
| consistency.partition_keys | pass | 0.000 | pass | 0.000 |
| consistency.phase_vs_date | pass | 0.000 | pass | 0.000 |
| consistency.valid_coord_flag | pass | 0.000 | pass | 0.000 |
| consistency.fd.WEAPONTYPE->WEAPONTYPEWEIGHT | pass | 0.000 | pass | 0.000 |
| consistency.fd.WEAPONTYPE->WEAPONTYPECLASS | pass | 0.000 | pass | 0.000 |
| consistency.country_vs_coordinates | warn | 0.030 | warn | 0.128 |

### Tonnage

The tonnage proxy of `thor describe` (number of weapons x unit weight, ordnance only), on the same two samples: **0.80 short tons per synthetic record against 1.32 per real record** (61%). A few kinds of record carry most of the tonnage, so a generator can match every column on its own and still lose tonnage where it pairs them wrongly. The rows below are the 5 values of each column with the most real tonnage: `record_share` is the share of the sample's records, `tonnage_share` of its tonnage. The same shortfall carries over to the records `thor fill` generates for gaps: do not read tonnage off filled months.

| by | value | real_record_share | synthetic_record_share | real_tons_per_record | synthetic_tons_per_record | real_tonnage_share | synthetic_tonnage_share |
|---|---|---|---|---|---|---|---|
| all records |  | 1.000 | 1.000 | 1.322 | 0.803 | 1.000 | 1.000 |
| AIRCRAFT_ROOT | B52 | 0.021 | 0.017 | 33.880 | 8.143 | 0.538 | 0.168 |
| AIRCRAFT_ROOT | F4 | 0.205 | 0.247 | 1.016 | 1.045 | 0.158 | 0.321 |
| AIRCRAFT_ROOT | F100 | 0.104 | 0.104 | 0.805 | 0.727 | 0.063 | 0.095 |
| AIRCRAFT_ROOT | A4 | 0.082 | 0.087 | 0.777 | 0.741 | 0.048 | 0.080 |
| AIRCRAFT_ROOT | F105 | 0.030 | 0.029 | 1.960 | 1.824 | 0.045 | 0.066 |
| SOURCERECORD | SACCOACT | 0.018 | 0.006 | 33.160 | 15.099 | 0.455 | 0.116 |
| SOURCERECORD | CACTA6669 | 0.485 | 0.482 | 0.887 | 0.834 | 0.326 | 0.501 |
| SOURCERECORD | SEADAB | 0.405 | 0.423 | 0.483 | 0.494 | 0.148 | 0.260 |
| SOURCERECORD | CACTA6570 | 0.092 | 0.089 | 1.035 | 1.115 | 0.072 | 0.123 |

## Filled-store integrity

Invariants: **pass**.

| invariant | holds |
|---|---|
| original_rows_preserved | True |
| one_copy_per_imputed_record | True |
| augmented_adds_up | True |
| total_adds_up | True |
| record_ids_unique | True |
| synthetic_rows_fully_flagged | True |
| draw_columns_on_imputed_copies_only | True |
| derived_columns_follow_their_source | True |

| rows | count |
|---|---|
| original | 4,670,420 |
| real_in_filled | 4,670,420 |
| augmented | 4,783,558 |
| total | 4,899,502 |
| synthetic_impute | 95,944 |
| synthetic_temporal_gap | 113,138 |
| synthetic_rebalance | 20,000 |
