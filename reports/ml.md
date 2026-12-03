# LightGBM: predicting `WEAPONTYPECLASS`

Sample: 499,997 records (proportional per partition). Features: `year`, `month`, `dayofweek`, `TGTLATDD_DDD_WGS84`, `TGTLONDDD_DDD_WGS84`, `campaign_phase`, `TGTCOUNTRY`, `TGTTYPE`, `AIRCRAFT_ROOT`, `MILSERVICE`, `PERIODOFDAY`.
Classes (10): CLUSTER, GP_BOMB, GUIDED_BOMB, GUN, INCENDIARY, MINE, MISSILE, NON_ORDNANCE, OTHER_BOMB, ROCKET.

| split | n | macro-F1 | balanced accuracy | accuracy |
|---|---:|---:|---:|---:|
| validation 1971 (time) | 27,194 | 0.337 | 0.331 | 0.701 |
| **test 1972+ (time)** | 52,121 | **0.267** | **0.278** | 0.762 |
| test (random split baseline) | 100,000 | 0.410 | 0.385 | 0.586 |

Classes absent from the time-split test years: none.
Optuna: 29 trials (time-boxed to 900s), objective = validation macro-F1.

![split](figures/ml_split_comparison.png)

![cm](figures/ml_confusion_matrix.png)

![shap](figures/ml_shap_summary.png)

![beeswarm](figures/ml_shap_beeswarm.png)

Reading: the gap between the random and the time-based split is the cost of distribution shift (new aircraft, weapons and theatres after 1971). The time-based number is the honest one.
