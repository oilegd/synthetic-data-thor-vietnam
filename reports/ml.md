# LightGBM: predicting `WEAPONTYPECLASS`

Sample: 499,997 records (proportional per partition). Features: `year`, `month`, `dayofweek`, `TGTLATDD_DDD_WGS84`, `TGTLONDDD_DDD_WGS84`, `NUMWEAPONSDELIVERED`, `campaign_phase`, `TGTCOUNTRY`, `TGTTYPE`, `AIRCRAFT_ROOT`, `MILSERVICE`, `PERIODOFDAY`, `MFUNC_DESC`, `SOURCERECORD`.
Classes (10): CLUSTER, GP_BOMB, GUIDED_BOMB, GUN, INCENDIARY, MINE, MISSILE, NON_ORDNANCE, OTHER_BOMB, ROCKET.

| split | n | macro-F1 | balanced accuracy | accuracy |
|---|---:|---:|---:|---:|
| validation 1971 (time; model trained on years <= 1970) | 27,194 | 0.440 | 0.430 | 0.772 |
| **test 1972+ (time)** | 52,121 | **0.409** | **0.404** | 0.826 |
| test (random split baseline) | 100,000 | 0.614 | 0.585 | 0.765 |

The scored model is built in two steps. A model trained on years <= 1970 stops early on 1971: that fixes the number of trees (215) and, by validation macro-F1, the class weights (`none`). The model is then fitted again with these settings on all years <= 1971, so the year closest to the test years is used for training and not only for stopping. The random-split baseline is built the same way.

Classes absent from the time-split test years: none.
Optuna: 22 trials (time-boxed to 900s); the result is stored in `ml_best_params.json` and used again for the same setup; objective = validation macro-F1.

## What moved the result

One change per row, same hyper-parameters. Rows trained on years <= 1970 stop early on 1971. Class weights are `(n / (classes x n_class)) ** p` per record with p = 0 (`none`), 0.5 (`sqrt`) or 1 (`balanced`). Only the validation column chose anything: the test scores of the other rows are shown for comparison.

| variant | features | class weights | trained on years | trees | validation macro-F1 | test macro-F1 | test balanced accuracy | test accuracy |
|---|---:|---|---|---:|---:|---:|---:|---:|
| without NUMWEAPONSDELIVERED, MFUNC_DESC, SOURCERECORD | 11 | none | <= 1970 | 96 | 0.316 | 0.262 | 0.284 | 0.766 |
| class weights: none | 14 | none | <= 1970 | 215 | 0.440 | 0.353 | 0.351 | 0.790 |
| class weights: sqrt | 14 | sqrt | <= 1970 | 97 | 0.422 | 0.360 | 0.373 | 0.785 |
| class weights: balanced | 14 | balanced | <= 1970 | 25 | 0.384 | 0.339 | 0.371 | 0.730 |
| **scored model: chosen weights, fitted again** | **14** | **none** | **<= 1971** | **215** |  | **0.409** | **0.404** | **0.826** |

## The time split is nearly a split by source system

Share of the sampled rows from each source system (`SOURCERECORD`):

| source system | train (<= 1970) | validation (1971) | test (>= 1972) |
|---|---:|---:|---:|
| CACTA6669 | 79.6% | 0.0% | 0.0% |
| CACTA6570 | 13.6% | 0.0% | 0.0% |
| SEADAB | 5.3% | 93.2% | 90.0% |
| SACCOACT | 1.5% | 6.8% | 10.0% |

`SEADAB` holds 90.0% of the test rows and 5.3% of the training rows. The test years therefore measure a change of reporting system as much as a change over time: the two cannot be told apart in this file, and the time-split score should be read as the score on records from a system the model has hardly seen.

![split](figures/ml_split_comparison.png)

![cm](figures/ml_confusion_matrix.png)

![shap](figures/ml_shap_summary.png)

![beeswarm](figures/ml_shap_beeswarm.png)

Reading: the gap between the random and the time-based split is the cost of distribution shift (new aircraft, weapons, theatres and a new reporting system after 1971). The time-based number is the honest one.
