# Synthetic missions (two-table MOSTLY AI generator)

> **Not for operational use.** Synthetic missions are statistical artefacts. They must not be used for unexploded-ordnance (UXO) clearance or any real-world targeting or safety decision. Data: USAF Theater History of Operations (THOR), data.mil.

A mission is one value of (MSNDATE, MISSIONID, AIRCRAFT_ROOT). The data hold 2,196,982 such missions with 4,654,268 records; 8 missions with more than 40 records (355 records, largest 47) are left out. 30,000 missions (63,181 records) were drawn at random and split 80%/20% by mission. The generator was trained locally (MOSTLY AI SDK, MOSTLY_AI/Small, at most 15 min per table) and generated as many missions as the training split.

## Which columns describe the mission

A column goes to the mission table when its value is the same for every record of at least 95% of the multi-record missions; otherwise it varies by record (also when the sample has no multi-record mission to measure it on).

| column | constant within a mission | table |
|---|---:|---|
| `AIRCRAFT_ROOT` | – | missions (key) |
| `MILSERVICE` | 99.9% | missions |
| `TAKEOFFLOCATION` | 99.0% | missions |
| `MFUNC_DESC` | 96.1% | missions |
| `PERIODOFDAY` | 99.2% | missions |
| `TGTCOUNTRY` | 98.0% | missions |
| `TGTTYPE` | 70.8% | records |
| `WEAPONTYPE` | 26.4% | records |
| `WEAPONTYPECLASS` | 34.3% | records |
| `NUMWEAPONSDELIVERED` | 17.5% | records |
| `WEAPONTYPEWEIGHT` | 30.1% | records |
| `LATLON` | – | records (coordinates) |

## Structure: real, synthetic and shuffled

*Shuffled* deals the real holdout records out at random to missions of the same sizes. It is the mission structure a record-by-record generator would give: right marginals, no coherence.

![missions](figures/missions_structure.png)

| measure | real (holdout) | synthetic | shuffled |
|---|---:|---:|---:|
| missions | 6,000 | 24,000 | 6,000 |
| records | 12,608 | 50,433 | 12,608 |
| records per mission, mean | 2.10 | 2.10 | 2.10 |
| records per mission, p90 | 4 | 4 | 4 |
| single-record missions | 48.7% | 49.7% | 48.7% |
| missions without records | 0.0% | 0.0% | 0.0% |
| median target spread (km, max distance to the mission's centroid) | 0.0 | 89.2 | 303.2 |
| records agree on `TGTTYPE` | 71.8% | 42.2% | 11.2% |
| records agree on `WEAPONTYPE` | 26.4% | 18.7% | 18.5% |
| records agree on `WEAPONTYPECLASS` | 34.4% | 34.7% | 20.7% |
| records agree on `LATLON` | 69.4% | 7.4% | 3.5% |

Records-per-mission distribution, TVD real vs synthetic: 0.021.

## mostlyai-qa (missions as context)

Accuracy compares the distributions of synthetic and real training records (1 = identical), including record-to-mission (context) pairs; coherence scores the sequence of records within a mission. Full report: [`missions_qa.html`](missions_qa.html) (not committed; rebuilt by the stage).

| metric | value |
|---|---:|
| accuracy, overall | 0.907 |
| accuracy, univariate | 0.966 |
| accuracy, bivariate | 0.918 |
| accuracy, coherence | 0.888 |
| accuracy, trivariate | 0.857 |

## Files

- `data/processed/missions/`: training and holdout tables, `synthetic_missions.parquet`, `synthetic_records.parquet` (`mission_id` links them), `generator.zip`.
- `reports/tables/missions_summary.json`, `missions_columns.csv`, `missions_coherence.csv`.
