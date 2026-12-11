# Synthetic missions (two-table MOSTLY AI generator)

> **Not for operational use.** Synthetic missions are statistical artefacts. They must not be used for unexploded-ordnance (UXO) clearance or any real-world targeting or safety decision. Data: USAF Theater History of Operations (THOR), data.mil.

A mission is one value of (MSNDATE, MISSIONID, AIRCRAFT_ROOT). The data hold 2,196,982 such missions with 4,654,268 records; 8 missions with more than 40 records (355 records, largest 47) are left out. 30,000 missions (63,470 records) were drawn at random and split 80%/20% by mission. The generator was trained locally (MOSTLY AI SDK, MOSTLY_AI/Small, at most 15 min per table) and generated as many missions as the training split.

## Which columns describe the mission

A column goes to the mission table when its value is the same for every record of at least 95% of the multi-record missions; otherwise it varies by record (also when the sample has no multi-record mission to measure it on).

| column | constant within a mission | table |
|---|---:|---|
| `AIRCRAFT_ROOT` | – | missions (key) |
| `MILSERVICE` | 99.9% | missions |
| `TAKEOFFLOCATION` | 99.1% | missions |
| `MFUNC_DESC` | 95.9% | missions |
| `PERIODOFDAY` | 99.3% | missions |
| `TGTCOUNTRY` | 98.1% | missions |
| `TGTTYPE` | 71.1% | records |
| `WEAPONTYPE` | 25.2% | records |
| `WEAPONTYPECLASS` | 33.4% | records (looked up from WEAPONTYPE) |
| `NUMWEAPONSDELIVERED` | 16.6% | records |
| `WEAPONTYPEWEIGHT` | 29.2% | records (looked up from WEAPONTYPE) |
| `TARGET_LATLON` | – | missions (target coordinates) |
| `AT_TARGET` | – | records (at the target?) |
| `OFFSET_NORTH_KM` | – | records (km from the target) |
| `OFFSET_EAST_KM` | – | records (km from the target) |

**Target coordinates.** `TARGET_LATLON` is the coordinate most records of the mission share. A record says whether it is at that target (`AT_TARGET`) and, if not, how many km north and east of it (`OFFSET_NORTH_KM`, `OFFSET_EAST_KM`); its own coordinate (`LATLON`) is rebuilt from the two. A generator that draws a coordinate for every record cannot learn that most missions strike one point; this layout states it.

**Looked-up columns.** `WEAPONTYPECLASS` follows from `WEAPONTYPE`, `WEAPONTYPEWEIGHT` follows from `WEAPONTYPE`: these are not generated but looked up in the real records after generation, so a synthetic record cannot contradict itself.

## Structure: real, synthetic and shuffled

*Shuffled* deals the real holdout records out at random to missions of the same sizes. It is the mission structure a record-by-record generator would give: right marginals, no coherence.

![missions](figures/missions_structure.png)

| measure | real (holdout) | synthetic | shuffled |
|---|---:|---:|---:|
| missions | 6,000 | 24,000 | 6,000 |
| records | 12,789 | 51,316 | 12,789 |
| records per mission, mean | 2.13 | 2.14 | 2.13 |
| records per mission, p90 | 4 | 4 | 4 |
| single-record missions | 48.8% | 47.5% | 48.8% |
| missions without records | 0.0% | 0.0% | 0.0% |
| median target spread (km, max distance to the mission's centroid) | 0.0 | 0.0 | 314.7 |
| all records within 1 km of the mission's centroid | 77.7% | 75.2% | 0.0% |
| all records within 5 km of the mission's centroid | 81.1% | 77.3% | 0.2% |
| all records within 25 km of the mission's centroid | 88.8% | 83.8% | 2.1% |
| records agree on `TGTTYPE` | 70.8% | 69.1% | 11.1% |
| records agree on `WEAPONTYPE` | 24.5% | 25.2% | 17.3% |
| records agree on `WEAPONTYPECLASS` | 32.9% | 31.2% | 19.8% |
| records agree on `LATLON` | 68.1% | 68.1% | 2.9% |

Records-per-mission distribution, TVD real vs synthetic: 0.020.

## mostlyai-qa (missions as context)

Accuracy compares the distributions of synthetic and real training records (1 = identical), including record-to-mission (context) pairs; coherence scores the sequence of records within a mission. Full report: [`missions_qa.html`](missions_qa.html) (not committed; rebuilt by the stage).

| metric | value |
|---|---:|
| accuracy, overall | 0.949 |
| accuracy, univariate | 0.977 |
| accuracy, bivariate | 0.939 |
| accuracy, coherence | 0.970 |
| accuracy, trivariate | 0.908 |

## Files

- `data/processed/missions/`: training and holdout tables, `synthetic_missions.parquet`, `synthetic_records.parquet` (`mission_id` links them), `generator.zip`.
- `reports/tables/missions_summary.json`, `missions_columns.csv`, `missions_coherence.csv`.
