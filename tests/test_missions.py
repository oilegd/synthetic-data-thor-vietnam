"""thor synth-missions: mission key, parent/child split, structure metrics and the stage."""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest

from thor_synth import missions as M
from thor_synth.config import Settings
from thor_synth.synth import LATLON

KEY = M.KEY


def planted(
    n_missions: int = 40, size: int = 4, seed: int = 0
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Missions whose records share a weapon and sit within ~1 km of each other."""
    rng = np.random.default_rng(seed)
    weapons = ["MK-82", "CBU-24", "M-117", "20MM"]
    parent = pl.DataFrame({KEY: [f"m{i:03d}" for i in range(n_missions)]})
    rows = []
    for i in range(n_missions):
        lat, lon = rng.uniform(12, 22), rng.uniform(102, 108)
        w = weapons[i % len(weapons)]
        for _ in range(size):
            rows.append(
                {
                    KEY: f"m{i:03d}",
                    "WEAPONTYPE": w,
                    LATLON: f"{lat + rng.normal(0, 0.003):.5f},{lon + rng.normal(0, 0.003):.5f}",
                }
            )
    return parent, pl.DataFrame(rows)


def test_structure_measures_coherence_spread_and_sizes() -> None:
    parent, child = planted()
    s = M.structure(parent, child, ["WEAPONTYPE"], max_records=10)
    assert s["missions"] == 40 and s["records"] == 160
    assert s["records_per_mission_mean"] == 4 and s["share_single_record"] == 0
    assert s["coherence"]["WEAPONTYPE"] == 1.0
    assert s["median_spread_km"] < 2
    assert sum(s["size_hist"]) == pytest.approx(1.0) and s["size_hist"][4] == pytest.approx(1.0)
    # a mission without records and one above the cap are counted
    extra = pl.DataFrame({KEY: ["empty"]})
    big = pl.DataFrame(
        {KEY: ["big"] * 12, "WEAPONTYPE": ["MK-82"] * 12, LATLON: ["16.0,106.0"] * 12}
    )
    s2 = M.structure(
        pl.concat([parent, extra, pl.DataFrame({KEY: ["big"]})]),
        pl.concat([child, big]),
        ["WEAPONTYPE"],
        10,
    )
    assert s2["share_empty"] == pytest.approx(1 / 42)
    assert s2["share_over_max"] == pytest.approx(1 / 42)
    assert s2["size_hist"][-1] == pytest.approx(1 / 42)


def test_shuffled_keeps_sizes_and_breaks_coherence() -> None:
    parent, child = planted()
    shuf = M.shuffled(child, seed=1)
    assert shuf.group_by(KEY).len().sort(KEY).equals(child.group_by(KEY).len().sort(KEY))
    real = M.structure(parent, child, ["WEAPONTYPE"], 10)
    s = M.structure(parent, shuf, ["WEAPONTYPE"], 10)
    assert s["coherence"]["WEAPONTYPE"] < 0.2 < real["coherence"]["WEAPONTYPE"]
    assert s["median_spread_km"] > 100 * real["median_spread_km"]


def test_haversine_known_distance() -> None:
    # Hanoi - Ho Chi Minh City, about 1,140 km
    d = M.haversine_km(
        np.array([21.0285]), np.array([105.8542]), np.array([10.7769]), np.array([106.7009])
    )
    assert 1_130 < d[0] < 1_150
    assert (
        M.haversine_km(np.array([16.0]), np.array([106.0]), np.array([16.0]), np.array([106.0]))[0]
        == 0
    )


def test_tvd() -> None:
    assert M.tvd([0.5, 0.5, 0], [0.5, 0.5, 0]) == 0
    assert M.tvd([1, 0], [0, 1]) == 1
    assert M.tvd([0.6, 0.4], [0.5, 0.5]) == pytest.approx(0.1)


def test_assign_columns_uses_within_mission_constancy(cfg: Settings) -> None:
    mc = cfg.missions
    rng = np.random.default_rng(0)
    n = 300
    keys = np.repeat(np.arange(n // 3), 3)
    data = {KEY: [f"k{k}" for k in keys]}
    for c in mc.key:
        data[c] = [f"{c}{k % 7}" for k in keys] if c != cfg.ingest.date_column else ["x"] * n
    for c in mc.columns:
        data[c] = rng.choice(["a", "b", "c"], n).tolist()  # varies inside missions
    const = mc.columns[0]
    data[const] = [f"v{k % 5}" for k in keys]  # constant inside every mission
    df = pl.DataFrame(data)
    parent, child, table = M.assign_columns(df, cfg)
    assert const in parent and const not in child
    assert set(mc.columns) - {const} <= set(child)
    key_attrs = [c for c in mc.key if c != cfg.ingest.date_column and c not in mc.columns]
    assert set(key_attrs) <= set(parent)  # few categories: a mission attribute
    row = table.filter(pl.col("column") == const).row(0, named=True)
    assert row["constant_share"] == 1.0 and row["table"] == "missions"
    assert table.filter(pl.col("column") == LATLON)["table"].item().startswith("records")


def test_assign_columns_without_multi_record_missions_keeps_columns_per_record(
    cfg: Settings,
) -> None:
    mc = cfg.missions
    data = {KEY: [f"k{i}" for i in range(20)]}
    for c in dict.fromkeys([*mc.key, *mc.columns]):
        data[c] = ["x"] * 20
    parent, child, table = M.assign_columns(pl.DataFrame(data), cfg)
    assert set(mc.columns) <= set(child) and not set(mc.columns) & set(parent)
    assert table.filter(pl.col("column").is_in(mc.columns))["constant_share"].null_count() == len(
        mc.columns
    )


def test_split_is_by_mission_and_complete() -> None:
    parent, child = planted(n_missions=50)
    parts = M.split(parent, child, 0.2, seed=3)
    tr, ho = set(parts["train_parent"][KEY]), set(parts["holdout_parent"][KEY])
    assert not tr & ho and len(ho) == 10 and tr | ho == set(parent[KEY])
    assert set(parts["holdout_child"][KEY]) <= ho and set(parts["train_child"][KEY]) <= tr
    assert parts["train_child"].height + parts["holdout_child"].height == child.height


class FakeMissionGenerator:
    """Stand-in for the two-table MOSTLY AI generator with the same contract.

    It copies whole training missions under new keys, so the structure is the real one; it is
    *not* a synthesiser and exists only to test the stage's bookkeeping and evaluation.
    """

    def __init__(self, cfg: Settings, seed: int = 0) -> None:
        d = cfg.paths.missions_dir
        self.parent = pl.read_parquet(d / "train_parent.parquet")
        self.child = pl.read_parquet(d / "train_child.parquet")
        self.rng = np.random.default_rng(seed)

    def sample(self, n: int) -> tuple[pl.DataFrame, pl.DataFrame]:
        idx = self.rng.integers(0, self.parent.height, n)
        p = self.parent[idx.tolist()].with_columns(pl.Series("_new", [f"s{i}" for i in range(n)]))
        mapping = p.select(pl.col(KEY), pl.col("_new"))
        c = mapping.join(self.child, on=KEY, how="inner").drop(KEY).rename({"_new": KEY})
        return p.drop(KEY).rename({"_new": KEY}).select(self.parent.columns), c.select(
            self.child.columns
        )


@pytest.fixture(scope="module")
def missions_run(ingested: Settings) -> tuple[Settings, dict]:
    # the stage writes its splits before sampling, so the stub reads them lazily
    class Lazy:
        def __init__(self) -> None:
            self.inner: FakeMissionGenerator | None = None

        def sample(self, n: int) -> tuple[pl.DataFrame, pl.DataFrame]:
            self.inner = self.inner or FakeMissionGenerator(ingested)
            return self.inner.sample(n)

    summary = M.run(ingested, force=True, quiet=True, generator=Lazy())
    assert summary is not None
    return ingested, summary


def test_stage_outputs_and_report(missions_run: tuple[Settings, dict]) -> None:
    cfg, s = missions_run
    for path in M.outputs(cfg):
        assert path.exists(), path
    d = cfg.paths.missions_dir
    syn_p = pl.read_parquet(d / "synthetic_missions.parquet")
    syn_c = pl.read_parquet(d / "synthetic_records.parquet")
    train_p = pl.read_parquet(d / "train_parent.parquet")
    hold_p = pl.read_parquet(d / "holdout_parent.parquet")
    assert syn_p.height == train_p.height
    assert set(syn_c[KEY]) <= set(syn_p[KEY])  # every record belongs to a synthetic mission
    assert not set(train_p[KEY]) & set(hold_p[KEY])
    assert s["data"]["missions_sampled"] == train_p.height + hold_p.height
    assert s["data"]["records_sampled"] <= s["data"]["records_with_key"]
    sizes = (
        pl.concat([pl.read_parquet(d / f"{n}_child.parquet") for n in ("train", "holdout")])
        .group_by(KEY)
        .len()
    )
    assert sizes["len"].max() <= cfg.missions.max_records
    assert set(s["parent_columns"]).isdisjoint(s["child_columns"])
    assert set(s["parent_columns"]) | set(s["child_columns"]) >= set(cfg.missions.columns)
    assert {"year", "month", "day"} <= set(train_p.columns)
    assert LATLON in syn_c.columns
    assert s["qa"] == {"skipped": "missions.qa is false"}
    assert 0 <= s["size_tvd"] <= 1
    report = (cfg.paths.reports_dir / "missions.md").read_text(encoding="utf-8")
    assert "unexploded-ordnance" in report and "Shuffled" in report and "Users" not in report
    saved = json.loads((cfg.paths.tables_dir / "missions_summary.json").read_text(encoding="utf-8"))
    assert saved["structure"]["real"]["missions"] == hold_p.height
    coh = pl.read_csv(cfg.paths.tables_dir / "missions_coherence.csv")
    assert set(coh.columns) == {"column", "real", "synthetic", "shuffled"}
    for v in coh.select(pl.exclude("column")).to_numpy().ravel():
        assert math.isnan(v) or 0 <= v <= 1


def test_stage_is_idempotent_without_a_stub(missions_run: tuple[Settings, dict]) -> None:
    cfg, _ = missions_run
    # outputs exist and the stage was marked: the real (MOSTLY AI) path is not started again
    assert M.run(cfg) is None


def test_reuse_reevaluates_the_saved_missions(missions_run: tuple[Settings, dict]) -> None:
    cfg, first = missions_run
    again = M.run(cfg, reuse=True)  # no generator and no training: reads the saved tables
    assert again is not None
    assert again["structure"] == first["structure"]
    assert again["timings"] == first["timings"] and again["qa"] == first["qa"]
    assert LATLON in again["structure"]["real"]["coherence"]


def test_reuse_needs_a_finished_run(tmp_path) -> None:
    from conftest import make_cfg

    with pytest.raises(FileNotFoundError, match="--reuse"):
        M.run(make_cfg(tmp_path), reuse=True)


def test_load_rejects_missing_columns(ingested: Settings) -> None:
    bad = ingested.model_copy(deep=True)
    bad.missions.columns = [*bad.missions.columns, "NOT_A_COLUMN"]
    with pytest.raises(ValueError, match="NOT_A_COLUMN"):
        M.load(bad)


# --------------------------------------------------------------------------- real MOSTLY AI
@pytest.mark.slow
def test_mostly_ai_two_table_tiny_run(tmp_path) -> None:
    """Train a tiny two-table generator in local mode and check the synthetic missions."""
    from conftest import make_cfg

    from thor_synth import ingest

    cfg = make_cfg(tmp_path, "missions.n_missions=400")
    ingest.run(cfg, force=True)
    s = M.run(cfg, force=True, quiet=True)
    assert s is not None
    d = cfg.paths.missions_dir
    syn_p = pl.read_parquet(d / "synthetic_missions.parquet")
    syn_c = pl.read_parquet(d / "synthetic_records.parquet")
    assert syn_p.height == pl.read_parquet(d / "train_parent.parquet").height
    assert syn_c.height > 0 and set(syn_c[KEY]) <= set(syn_p[KEY])
    assert (d / "generator.zip").stat().st_size > 10_000
    assert s["timings"]["training_s"] > 0
