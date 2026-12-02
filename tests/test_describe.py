from __future__ import annotations

import polars as pl

from thor_synth import describe
from thor_synth.io import scan_thor


def test_tonnage_proxy(cfg) -> None:
    df = pl.DataFrame(
        {
            "WEAPONTYPECLASS": ["GP_BOMB", "GP_BOMB", "GUN", "GP_BOMB", "CLUSTER"],
            "NUMWEAPONSDELIVERED": [4, 5000, 100, None, 2],
            "WEAPONTYPEWEIGHT": [500, 500, 50, 500, 0],
        }
    )
    tons = df.select(describe.tonnage_expr(cfg)).to_series().to_list()
    # 4 x 500 lb = 1 short ton; >max weapons, guns, missing counts and zero weights -> 0
    assert tons == [1.0, 0.0, 0.0, 0.0, 0.0]


def test_describe_outputs(ingested) -> None:
    describe.run(ingested, force=True)
    t = ingested.paths.tables_dir
    by_month = pl.read_csv(t / "records_by_month.csv")
    total = scan_thor(ingested).select(pl.len()).collect().item()
    assert by_month["records"].sum() == total
    assert pl.read_csv(t / "records_by_phase.csv")["records"].sum() == total
    nulls = pl.read_csv(t / "null_rate_by_year.csv")
    assert nulls["null_pct"].is_between(0, 100).all()
    for name in ["monthly_activity", "top_categories", "null_rate_heatmap", "day_night_by_year"]:
        assert (ingested.paths.figures_dir / f"{name}.png").stat().st_size > 10_000
    report = (ingested.paths.reports_dir / "descriptive.md").read_text(encoding="utf-8")
    assert "figures/monthly_activity.png" in report
