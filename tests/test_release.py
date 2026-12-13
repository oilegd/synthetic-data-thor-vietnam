"""thor release: the filled store as a Hugging Face dataset (built, checked and pushed offline)."""

from __future__ import annotations

import itertools
import json
import shutil
from types import SimpleNamespace
from typing import Any

import httpx2
import polars as pl
import pytest
import yaml
from conftest import make_cfg, make_filled
from huggingface_hub.errors import RepositoryNotFoundError
from pydantic import ValidationError

from thor_synth import release as R
from thor_synth.config import ReleaseCfg, Settings
from thor_synth.geo import PRECISION_COL
from thor_synth.io import ID_COL

REPO = "someone/thor-test"


@pytest.fixture(scope="module")
def released(ingested: Settings, tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, dict]:
    cfg = make_cfg(tmp_path_factory.mktemp("release"))
    n_real, n_imp = make_filled(ingested, cfg)
    summary = R.run(cfg, repo_id=REPO)
    return cfg, {"real": n_real, "impute": n_imp, "summary": summary}


def _int_keys(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col("year").cast(pl.Int64), pl.col("month").cast(pl.Int64))


def test_yearly_files_hold_exactly_the_filled_store(released: tuple[Settings, dict]) -> None:
    cfg, info = released
    data = R.release_dir(cfg) / "data"
    store = pl.scan_parquet(
        cfg.paths.filled_dir / "**" / "*.parquet", hive_partitioning=True
    ).collect()
    rel = pl.read_parquet(data / "*.parquet")
    years = sorted(store["year"].unique().to_list())
    assert sorted(p.name for p in data.glob("*.parquet")) == [
        f"thor_filled-{y}.parquet" for y in years
    ]
    assert rel.height == store.height == info["real"] + info["impute"]
    assert rel.columns[-3:] == [PRECISION_COL, "year", "month"]  # the one column a release adds
    assert (rel.schema["year"], rel.schema["month"]) == (pl.Int16, pl.Int8)
    assert rel.schema[PRECISION_COL] == pl.Float32
    key = [ID_COL, "is_synthetic"]
    stored = rel.drop(PRECISION_COL)
    assert _int_keys(stored).sort(key).equals(_int_keys(store.select(stored.columns)).sort(key))
    for path in data.glob("*.parquet"):  # sorted by date inside every file
        assert pl.read_parquet(path)[cfg.ingest.date_column].drop_nulls().is_sorted()
    assert info["summary"]["subsets"] == {"original": info["real"], "impute": info["impute"]}


def test_documents_describe_the_release_and_its_licence(released: tuple[Settings, dict]) -> None:
    cfg, _ = released
    out = R.release_dir(cfg)
    card = (out / "README.md").read_text(encoding="utf-8")
    header = yaml.safe_load(card.split("---\n")[1])
    assert header["license"] == "cc-by-4.0"
    assert header["configs"][0]["data_files"][0]["path"] == "data/*.parquet"
    assert f'pl.scan_parquet("hf://datasets/{REPO}/data/*.parquet")' in card
    assert f'load_dataset("{REPO}")' in card
    assert "hive_partitioning" not in card
    assert "https://creativecommons.org/licenses/by/4.0/" in card
    assert "17 U.S.C. § 105" in card  # the source records stay public domain
    assert "unexploded-ordnance" in card
    sheet = (out / "datasheet.md").read_text(encoding="utf-8")
    assert f"Published at https://huggingface.co/datasets/{REPO}." in sheet
    assert "partition keys" not in sheet
    assert "| `year` | Int16 | year of MSNDATE |" in sheet
    assert (
        f"| `{PRECISION_COL}` | Float32 | best accuracy of the recorded target coordinate" in sheet
    )
    assert f"`WEAPONTYPECLASS`, `{PRECISION_COL}`." in sheet
    meta = json.loads((out / "croissant.json").read_text(encoding="utf-8"))
    assert meta["license"] == "https://creativecommons.org/licenses/by/4.0/"
    assert meta["url"] == f"https://huggingface.co/datasets/{REPO}"
    assert meta["distribution"][0]["includes"] == "data/*.parquet"
    assert {"year", "month", ID_COL, "is_synthetic", PRECISION_COL} <= {
        f["name"] for f in meta["recordSet"][0]["field"]
    }


def test_precision_only_for_recorded_coordinates(ingested: Settings) -> None:
    lat, lon = ingested.ingest.lat_column, ingested.ingest.lon_column
    dms, grid = "DDMMSSN DDDMMSSE", "##ABC111222"
    rows = [  # format, latitude, columns the generator filled, expected metres
        (dms, 17.5, None, 31.133),
        (grid, 17.5, None, 100.0),
        (grid, 17.5, "WEAPONTYPECLASS", 100.0),  # an imputed copy that kept its coordinate
        (dms, 17.5, f"{lat},{lon}", None),  # a generated coordinate has no recorded accuracy
        (dms, None, None, None),  # a format, but 000000S0000000W behind it
        (None, 17.5, None, None),
        ("SOMETHING ELSE", 17.5, None, None),
    ]
    df = pl.DataFrame(
        rows,
        schema={"TGTORIGCOORDSFORMAT": pl.String, lat: pl.Float64, "filled_columns": pl.String, "want": pl.Float32},
        orient="row",
    ).with_columns(pl.lit(105.0).alias(lon))  # fmt: skip
    (expr,) = R.precision_column(ingested, df.columns)
    got = df.select(expr)
    assert got.schema == {PRECISION_COL: pl.Float32}
    assert got[PRECISION_COL].to_list() == pytest.approx(df["want"].to_list(), nan_ok=True)
    assert R.precision_column(ingested, [lat, lon, "filled_columns"]) == []  # no format column


@pytest.mark.usefixtures("posix_paths_for_mlcroissant")
def test_croissant_reads_the_released_records(released: tuple[Settings, dict]) -> None:
    import mlcroissant as mlc

    cfg, _ = released
    ds = mlc.Dataset(jsonld=str(R.release_dir(cfg) / "croissant.json"))
    rows = list(itertools.islice(ds.records("records"), 3))
    assert len(rows) == 3
    assert any(k.endswith("year") for k in rows[0])


def test_verify_rejects_a_tampered_release(
    released: tuple[Settings, dict], tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _ = released
    copy = tmp_path / "rel"
    shutil.copytree(R.release_dir(cfg), copy)
    readme = copy / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8") + "\nC:\\Users\\someone\\thor\n", encoding="utf-8"
    )
    first = sorted((copy / "data").glob("*.parquet"))[0]
    df = pl.read_parquet(first)
    df.slice(1).with_columns(
        ((pl.col("month") % 12) + 1).cast(pl.Int8).alias("month")
    ).write_parquet(first)
    with pytest.raises(RuntimeError) as err:
        R.verify(cfg, copy)
    msg = str(err.value)
    assert "row counts differ" in msg
    assert "disagree with" in msg
    assert "README.md contains a local path" in msg
    monkeypatch.setattr(cfg.card, "license", "cc0-1.0")
    with pytest.raises(RuntimeError, match="licence"):
        R.verify(cfg, R.release_dir(cfg))


def test_run_skips_an_up_to_date_build_and_rebuilds_for_another_repo(
    released: tuple[Settings, dict],
) -> None:
    cfg, _ = released
    data = R.release_dir(cfg) / "data"
    stamp = {p.name: p.stat().st_mtime_ns for p in data.glob("*.parquet")}
    R.run(cfg, repo_id=REPO)
    assert {p.name: p.stat().st_mtime_ns for p in data.glob("*.parquet")} == stamp
    R.run(cfg, repo_id="other/name")
    assert 'load_dataset("other/name")' in (R.release_dir(cfg) / "README.md").read_text(
        encoding="utf-8"
    )
    R.run(cfg, repo_id=REPO)  # leave the module fixture as it was
    assert R.built_for(cfg) == REPO


# --------------------------------------------------------------------------- push (no network)
class FakeHub:
    """Records the calls `push` makes; `existing` is None or the repo's privacy."""

    def __init__(self, existing: bool | None = None, user: str = "me") -> None:
        self.existing, self.user, self.calls = existing, user, []

    def whoami(self) -> dict[str, Any]:
        return {"name": self.user}

    def repo_info(self, repo_id: str, repo_type: str) -> SimpleNamespace:
        self.calls.append(("repo_info", repo_id, repo_type))
        if self.existing is None:
            url = f"https://huggingface.co/api/datasets/{repo_id}"
            response = httpx2.Response(404, request=httpx2.Request("GET", url))
            raise RepositoryNotFoundError("not found", response=response)
        return SimpleNamespace(private=self.existing)

    def create_repo(self, repo_id: str, repo_type: str, private: bool) -> None:
        self.calls.append(("create_repo", repo_id, repo_type, private))

    def upload_folder(self, **kw: Any) -> None:
        self.calls.append(("upload_folder", kw))


def _names(hub: FakeHub) -> list[str]:
    return [c[0] for c in hub.calls]


def test_push_creates_a_private_dataset_and_uploads_only_the_release(
    released: tuple[Settings, dict],
) -> None:
    cfg, _ = released
    hub = FakeHub()
    url = R.push(cfg, REPO, api=hub)
    assert url == f"https://huggingface.co/datasets/{REPO}"
    assert hub.calls[1] == ("create_repo", REPO, "dataset", True)
    up = hub.calls[2][1]
    assert up["repo_type"] == "dataset" and up["folder_path"] == R.release_dir(cfg)
    assert "release_summary.json" not in up["allow_patterns"]
    assert up["delete_patterns"] == ["data/*.parquet"]


def test_push_public_flag_and_existing_repositories(released: tuple[Settings, dict]) -> None:
    cfg, _ = released
    hub = FakeHub()
    R.push(cfg, REPO, public=True, api=hub)
    assert hub.calls[1] == ("create_repo", REPO, "dataset", False)
    hub = FakeHub(existing=True)  # private repo: keep it, upload
    R.push(cfg, REPO, api=hub)
    assert _names(hub) == ["repo_info", "upload_folder"]
    hub = FakeHub(existing=False)  # public repo: refuse without --public
    with pytest.raises(RuntimeError, match="exists and is public"):
        R.push(cfg, REPO, api=hub)
    assert "upload_folder" not in _names(hub)
    hub = FakeHub(existing=False)
    R.push(cfg, REPO, public=True, api=hub)
    assert _names(hub) == ["repo_info", "upload_folder"]  # never changes visibility


def test_repo_id_comes_from_the_argument_the_config_or_the_login(
    released: tuple[Settings, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _ = released
    hub = FakeHub(user="me")
    assert R.resolve_repo_id(cfg, "a/b", hub) == "a/b"
    monkeypatch.setattr(cfg.release, "repo_id", "c/d")
    assert R.resolve_repo_id(cfg, None, hub) == "c/d"
    monkeypatch.setattr(cfg.release, "repo_id", None)
    assert R.resolve_repo_id(cfg, None, hub) == f"me/{cfg.card.name}"


@pytest.mark.parametrize("bad", ["noslash", "a/b/c", "/name", "owner/"])
def test_config_rejects_a_malformed_repo_id(bad: str) -> None:
    with pytest.raises(ValidationError):
        ReleaseCfg(repo_id=bad)
