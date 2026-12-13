"""Configuration loading and validation.

`config/default.yaml` is the single source of truth. Additional YAML files are merged on top
(OmegaConf), then dot-list overrides (``key.sub=value``), and the result is validated with
pydantic so that typos fail loudly instead of silently falling back to defaults.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- sections
class PathsCfg(_Strict):
    raw_csv: Path
    interim_dir: Path
    processed_dir: Path
    reports_dir: Path
    docs_dir: Path
    phases_file: Path
    weapon_classes_file: Path
    log_dir: Path
    references_file: Path = Path("config/references.yaml")
    external_dir: Path = Path("data/external")
    weapons_glossary: Path = Path("data/raw/THOR_Vietnam_Weapons_Glossary.csv")
    aircraft_glossary: Path = Path("data/raw/THOR_Vietnam_Aircraft_Glossary.csv")
    cambodia_sites: Path = Path("data/external/cambodia-sites-targeted-in-us-bombing-1965-1975.csv")

    # Derived locations (kept here so every module agrees on them).
    @property
    def thor_dir(self) -> Path:
        return self.processed_dir / "thor"

    @property
    def quarantine_dir(self) -> Path:
        return self.processed_dir / "thor_quarantine"

    @property
    def filled_dir(self) -> Path:
        return self.processed_dir / "thor_filled"

    @property
    def synth_dir(self) -> Path:
        return self.processed_dir / "synth"

    @property
    def models_dir(self) -> Path:
        return self.processed_dir / "models"

    @property
    def tda_dir(self) -> Path:
        return self.processed_dir / "tda"

    @property
    def stages_dir(self) -> Path:
        return self.processed_dir / "_stages"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.reports_dir / "tables"

    @property
    def maps_dir(self) -> Path:
        return self.reports_dir / "maps"

    @property
    def quality_dir(self) -> Path:
        return self.processed_dir / "quality"

    @property
    def panel_dir(self) -> Path:
        return self.processed_dir / "panel"

    @property
    def missions_dir(self) -> Path:
        return self.processed_dir / "missions"


class RuntimeCfg(_Strict):
    duckdb_memory_limit: str = "6GB"
    duckdb_threads: int | None = None


class BBox(_Strict):
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


class GapIgnore(_Strict):
    start: dt.date
    end: dt.date
    reason: str
    group_value: str | None = None  # None = applies to the month level and every group


class GapDocumented(_Strict):
    start: dt.date
    end: dt.date
    source: str  # the primary source that reports the loss


class GapsCfg(_Strict):
    window_months: int = 13
    low_ratio: float = 0.35
    min_expected: int = 500
    by: list[str] = Field(default_factory=list)
    ignore: list[GapIgnore] = Field(default_factory=list)
    # Why a flagged month is short (the `cause` column of the gap tables):
    #   out_of_coverage  the whole month lies before `coverage_start`
    #   documented_loss  a primary source reports the records as lost (`documented`)
    #   statistical      neither: the month is only far below its neighbours
    coverage_start: dt.date | None = None
    coverage_source: str | None = None
    documented: list[GapDocumented] = Field(default_factory=list)
    # false: months before the record starts are reported but never filled
    fill_out_of_coverage: bool = False


class IngestCfg(_Strict):
    engine: Literal["polars", "duckdb", "auto"] = "auto"
    benchmark_rows: int = 300_000
    keep_sanitized_csv: bool = False
    infer_schema_rows: int = 200_000
    numeric_parse_threshold: float = 0.995
    string_columns: list[str] = Field(default_factory=list)
    string_column_patterns: list[str] = Field(default_factory=list)
    null_tokens: list[str] = Field(default_factory=list)
    numeric_null_sentinels: list[float] = Field(default_factory=list)
    allowed_values: dict[str, list[str]] = Field(default_factory=dict)
    date_column: str = "MSNDATE"
    date_formats: list[str]
    lat_column: str
    lon_column: str
    bbox: BBox
    drop_invalid_coords: bool = False
    compression: str = "zstd"
    compression_level: int = 3
    gaps: GapsCfg = Field(default_factory=GapsCfg)


class TonnageCfg(_Strict):
    max_weapons_per_record: int = 1000
    ordnance_classes: list[str]


class DescribeCfg(_Strict):
    top_n: int = 15
    tonnage: TonnageCfg


class SplitCfg(_Strict):
    train_end_year: int = 1970
    valid_year: int = 1971
    test_start_year: int = 1972


class OptunaCfg(_Strict):
    n_trials: int = 30
    timeout_seconds: int = 900
    n_estimators: int = 600
    # The search stops on wall-clock time, so its result depends on the machine. It is stored
    # with the reports (ml_best_params.json) and used again for the same setup.
    reuse: bool = True


class MLCfg(_Strict):
    target: str = "WEAPONTYPECLASS"
    sample_size: int = 500_000
    max_target_classes: int = 10
    min_class_count: int = 50
    max_categories: int = 254
    categorical_features: list[str]
    numeric_features: list[str]
    date_features: list[str]
    split: SplitCfg = Field(default_factory=SplitCfg)
    lgbm: dict[str, Any] = Field(default_factory=dict)
    early_stopping_rounds: int = 100
    # Weights tried per record, (n / (classes * n_class)) ** p: none p=0, sqrt p=0.5, balanced p=1.
    # The validation year picks one.
    class_weights: list[Literal["none", "sqrt", "balanced"]] = Field(
        default_factory=lambda: ["none", "sqrt", "balanced"], min_length=1
    )
    # Features left out in one extra fit, to report what they add.
    ablation_features: list[str] = Field(
        default_factory=lambda: ["NUMWEAPONSDELIVERED", "MFUNC_DESC", "SOURCERECORD"]
    )
    optuna: OptunaCfg = Field(default_factory=OptunaCfg)
    shap_sample: int = 5000


class MapperCfg(_Strict):
    sample_size: int = 20_000
    n_intervals: int = 12
    overlap_frac: float = 0.35
    eps: float = 0.35
    min_samples: int = 8


class TdaRegressionCfg(_Strict):
    enabled: bool = True
    n_splits: int = 5


class TdaCfg(_Strict):
    crs: str = "EPSG:32648"
    max_points: int = 3000
    sampling: Literal["fps", "random"] = "fps"
    dedup_grid_m: float = 500.0
    min_points: int = 50
    max_edge_length_km: float = 100.0
    significance_km: float = 25.0
    n_threads: int = -1
    mapper: MapperCfg = Field(default_factory=MapperCfg)
    regression: TdaRegressionCfg = Field(default_factory=TdaRegressionCfg)


class MapsCfg(_Strict):
    color_by: Literal["weapon_group", "campaign_phase"] = "weapon_group"
    lonboard_max_points: int = 1_500_000
    per_phase_max_points: int = 400_000
    raster_width: int = 1400
    raster_height: int = 1400
    basemap: Literal["contextily", "none"] = "contextily"
    tile_provider: str = "Esri.WorldGrayCanvas"
    web_basemap_style: str = "https://tiles.openfreemap.org/styles/positron"
    extent: BBox


class QaCfg(_Strict):
    enabled: bool = True
    max_sample_size_accuracy: int = 100_000
    max_sample_size_embeddings: int = 10_000


class SynthCfg(_Strict):
    sample_size: int = 200_000
    holdout_frac: float = 0.2
    generator_name: str = "thor-vietnam"
    model: str = "MOSTLY_AI/Small"
    max_training_time: float = 20.0
    max_epochs: float = 100.0
    max_sample_size: int | None = None
    value_protection: bool = False
    batch_size: int | None = None
    local_dir: Path = Path("data/interim/mostlyai")
    categorical_columns: list[str]
    numeric_columns: list[str]
    # derived column -> the column it is a function of. A derived column is never generated:
    # the generator learns the source column and the derived value is looked up in the real
    # records (so a weapon class or unit weight cannot contradict its weapon type).
    derived_columns: dict[str, str] = Field(default_factory=dict)
    # "YYYY-MM" months kept out of the generator's training data. `thor evaluate` fills them
    # as if they were gaps and compares the result with what was recorded (gap_backtest).
    holdout_months: list[str] = Field(
        default_factory=lambda: ["1966-09", "1968-09", "1970-09", "1972-09"]
    )
    qa: QaCfg = Field(default_factory=QaCfg)

    @field_validator("holdout_months")
    @classmethod
    def _months(cls, v: list[str]) -> list[str]:
        for m in v:
            dt.datetime.strptime(m, "%Y-%m")
        return sorted(dict.fromkeys(v))

    def backtest_months(self) -> list[tuple[int, int]]:
        """`holdout_months` as (year, month) pairs."""
        return [(int(m[:4]), int(m[5:7])) for m in self.holdout_months]

    @model_validator(mode="after")
    def _derived(self) -> SynthCfg:
        modelled = {*self.categorical_columns, *self.numeric_columns}
        for col, source in self.derived_columns.items():
            if col not in modelled:
                raise ValueError(f"synth.derived_columns: {col!r} is not a modelled column")
            if source not in self.categorical_columns or source in self.derived_columns:
                raise ValueError(
                    f"synth.derived_columns: the source {source!r} of {col!r} must be a "
                    "categorical column that is not derived itself"
                )
        return self


class ImputeTarget(_Strict):
    name: str
    where: str
    columns: list[str]


class ImputeCfg(_Strict):
    enabled: bool = True
    max_rows_per_target: int | None = 50_000
    draws: int = Field(default=10, ge=1)  # generations per record: one is stored, all are compared
    chunk_rows: int = Field(default=250_000, ge=1)  # rows per generation call (records x draws)
    country_check: bool = True  # store only coordinates inside the record's stated country
    targets: list[ImputeTarget] = Field(default_factory=list)


class TemporalCfg(_Strict):
    enabled: bool = True
    max_rows: int = 200_000
    levels: list[Literal["month", "month_country"]] = Field(
        default_factory=lambda: ["month", "month_country"]
    )


class RebalanceCfg(_Strict):
    enabled: bool = True
    column: str = "WEAPONTYPECLASS"
    min_share: float = 0.02
    max_rows: int = 20_000


class FillCfg(_Strict):
    impute: ImputeCfg = Field(default_factory=ImputeCfg)
    temporal: TemporalCfg = Field(default_factory=TemporalCfg)
    rebalance: RebalanceCfg = Field(default_factory=RebalanceCfg)


# --------------------------------------------------------------------------- quality
Severity = Literal["error", "warn", "info"]


class DuplicateRule(_Strict):
    name: str
    columns: list[str]
    source: str
    severity: Severity = "warn"
    max_share: float = 0.001  # of the records the rule applies to


def _default_m() -> dict[str, list[float]]:
    return {
        "MISSIONID": [0.90, 0.10],
        "NUMWEAPONSDELIVERED": [0.90, 0.10],
        "TGTTYPE": [0.90, 0.10],
        "time_over_target": [0.85, 0.12, 0.03],
        "distance": [0.85, 0.10, 0.03, 0.02],
    }


class SplinkCfg(_Strict):
    """Fuzzy version of a duplicate rule: pairs of one block that almost satisfy it (Splink).

    A Fellegi-Sunter model conditional on the block: ``m`` (how a record entered twice
    looks) is set here, ``u`` is estimated by EM over the block pairs and the prior comes
    from the exact rule (``prior_rule``) within the blocks.
    """

    enabled: bool = True
    months: list[str] = Field(default_factory=list)  # "YYYY-MM"; empty = every month
    require: list[str] = Field(default_factory=lambda: ["CALLSIGN", "WEAPONTYPE"])
    block: list[str] = Field(
        default_factory=lambda: ["MSNDATE", "AIRCRAFT_ROOT", "CALLSIGN", "WEAPONTYPE"]
    )
    prior_rule: str = "thor_faq"  # exact rule whose pairs (within the blocks) set the prior
    prior_recall: float = 0.8  # share of true duplicates the exact rule is assumed to catch
    default_prior: float = 0.01  # within-block prior when the exact rule finds no pair
    # P(comparison level | the two rows are one record entered twice), closest level first.
    # Columns with two values are exact-match comparisons; ``time_over_target`` has the
    # levels exact / within ``time_tolerance_minutes`` / else and ``distance`` one level per
    # ``distance_km`` threshold plus else.
    m: dict[str, list[float]] = Field(default_factory=_default_m)
    time_tolerance_minutes: int = 15
    distance_km: list[float] = Field(default_factory=lambda: [0.1, 1.0, 5.0])
    threshold: float = 0.5  # match probability: "more likely a duplicate than not"
    max_records: int = 250_000

    @model_validator(mode="after")
    def _check_m(self) -> SplinkCfg:
        levels = {"time_over_target": 3, "distance": len(self.distance_km) + 1}
        for name, ms in self.m.items():
            want = levels.get(name, 2)
            if len(ms) != want:
                raise ValueError(f"splink.m.{name}: {len(ms)} values for {want} levels")
            if abs(sum(ms) - 1) > 1e-6 or min(ms) <= 0:
                raise ValueError(f"splink.m.{name}: values must be positive and sum to 1")
        return self


class BoundariesCfg(_Strict):
    enabled: bool = True
    url: str | None = None
    file: str = "ne_50m_admin_0_countries.zip"  # cached under paths.external_dir
    name_field: str = "NAME"
    resolution_deg: float = 0.02
    buffer_km: float = 10.0
    split_lat: float = 17.0  # the 1954-1975 demarcation line (Ben Hai river, ~17 deg N)
    countries: dict[str, str] = Field(default_factory=dict)  # TGTCOUNTRY -> boundary name
    split: dict[str, Literal["north", "south"]] = Field(default_factory=dict)
    max_mismatch_share: float = 0.02


class WeightsCfg(_Strict):
    """Recorded load weights against count x unit weight, per source system."""

    enabled: bool = True
    loaded_column: str = "WEAPONSLOADEDWEIGHT"
    count_column: str = "NUMWEAPONSDELIVERED"
    unit_column: str = "WEAPONTYPEWEIGHT"
    aircraft_column: str = "NUMOFACFT"
    min_rows: int = Field(1000, ge=1)  # a source system is judged on at least this many figures
    max_trailing_zero_share: float = 0.99  # load weights of one system ending in zero
    ratio_range: tuple[float, float] = (0.8, 1.5)  # median load weight / (count x unit weight)
    heavy_bombers: list[str] = Field(default_factory=lambda: ["B52"])  # AIRCRAFT_ROOT values
    max_tons_per_aircraft: float = 50.0  # tons of 2,000 lb, far above what the aircraft carries
    max_overload_share: float = 0.01


class CambodiaSitesCfg(_Strict):
    """The record against another copy of the Cambodia strikes (`paths.cambodia_sites`)."""

    enabled: bool = True
    url: str | None = None  # where `scripts/fetch_data.py` gets the file
    source: str = ""
    country: str = "CAMBODIA"  # TGTCOUNTRY value the file corresponds to
    date_column: str = "DATE"
    lat_column: str = "LAT"
    lon_column: str = "LON"
    max_km: float = Field(1.0, gt=0)  # a site is found when a record of the same day is this close
    min_found_share: float = 0.95


class QualityCfg(_Strict):
    fail_on: Literal["error", "warn", "never"] = "never"
    examples: int = 5
    date_range: tuple[dt.date, dt.date] = (dt.date(1965, 1, 1), dt.date(1975, 12, 31))
    unique_columns: list[str] = Field(default_factory=list)
    max_null_share: dict[str, float] = Field(default_factory=dict)
    null_jump: float = 0.25
    theater_countries: list[str] = Field(default_factory=list)
    ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    placeholders: dict[str, list[float]] = Field(default_factory=dict)
    time_columns: list[str] = Field(default_factory=list)
    max_invalid_time_share: float = 0.001
    time_heaping_max_share: float = 0.05
    max_low_precision_share: float = 0.10
    max_outside_bbox_share: float = 0.01
    datum_columns: dict[str, str] = Field(default_factory=dict)  # {lat: ..., lon: ...}
    max_datum_shift_km: float = 2.0
    max_datum_shift_share: float = 0.001
    copy_columns: dict[str, str] = Field(default_factory=dict)
    floor_grid: dict[str, tuple[str, float]] = Field(default_factory=dict)
    service_country: dict[str, str] = Field(default_factory=dict)
    max_service_mismatch_share: float = 0.01
    weapon_code_column: str | None = None
    weapon_code_classes: dict[str, list[str]] = Field(default_factory=dict)
    max_weapon_code_mismatch_share: float = 0.01
    max_unclassified_weapon_share: float = 0.01
    mission_key: list[str] = Field(default_factory=list)
    mission_constant: list[str] = Field(default_factory=list)
    max_mission_inconsistency: float = 0.05
    period_column: str = "PERIODOFDAY"
    period_time_column: str = "TIMEONTARGET"
    daylight_hours: tuple[int, int] = (6, 18)
    utc_offset_hours: int = 7
    source_column: str | None = None
    source_gap_ratio: float = 0.10
    source_trim: float = 0.005  # active period: drop this share of a source's records at each end
    source_break_months: int = 6  # this many silent months split two reporting periods
    data_fraction: float = 1.0  # share of the full export in the store (scales published totals)
    drift_columns: list[str] = Field(default_factory=list)
    drift_top_k: int = 20
    psi_warn: float = 0.25
    duplicates: list[DuplicateRule] = Field(default_factory=list)
    splink: SplinkCfg = Field(default_factory=SplinkCfg)
    boundaries: BoundariesCfg = Field(default_factory=BoundariesCfg)
    weights: WeightsCfg = Field(default_factory=WeightsCfg)
    # derived weapon class -> the class the weapons glossary files it under (others: same name)
    glossary_classes: dict[str, str] = Field(default_factory=dict)
    glossary_count_tolerance: float = 0.01  # relative difference still called the same count
    cambodia_sites: CambodiaSitesCfg = Field(default_factory=CambodiaSitesCfg)
    contract_partition_sample: int | None = None  # rows per partition validated (None = all)
    contract_batch_rows: int = 250_000  # partitions are validated together up to this size


# --------------------------------------------------------------------------- phases
class Phase(_Strict):
    id: str
    label: str
    start: dt.date
    end: dt.date

    @model_validator(mode="after")
    def _ordered(self) -> Phase:
        if self.end < self.start:
            raise ValueError(f"phase {self.id}: end {self.end} is before start {self.start}")
        return self


class PhaseTable(_Strict):
    phases: list[Phase]

    @field_validator("phases")
    @classmethod
    def _contiguous(cls, phases: list[Phase]) -> list[Phase]:
        if not phases:
            raise ValueError("phases.yaml must define at least one phase")
        ids = [p.id for p in phases]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate phase ids: {ids}")
        for prev, nxt in itertools.pairwise(phases):
            if nxt.start != prev.end + dt.timedelta(days=1):
                raise ValueError(
                    f"phases must be contiguous and non-overlapping: {prev.id} ends "
                    f"{prev.end}, {nxt.id} starts {nxt.start}"
                )
        return phases

    @property
    def ids(self) -> list[str]:
        return [p.id for p in self.phases]

    @property
    def labels(self) -> dict[str, str]:
        return {p.id: p.label for p in self.phases}


OUT_OF_RANGE_PHASE = "out_of_range"


# --------------------------------------------------------------------------- weapon classes
class WeaponRule(_Strict):
    model_config = ConfigDict(extra="forbid")
    class_: str = Field(alias="class")
    pattern: str


class WeaponClassTable(_Strict):
    unknown_values: list[str] = Field(default_factory=list)
    rules: list[WeaponRule]
    code_fallback_column: str | None = None
    code_fallback: dict[str, str] = Field(default_factory=dict)

    @property
    def classes(self) -> list[str]:
        seen: list[str] = []
        for c in [r.class_ for r in self.rules] + list(self.code_fallback.values()):
            if c not in seen:
                seen.append(c)
        return seen


# --------------------------------------------------------------------------- evaluate
class ImputationTask(_Strict):
    """One masking test: hide ``mask`` in real holdout rows, impute, score ``column``."""

    column: str  # model-frame name; LATLON = the coordinates
    mask: list[str] = Field(default_factory=list)  # hidden together (default: the column)

    @property
    def hidden(self) -> list[str]:
        return list(dict.fromkeys([self.column, *self.mask]))


def _default_tasks() -> list[ImputationTask]:
    return [
        ImputationTask(
            column="WEAPONTYPECLASS", mask=["WEAPONTYPECLASS", "WEAPONTYPE", "WEAPONTYPEWEIGHT"]
        ),
        ImputationTask(column="LATLON"),
        ImputationTask(column="TGTTYPE"),
        ImputationTask(column="MFUNC_DESC"),
    ]


class ImputationEvalCfg(_Strict):
    """Masking test: hide known values in the real holdout, impute them, compare."""

    enabled: bool = True
    tasks: list[ImputationTask] = Field(default_factory=_default_tasks)
    n_rows: int = 5_000  # masked holdout rows per task
    train_rows: int = 50_000  # training rows the baselines learn from
    methods: list[
        Literal["mode", "hot_deck", "lightgbm", "mice", "mostly_ai", "mostly_ai_consensus"]
    ] = Field(
        default_factory=lambda: [
            "mode",
            "hot_deck",
            "lightgbm",
            "mice",
            "mostly_ai",
            "mostly_ai_consensus",
        ]
    )
    designs: list[Literal["random", "structured"]] = Field(
        default_factory=lambda: ["random", "structured"]
    )
    structured_strata: list[str] = Field(
        default_factory=lambda: ["SOURCERECORD", "year", "AIRCRAFT_ROOT"]
    )
    hot_deck_strata: list[list[str]] = Field(
        default_factory=lambda: [["year", "month", "AIRCRAFT_ROOT"], ["year", "month"]]
    )
    lgbm_rounds: int = 200
    max_classes: int = 30  # LightGBM predicts the most frequent classes (+ other)
    mice_max_iter: int = 10
    mice_max_levels: int = 20  # categoricals one-hot encoded for MICE if this small
    within_km: float = 25.0  # coordinate imputations closer than this count as near


class ConformalCfg(_Strict):
    enabled: bool = True
    sample_size: int = 200_000  # labelled rows from the calibration and test years
    confidence_levels: list[float] = Field(default_factory=lambda: [0.8, 0.9, 0.95])
    scores: list[Literal["lac", "aps"]] = Field(default_factory=lambda: ["lac", "aps"])
    # One threshold per class needs rows of that class: below this many calibration rows a
    # class keeps the common threshold. Also the least rows a class or a month must have to
    # be reported on its own.
    min_class_rows: int = Field(50, ge=1)
    # Recalibrate for every test month on the months before it (0 = off).
    rolling_months: int = Field(12, ge=0)


class SpatialCVCfg(_Strict):
    enabled: bool = True
    block_deg: float = 1.0  # side of the square blocks held out together
    n_splits: int = 5
    sample_size: int = 100_000
    rounds: int = 300  # boosting rounds (fixed: no early-stopping split inside a fold)


class SDMetricsCfg(_Strict):
    enabled: bool = True
    n_rows: int = 20_000  # rows of real (training), holdout and synthetic data compared
    privacy: bool = True
    # The privacy metrics cost (synthetic rows x reference rows): NewRowSynthesis and
    # DisclosureProtection scan the reference once per synthetic row in pandas.
    privacy_rows: int = 2_000  # synthetic rows checked
    privacy_reference_rows: int = 5_000  # real (and holdout) rows they are compared with
    known_columns: list[str] = Field(default_factory=lambda: ["year", "month", "AIRCRAFT_ROOT"])
    sensitive_columns: list[str] = Field(default_factory=lambda: ["TGTCOUNTRY"])


class GapBacktestCfg(_Strict):
    """Fill the months of `synth.holdout_months` like gaps and compare with the real records."""

    enabled: bool = True
    max_rows_per_month: int = 20_000  # records generated (and compared) per month
    cell_deg: float = 0.5  # grid for the spatial comparison (0.5 = PRIO-GRID cells)


class BaselinesCfg(_Strict):
    """Score two generators that learn almost nothing with the trained generator's measures."""

    enabled: bool = True
    n_rows: int = 50_000  # rows of each sample (real training, synthetic and the two baselines)
    hot_deck_strata: list[str] = Field(default_factory=lambda: ["year", "month", "TGTCOUNTRY"])
    qa: bool = True  # also the mostlyai-qa accuracy (only when synth.qa.enabled)


class SamplingCfg(_Strict):
    """Sensitivity of the synthetic sample to the generator's sampling settings (opt-in)."""

    enabled: bool = False
    temperatures: list[float] = Field(default_factory=lambda: [0.7, 0.85, 1.0])
    top_p: list[float] = Field(default_factory=lambda: [0.95, 1.0])
    n_rows: int = 20_000  # rows generated per setting


class EvaluateCfg(_Strict):
    imputation: ImputationEvalCfg = Field(default_factory=ImputationEvalCfg)
    gap_backtest: GapBacktestCfg = Field(default_factory=GapBacktestCfg)
    baselines: BaselinesCfg = Field(default_factory=BaselinesCfg)
    sampling: SamplingCfg = Field(default_factory=SamplingCfg)
    conformal: ConformalCfg = Field(default_factory=ConformalCfg)
    spatial_cv: SpatialCVCfg = Field(default_factory=SpatialCVCfg)
    sdmetrics: SDMetricsCfg = Field(default_factory=SDMetricsCfg)
    conformance: bool = True  # run the validity/consistency checks on synthetic rows too
    integrity: bool = True  # re-check the filled-store invariants


class PanelForecastCfg(_Strict):
    """Next-month activity per PRIO-GRID cell (a historical benchmark, not a targeting aid)."""

    enabled: bool = True
    train_end_year: int = 1970
    valid_year: int = 1971
    test_start_year: int = 1972
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 12])
    rounds: int = 2000  # upper bound; early stopping on the validation year picks the number
    early_stopping: int = 100
    learning_rate: float = 0.03
    num_leaves: int = 31
    top_k: int = 20  # precision@k: share of each month's k busiest cells that were predicted

    @model_validator(mode="after")
    def _ordered(self) -> PanelForecastCfg:
        if not self.train_end_year < self.valid_year < self.test_start_year:
            raise ValueError("panel.forecast: need train_end_year < valid_year < test_start_year")
        if not self.lags or min(self.lags) < 1:
            raise ValueError("panel.forecast.lags must be positive month offsets")
        return self


class PanelCfg(_Strict):
    """Cell-month panels (PRIO-GRID 0.5 degree and H3), hotspots and a forecast benchmark."""

    enabled: bool = True
    h3_resolution: int = Field(4, ge=0, le=15)  # res 4 ~ 1,770 km2, close to a 0.5 degree cell
    measure: Literal["records", "tons"] = "records"  # variable for hotspots and Moran's I
    drop_duplicates_rule: str | None = "thor_faq"  # drop copies flagged by thor quality
    # Gi* p-values are permutation counts: with N cells the false-discovery cut needs
    # 2 / (permutations + 1) well below alpha / N, hence 9,999 (0.7 s per map of 600 cells).
    permutations: int = 9_999
    moran_permutations: int = 999
    fdr_alpha: float = 0.05
    tda_features: list[str] = Field(
        default_factory=lambda: [
            "h0_clusters_at_sig",
            "h0_entropy",
            "h1_n_significant",
            "h1_total_persistence",
        ]
    )
    forecast: PanelForecastCfg = Field(default_factory=PanelForecastCfg)


class SiteCfg(_Strict):
    """Static web map (`thor site`): H3 hexagons as vector tiles in one PMTiles file."""

    enabled: bool = True
    # web-map zoom -> H3 resolution drawn at that zoom (coarser cells when zoomed out)
    zoom_resolutions: dict[int, int] = Field(
        default_factory=lambda: {3: 3, 4: 3, 5: 4, 6: 4, 7: 5, 8: 6}
    )
    drop_duplicates_rule: str | None = "thor_faq"
    title: str = "THOR Vietnam: recorded air strikes per hexagon"
    port: int = 8765  # `thor site --serve` (127.0.0.1 only)
    # The page needs two JavaScript libraries. With `vendor` they are downloaded once (exact
    # versions below) and written next to the page, which then loads no code from a CDN.
    vendor: bool = True
    maplibre_version: str = "4.7.1"  # npm versions (unpkg)
    pmtiles_js_version: str = "3.2.1"

    @field_validator("zoom_resolutions")
    @classmethod
    def _zooms(cls, v: dict[int, int]) -> dict[int, int]:
        if not v:
            raise ValueError("site.zoom_resolutions is empty")
        if any(not 0 <= z <= 15 for z in v) or any(not 0 <= r <= 10 for r in v.values()):
            raise ValueError("site.zoom_resolutions: zooms 0-15, H3 resolutions 0-10")
        zs = sorted(v)
        if any(v[a] > v[b] for a, b in itertools.pairwise(zs)):
            raise ValueError("site.zoom_resolutions: resolution must not fall as zoom rises")
        return v


class MissionsCfg(_Strict):
    """Two-table synthesis (`thor synth-missions`): missions and their strike records."""

    enabled: bool = True
    # A mission is one value of these columns. MISSIONID alone repeats across days and units.
    key: list[str] = Field(default_factory=lambda: ["MSNDATE", "MISSIONID", "AIRCRAFT_ROOT"])
    # Modelled columns. Each goes to the mission (parent) table when it is constant within at
    # least `parent_threshold` of the multi-record missions, else to the record (child) table.
    columns: list[str] = Field(
        default_factory=lambda: [
            "MILSERVICE",
            "TAKEOFFLOCATION",
            "MFUNC_DESC",
            "PERIODOFDAY",
            "TGTCOUNTRY",
            "TGTTYPE",
            "WEAPONTYPE",
            "WEAPONTYPECLASS",
            "NUMWEAPONSDELIVERED",
            "WEAPONTYPEWEIGHT",
        ]
    )
    numeric_columns: list[str] = Field(
        default_factory=lambda: ["NUMWEAPONSDELIVERED", "WEAPONTYPEWEIGHT"]
    )
    parent_threshold: float = Field(0.95, gt=0, le=1)
    # The mission's most frequent target coordinate goes to the mission table; each record
    # then only says whether it is at that target and, if not, how far off. False puts the
    # coordinates in the record table (the 1.0.0 layout, where every record drew its own).
    target_in_mission: bool = True
    n_missions: int = 30_000  # sampled at random among missions with <= max_records records
    max_records: int = 40
    holdout_frac: float = 0.2
    generator_name: str = "thor-vietnam-missions"
    max_training_time: float = 15.0  # minutes, per table
    max_epochs: float = 100.0
    qa: bool = True  # mostlyai-qa report (the MOSTLY AI home is synth.local_dir)


class CardCfg(_Strict):
    """Documentation of the output data (`thor card`): datasheet, dataset card, Croissant."""

    enabled: bool = True
    name: str = "thor-vietnam-filled"
    title: str = "THOR Vietnam: cleaned, quality-checked records with flagged gap filling"
    version: str = "1.1.0"
    homepage: str | None = None  # where the data will be published (null: not published)
    store: Literal["filled", "processed"] = "filled"  # which store the Croissant file describes
    # licence of the derived data (cleaning, flags, synthetic rows, documentation); the THOR
    # records themselves stay US public domain. The code is MIT either way.
    license: Literal["cc-by-4.0", "cc0-1.0"] = "cc-by-4.0"


class ReleaseCfg(_Strict):
    """Publishing the filled store on the Hugging Face Hub (`thor release`)."""

    repo_id: str | None = None  # "<user or org>/<name>"; null: <logged-in user>/<card.name>
    private: bool = True  # used when the repo is created; an existing repo keeps its visibility
    row_group_size: int = Field(100_000, ge=1_000)

    @field_validator("repo_id")
    @classmethod
    def _repo_id(cls, v: str | None) -> str | None:
        if v is not None and (v.count("/") != 1 or not all(v.split("/"))):
            raise ValueError(f"release.repo_id must look like 'owner/name', got {v!r}")
        return v


class Settings(_Strict):
    seed: int = 42
    paths: PathsCfg
    runtime: RuntimeCfg = Field(default_factory=RuntimeCfg)
    ingest: IngestCfg
    describe: DescribeCfg
    ml: MLCfg
    tda: TdaCfg
    maps: MapsCfg
    synth: SynthCfg
    fill: FillCfg
    quality: QualityCfg = Field(default_factory=QualityCfg)
    evaluate: EvaluateCfg = Field(default_factory=EvaluateCfg)
    panel: PanelCfg = Field(default_factory=PanelCfg)
    site: SiteCfg = Field(default_factory=SiteCfg)
    missions: MissionsCfg = Field(default_factory=MissionsCfg)
    card: CardCfg = Field(default_factory=CardCfg)
    release: ReleaseCfg = Field(default_factory=ReleaseCfg)

    # populated by load_config, not part of the YAML
    _phases: PhaseTable | None = None
    _weapons: WeaponClassTable | None = None

    @property
    def phases(self) -> PhaseTable:
        if self._phases is None:
            self._phases = load_phases(self.paths.phases_file)
        return self._phases

    @property
    def weapon_classes(self) -> WeaponClassTable:
        if self._weapons is None:
            self._weapons = load_weapon_classes(self.paths.weapon_classes_file)
        return self._weapons

    def section_hash(self, *keys: str) -> str:
        """Stable short hash of config sections or dotted keys (used by stage markers).

        The seed always counts. Keys in ``HASH_EXCLUDE`` never do: they say where or how a
        stage runs, not what it produces, so the hash is the same in every checkout.
        """
        dump = self.model_dump(mode="json")
        for dotted in HASH_EXCLUDE:
            *parents, leaf = dotted.split(".")
            node: Any = dump
            for part in parents:
                node = node.get(part, {}) if isinstance(node, dict) else {}
            if isinstance(node, dict):
                node.pop(leaf, None)
        payload = {k: _dig(dump, k) for k in sorted({*keys, "seed"})} if keys else dump
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


# Settings that do not change a stage's outputs (see Settings.section_hash).
HASH_EXCLUDE = (
    "synth.local_dir",  # where the MOSTLY AI home lives
    "quality.fail_on",  # exit-code policy of `thor quality`
    "site.port",  # local preview server
    "release.private",  # visibility when the repository is created
    "tda.n_threads",
    "runtime.duckdb_threads",
)


def _dig(dump: dict[str, Any], dotted: str) -> Any:
    node: Any = dump
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"no config key {dotted!r}")
        node = node[part]
    return node


def _resolve_paths(raw: dict[str, Any], root: Path) -> None:
    for key, value in raw.get("paths", {}).items():
        p = Path(value)
        raw["paths"][key] = str(p if p.is_absolute() else root / p)
    synth = raw.get("synth", {})
    if "local_dir" in synth:
        p = Path(synth["local_dir"])
        synth["local_dir"] = str(p if p.is_absolute() else root / p)


def load_config(
    config_files: list[Path | str] | Path | str | None = None,
    overrides: list[str] | None = None,
    root: Path | None = None,
) -> Settings:
    """Load default.yaml, merge extra YAML files and dot-list overrides, validate.

    Relative paths are resolved against ``root`` (default: the repository root).
    """
    root = Path(root) if root else REPO_ROOT
    cfg = OmegaConf.load(DEFAULT_CONFIG)
    if config_files is not None:
        files = config_files if isinstance(config_files, list) else [config_files]
        for f in files:
            if Path(f).resolve() != DEFAULT_CONFIG.resolve():
                cfg = OmegaConf.merge(cfg, OmegaConf.load(f))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    raw = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(raw, dict)
    _resolve_paths(raw, root)
    return Settings.model_validate(raw)


def load_phases(path: Path) -> PhaseTable:
    with open(path, encoding="utf-8") as fh:
        return PhaseTable.model_validate(yaml.safe_load(fh))


def load_weapon_classes(path: Path) -> WeaponClassTable:
    with open(path, encoding="utf-8") as fh:
        return WeaponClassTable.model_validate(yaml.safe_load(fh))
