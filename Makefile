# thor-vietnam-synth: convenience targets. Every target maps to a `thor` CLI command.
#   make all                      full pipeline on data/raw/THOR_Vietnam_7_31_2013.csv
#   make all CONFIG=config/sample.yaml FORCE=1
UV     ?= uv
CONFIG ?=
FORCE  ?=
THOR    = $(UV) run thor $(if $(CONFIG),--config $(CONFIG),)
F       = $(if $(FORCE),--force,)

.PHONY: help setup ingest quality describe ml tda panel map synth missions fill evaluate site card release all status sample fixture \
        test test-slow lint format notebooks measure clean-fixture

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup: ## Create .venv exactly from uv.lock
	$(UV) sync --frozen

ingest: ## Sanitise, type, clean and Hive-partition the raw CSV
	$(THOR) ingest $(F)

quality: ## Data-quality checks -> reports/data_quality.md (STRICT=1: exit 1 on errors)
	$(THOR) quality $(F) $(if $(STRICT),--fail-on error,)

describe: ## Descriptive tables, figures and reports/descriptive.md
	$(THOR) describe $(F)

ml: ## LightGBM study (time split, Optuna, SHAP)
	$(THOR) ml $(F)

tda: ## Monthly persistent homology + Mapper
	$(THOR) tda $(F)

panel: ## PRIO-GRID/H3 panels, Gi* hotspots, Moran vs TDA, forecast -> reports/panel.md
	$(THOR) panel $(F)

map: ## lonboard HTML, GeoParquet, datashader density images
	$(THOR) map $(F)

synth: ## Train MOSTLY AI locally, generate, QA, TSTR
	$(THOR) synth $(F)

missions: ## Two-table MOSTLY AI generator (missions + records) -> reports/missions.md
	$(THOR) synth-missions $(F)

fill: ## Imputation / temporal gaps / rebalancing -> data/processed/thor_filled
	$(THOR) fill $(F)

evaluate: ## Masked imputation, conformal sets, spatial CV, SDMetrics -> reports/evaluation.md
	$(THOR) evaluate $(F)

site: ## Static web map (PMTiles + MapLibre) -> reports/site/ (SERVE=1: view it locally)
	$(THOR) site $(F) $(if $(SERVE),--serve,)

card: ## Datasheet, dataset card and Croissant metadata -> docs/
	$(THOR) card $(F)

release: ## Filled store as a Hugging Face dataset (PUSH=1: upload, private unless the repo exists)
	$(THOR) release $(F) $(if $(PUSH),--push)

all: ## Every stage in order, each skipped while up to date (FROM=fill UNTIL=card: part of the chain)
	$(THOR) all $(F) $(if $(FROM),--from $(FROM),) $(if $(UNTIL),--until $(UNTIL),)

status: ## Which stages are up to date, and why the others would be rebuilt
	$(THOR) status

sample: ## 1% line sample of the raw CSV, then the whole pipeline on it
	$(UV) run thor make-sample
	$(UV) run thor --config config/sample.yaml all $(F)

fixture: ## Whole pipeline on the 2,000-row fake fixture (about 10 minutes)
	$(UV) run thor --config config/fixture.yaml all $(F)

test: ## Fast tests (no MOSTLY AI training)
	$(UV) run pytest

test-slow: ## Only the slow tests (tiny MOSTLY AI local training run)
	$(UV) run pytest -m slow

lint: ## ruff lint + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## ruff format + autofix
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

notebooks: ## Execute the notebooks in place (needs the stage outputs)
	$(UV) run python scripts/run_notebooks.py

measure: ## Time + peak memory of one stage, e.g. make measure STAGE=tda
	$(UV) run python scripts/measure.py $(if $(CONFIG),--config $(CONFIG),) $(STAGE) --force

clean-fixture: ## Remove fixture outputs
	rm -rf data/fixture reports/fixture
