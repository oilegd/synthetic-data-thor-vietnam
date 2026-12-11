"""Two generators that learn almost nothing, as a floor for the scores of the real one.

A fidelity score means little on its own: a table whose columns are each drawn from the
right distribution, with no relation between them, already scores well on per-column
measures. These two samplers say how much:

``independent``
    every column drawn on its own from the training rows. The marginal distributions are
    exact; every dependence between columns is gone.
``hot_deck``
    a (year, month, country) stratum drawn as often as it occurs in the training rows, then
    every other column drawn on its own *within that stratum*. It knows when and where, and
    nothing about how the remaining columns go together.

Both work on the model frame of `thor synth` and treat derived columns as the generator does
(looked up from their source). `thor evaluate` scores them with the measures used for the
trained generator; what that generator scores above them is what it learned.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from thor_synth.config import Settings
from thor_synth.synth import generator_columns, with_derived

NAMES = ("independent", "hot_deck")


def _resample(train: pl.DataFrame, size: int, seed: int) -> pl.DataFrame:
    return train.sample(n=size, with_replacement=True, shuffle=True, seed=seed)


def independent(train_mf: pl.DataFrame, cfg: Settings, size: int, seed: int = 0) -> pl.DataFrame:
    """``size`` rows with every generator column drawn independently of the others."""
    cols = [c for c in generator_columns(cfg) if c in train_mf.columns]
    rows = _resample(train_mf.select(cols), size, seed)
    out = rows.select([pl.col(c).shuffle(seed=seed + 1 + i) for i, c in enumerate(cols)])
    return with_derived(out, cfg)


def hot_deck(
    train_mf: pl.DataFrame,
    cfg: Settings,
    size: int,
    strata: Sequence[str],
    seed: int = 0,
) -> pl.DataFrame:
    """``size`` rows: the strata as in the training rows, the other columns independent within."""
    cols = [c for c in generator_columns(cfg) if c in train_mf.columns]
    keys = [k for k in strata if k in cols]
    rows = _resample(train_mf.select(cols), size, seed)
    free = [c for c in cols if c not in keys]
    shuffled = [pl.col(c).shuffle(seed=seed + 1 + i) for i, c in enumerate(free)]
    out = rows.with_columns([e.over(keys) for e in shuffled] if keys else shuffled)
    return with_derived(out.select(cols), cfg)


def sample(
    name: str, train_mf: pl.DataFrame, cfg: Settings, size: int, seed: int = 0
) -> pl.DataFrame:
    """A sample of one of `NAMES` in the model frame (derived columns included)."""
    if name == "independent":
        return independent(train_mf, cfg, size, seed)
    if name == "hot_deck":
        return hot_deck(train_mf, cfg, size, cfg.evaluate.baselines.hot_deck_strata, seed)
    raise ValueError(f"unknown baseline {name!r}; choose from {NAMES}")
