"""Consistent, minimal matplotlib style with a colourblind-safe palette.

Palette and chrome follow a validated reference palette (categorical slots are assigned in a
fixed order and never cycled; more than eight series fold into "Other"; sequential data use a
single blue ramp; phases are shown as labelled neutral bands rather than extra hues).
"""

from __future__ import annotations

import datetime as dt
import textwrap
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from thor_synth.config import PhaseTable

# Categorical slots (fixed order). For scatter-like forms only the first three are safe for
# every pair under colour-vision deficiency; more categories -> facet or fold into "Other".
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#a8a8a8"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BAND = "#f2f2f2"
SURFACE = "#ffffff"
# Sequential blue ramp (light -> dark).
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("thor_blue", ["#ffffff", *SEQ_BLUE])
# Synthetic data are always drawn in the second slot so "real vs synthetic" reads the same
# in every figure.
REAL_COLOR = PALETTE[0]
SYNTH_COLOR = PALETTE[1]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK2,
            "axes.labelsize": 9.5,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.6,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
        }
    )


apply_style()

thousands = FuncFormatter(lambda x, _: f"{x:,.0f}")


def human(x: float, _: object = None) -> str:
    ax = abs(x)
    if ax >= 1e6:
        return f"{x / 1e6:.1f}M".replace(".0M", "M")
    if ax >= 1e4:
        return f"{x / 1e3:.0f}k"
    if ax >= 1e3:
        return f"{x / 1e3:.1f}k".replace(".0k", "k")
    if abs(x - round(x)) > 1e-9:  # fractional ticks on small axes: never round 2.5 to "2"
        return f"{x:.1f}"
    return f"{x:.0f}"


human_fmt = FuncFormatter(human)


def subtitle(ax: plt.Axes, text: str) -> None:
    ax.annotate(
        text,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 5),
        textcoords="offset points",
        color=INK2,
        fontsize=8.5,
        va="bottom",
        ha="left",
    )


def finish(
    fig: plt.Figure, path: Path, source: str | None = "Source: USAF THOR (data.mil)"
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if source:
        fig.text(0.01, 0.005, source, color=INK2, fontsize=7.5, ha="left", va="bottom")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def shade_phases(
    ax: plt.Axes,
    phases: PhaseTable,
    xmin: dt.date | None = None,
    xmax: dt.date | None = None,
    label: bool = True,
    min_label_days: int = 120,
) -> None:
    """Alternate neutral bands per campaign phase, labelled at the top of the axes."""
    trans = ax.get_xaxis_transform()
    lo = xmin or phases.phases[0].start
    hi = xmax or phases.phases[-1].end
    min_sep = max(1.0, (hi - lo).days * 0.012)  # rotated labels of adjacent short phases
    last_narrow = -np.inf
    for i, p in enumerate(phases.phases):
        start, end = p.start, p.end + dt.timedelta(days=1)
        if (xmin and end < xmin) or (xmax and start > xmax):
            continue
        s = max(start, xmin) if xmin else start
        e = min(end, xmax) if xmax else end
        if i % 2 == 0:
            ax.axvspan(s, e, color=BAND, lw=0, zorder=0)
        ax.axvline(s, color=AXIS, lw=0.6, zorder=0.5)
        mid = mdates.date2num(s + (e - s) / 2)
        if label and (e - s).days >= min_label_days:
            width = max(12, int((e - s).days / 30))  # ~1 character per month of band
            ax.text(
                mid,
                0.995,
                textwrap.fill(p.label, width, break_long_words=False),
                transform=trans,
                ha="center",
                va="top",
                fontsize=7.5,
                color=INK2,
                linespacing=1.1,
            )
        elif label and (e - s).days < min_label_days:
            mid = max(mid, last_narrow + min_sep)
            last_narrow = mid
            ax.text(
                mid,
                0.93,
                p.label,
                transform=trans,
                ha="center",
                va="top",
                fontsize=6.5,
                color=INK2,
                rotation=90,
            )


def date_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def barh(
    ax: plt.Axes,
    labels: Sequence[str],
    values: Sequence[float],
    color: str = PALETTE[0],
    value_fmt: str = "{:,.0f}",
    label_values: bool = True,
) -> None:
    """Horizontal ranked bars (largest on top), thin, with values at the bar ends."""
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.68, color=color, zorder=2)
    ax.set_yticks(y, labels)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(human_fmt)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if label_values:
        vmax = max(values) if len(values) else 0
        for yi, v in zip(y, values, strict=True):
            ax.text(v + vmax * 0.01, yi, value_fmt.format(v), va="center", fontsize=7.5, color=INK2)


def category_colors(categories: Sequence[str], other_label: str = "OTHER") -> dict[str, str]:
    """Fixed-order slot assignment; anything past slot 8 (and 'OTHER') is neutral grey."""
    out: dict[str, str] = {}
    slot = 0
    for c in categories:
        if c == other_label or slot >= len(PALETTE):
            out[c] = OTHER
        else:
            out[c] = PALETTE[slot]
            slot += 1
    return out
