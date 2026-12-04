"""The look shared by every figure: themes, the page layout and small drawing helpers.

Colour encodes identity and is fixed across every figure: the learned model, AAPS, and a third and fourth series for
figures that show neither. Glucose is in mmol/L and clock times are phone-local. The colours are the reference
categorical palette's first slots, which validate all-pairs in light mode; the dark theme uses the palette's own dark
steps rather than an inversion. Series with low contrast on the surface always carry a legend entry or a direct label.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import pandas as pd
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import RcKeyType
from pydantic import BaseModel, ConfigDict

from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.units import HIGH, LOW

ThemeName = Literal["light", "dark"]


class Theme(BaseModel):
    """One colour theme."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    surface: str
    ink: str
    ink2: str
    muted: str
    grid: str
    axis: str
    model: str
    aaps: str
    third: str
    fourth: str
    range_fill: str
    band_outer: str
    band_inner: str
    oranges: list[str]
    blues: list[str]
    diverging: list[str]


class GlucoseRange(BaseModel):
    """A clinical glucose range and its status colour."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    low: float
    high: float
    colour: str


class StyleSettings(BaseModel):
    """Both themes, the font and the clinical ranges."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    font: str
    dpi: int
    themes: dict[ThemeName, Theme]
    ranges: list[GlucoseRange]


SETTINGS = config_for(__name__, StyleSettings)


def rc_params(theme: Theme) -> dict[RcKeyType, Any]:  # each setting has its own value type
    """Matplotlib settings for a theme: thin marks, recessive grid, no chart junk."""
    return {
        "font.family": SETTINGS.font,
        "font.size": 10.5,
        "text.color": theme.ink,
        "axes.facecolor": theme.surface,
        "figure.facecolor": theme.surface,
        "savefig.facecolor": theme.surface,
        "axes.edgecolor": theme.axis,
        "axes.linewidth": 0.8,
        "axes.labelcolor": theme.ink2,
        "axes.labelsize": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": theme.grid,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "xtick.color": theme.muted,
        "ytick.color": theme.muted,
        "xtick.labelcolor": theme.ink2,
        "ytick.labelcolor": theme.ink2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": theme.ink2,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "figure.dpi": 100,
        "savefig.dpi": SETTINGS.dpi,
    }


def headline(fig: Figure, theme: Theme, title: str, subtitle: str, top_inches: float = 1.0) -> None:
    """Title and subtitle above the plots, with `top_inches` reserved for them and any legend."""
    height = fig.get_figheight()
    fig.text(0.012, 1 - 0.12 / height, title, fontsize=15, fontweight="semibold", color=theme.ink, va="top")
    fig.text(0.012, 1 - 0.48 / height, subtitle, fontsize=10.5, color=theme.ink2, va="top")
    fig.subplots_adjust(top=1 - top_inches / height)


def legend_below_headline(fig: Figure, handles: list[Artist], columns: int = 3) -> None:
    """A legend in one row between the subtitle and the plots."""
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.008, 1 - 0.78 / fig.get_figheight()), ncol=columns)


def range_band(ax: Axes, theme: Theme) -> None:
    """Shade the target range and draw its lower edge."""
    ax.axhspan(LOW, HIGH, color=theme.range_fill, zorder=0, lw=0)
    ax.axhline(LOW, color=theme.axis, lw=0.8, zorder=1)


def merge_events(
    times: Iterable[pd.Timestamp],
    values: Iterable[float],
    gap_min: int = 30,
) -> list[tuple[pd.Timestamp, float]]:
    """Sum events closer than the gap, labelled at the first one, so labels don't collide."""
    merged: list[tuple[pd.Timestamp, float]] = []
    for time, value in sorted(zip(times, values, strict=True)):
        if merged and time - merged[-1][0] <= pd.Timedelta(minutes=gap_min):
            merged[-1] = (merged[-1][0], merged[-1][1] + value)
        else:
            merged.append((time, value))
    return merged


def signed(value: float, digits: int = 1) -> str:
    """A signed number with a typographic minus, matching the axis tick labels."""
    return f"{value:+.{digits}f}".replace("-", "−")
