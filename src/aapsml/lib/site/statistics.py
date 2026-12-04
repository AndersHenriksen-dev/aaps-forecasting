"""The data behind the Statistics page, in a compact form the browser can filter to any date range.

Every glucose reading goes in as two integer columns (local minutes since the first day, glucose in tenths of mmol/L),
so the page can work out the ambulatory glucose profile, time in ranges and the weekday-by-hour pattern for whatever
range is selected without the site precomputing each one. Everything else is already small: one row per local day
(insulin, carbs, autosens, what the loop did each hour), one curve per clean meal, and the settings changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.basal import ProfileSwitch, local_times
from aapsml.lib.data.tables import Tables
from aapsml.lib.reporting.style import SETTINGS as STYLE
from aapsml.lib.settings.history import SCHEDULES, Change
from aapsml.lib.settings.proposals import clean_meals
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import values_at
from aapsml.lib.shared.units import HIGH, LOW
from aapsml.lib.site.snapshots import Json

LOOP_STATES = ("zero temp", "below schedule", "at schedule", "above schedule")


class MealBlock(BaseModel):
    """A mealtime: local hours [start, end), wrapping past midnight when end < start."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    start: int = Field(ge=0, lt=24)
    end: int = Field(ge=0, le=24)


class StatisticsSettings(BaseModel):
    """Bins, consensus targets and meal windows for the Statistics page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agp_bin_minutes: int = Field(gt=0)
    agp_percentiles: list[int]
    gmi_intercept: float
    gmi_slope_mgdl: float
    cv_target: float = Field(gt=0, lt=1)
    min_day_coverage: float = Field(gt=0, le=1)
    readings_per_day: int = Field(gt=0)
    schedule_tolerance: float = Field(gt=0, lt=1)
    meal_hours: float = Field(gt=0)
    meal_step_minutes: int = Field(gt=0)
    min_meals_per_block: int = Field(gt=0)
    meal_blocks: list[MealBlock]


SETTINGS = config_for(__name__, StatisticsSettings)


def minutes_since(local: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    """Local wall-clock times as whole minutes since the origin (a local midnight)."""
    minutes: np.ndarray = ((local - origin).dt.total_seconds() // 60).to_numpy(dtype=np.int64)
    return minutes


def cgm_columns(cgm: pd.DataFrame, switches: list[ProfileSwitch], origin: pd.Timestamp) -> Json:
    """Every reading as local minutes since the origin and glucose in tenths of mmol/L."""
    ordered = cgm.sort_values("time")
    return {
        "t": minutes_since(local_times(ordered["time"], switches), origin).tolist(),
        "bg": np.round(ordered["bg"].to_numpy() * 10).astype(int).tolist(),
    }


def loop_states(basal: pd.DataFrame) -> np.ndarray:
    """For each minute, what the loop did against the schedule: zero temp, below, at or above it."""
    delivered, scheduled = basal["delivered"].to_numpy(), basal["scheduled"].to_numpy()
    tolerance = SETTINGS.schedule_tolerance
    states: np.ndarray = np.select(
        [delivered == 0, delivered < scheduled * (1 - tolerance), delivered > scheduled * (1 + tolerance)],
        [LOOP_STATES[0], LOOP_STATES[1], LOOP_STATES[3]],
        default=LOOP_STATES[2],
    )
    return states


def daily_rows(tables: Tables, switches: list[ProfileSwitch]) -> list[Json]:
    """Per local day: insulin by kind, carbs, the median autosens ratio, and minutes in each loop state per hour."""
    basal = tables.basal.dropna(subset=["scheduled"])
    basal_local = local_times(basal["time"], switches)
    minutes = pd.DataFrame(
        {
            "day": basal_local.dt.date,
            "hour": basal_local.dt.hour,
            "state": loop_states(basal),
            "units": basal["delivered"] / 60,
        },
    )
    by_hour = (
        minutes.groupby(["day", "state", "hour"])
        .size()
        .unstack("hour", fill_value=0)
        .reindex(columns=range(24), fill_value=0)
    )
    treatments = tables.treatments.assign(day=local_times(tables.treatments["time"], switches).dt.date)
    smb = treatments["is_smb"].fillna(False).astype(bool)
    bolus = treatments["insulin"].fillna(0)
    loops = tables.loops.dropna(subset=["sensitivity_ratio"])
    autosens = loops.groupby(local_times(loops["t0"], switches).dt.date)["sensitivity_ratio"].median()
    totals = {
        "basal": minutes.groupby("day")["units"].sum(),
        "bolus": bolus[~smb].groupby(treatments["day"]).sum(),
        "smb": bolus[smb].groupby(treatments["day"]).sum(),
        "carbs": treatments["carbs"].fillna(0).groupby(treatments["day"]).sum(),
    }
    rows = []
    for day in sorted(minutes["day"].unique()):
        row: Json = {"day": f"{day:%Y-%m-%d}"}
        row |= {name: round(float(series.get(day, 0.0)), 2) for name, series in totals.items()}
        row["autosens"] = round(float(autosens[day]), 3) if day in autosens.index else None
        for state in LOOP_STATES:
            known = (day, state) in by_hour.index
            row[state] = [int(v) for v in by_hour.loc[(day, state)]] if known else [0] * 24
        rows.append(row)
    return rows


def meal_curves(tables: Tables, switches: list[ProfileSwitch], origin: pd.Timestamp) -> list[Json]:
    """Each clean meal: when, its grams, and glucose minus the start every few minutes after it, in tenths."""
    meals = clean_meals(tables.treatments)
    if meals.empty:
        return []
    steps = np.arange(0, SETTINGS.meal_hours * 60 + 1, SETTINGS.meal_step_minutes)
    tolerance = pd.Timedelta(minutes=5)
    starts = meals["start"].reset_index(drop=True)
    at_start = values_at(starts, tables.cgm, tolerance)
    curves = np.column_stack(
        [values_at(starts + pd.Timedelta(minutes=int(m)), tables.cgm, tolerance) - at_start for m in steps],
    )
    local = minutes_since(local_times(starts, switches), origin)
    return [
        {"t": int(t), "g": round(float(g)), "curve": [None if np.isnan(v) else round(float(v) * 10) for v in curve]}
        for t, g, curve in zip(local, meals["total_g"], curves, strict=True)
        if not np.isnan(curve[0])
    ]


def change_marks(changes: list[Change], switches: list[ProfileSwitch], origin: pd.Timestamp) -> list[Json]:
    """Each settings change as local minutes since the origin, with what changed."""
    if not changes:
        return []
    local = local_times(pd.Series([c.time for c in changes]), switches)
    return [
        {
            "t": int(t),
            "what": ", ".join(
                [SCHEDULES[name].label for name in change.schedules] + [p.preference.label for p in change.preferences],
            ),
        }
        for t, change in zip(minutes_since(local, origin), changes, strict=True)
    ]


def statistics_data(tables: Tables, switches: list[ProfileSwitch], changes: list[Change]) -> Json:
    """Everything the Statistics page draws from."""
    origin = local_times(tables.cgm["time"], switches).min().normalize()
    return {
        "origin": f"{origin:%Y-%m-%d}",
        "cgm": cgm_columns(tables.cgm, switches, origin),
        "days": daily_rows(tables, switches),
        "meals": meal_curves(tables, switches, origin),
        "changes": change_marks(changes, switches, origin),
        "loop_states": list(LOOP_STATES),
        "ranges": [r.model_dump() for r in STYLE.ranges],
        "ramps": {
            name: {"lows": t.oranges, "highs": t.blues, "diverging": t.diverging} for name, t in STYLE.themes.items()
        },
        "low": LOW,
        "high": HIGH,
        "settings": SETTINGS.model_dump(),
    }
