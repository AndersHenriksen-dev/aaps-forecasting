"""The data as tables to query: the measurements as they are, and the events built from them.

Every table has UTC `time` columns and phone-local `local_*` columns, so questions can be asked by time of day. The
events are the ones a question is usually about:

- meals: one row per sitting, with every bolus around it timed against the first carbs, the extra insulin AAPS added,
  what glucose did over the next hours, and the profile in force;
- corrections, lows and fasting stretches: the cases the tuning site judges settings by;
- days: glucose, insulin and carbs per local day;
- settings: each period between settings changes, with the profile and preferences in force.

The tables are written as parquet files with a `schema.json` that describes every column (see `schema`), so a query
engine can read them in place and a reader knows what each column means.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.basal import ProfileSwitch, glucose_in_mmol, local_times, value_at
from aapsml.lib.data.tables import Tables
from aapsml.lib.settings.examples import corrections, fasting_stretches, low_episodes, peak_between, sum_between
from aapsml.lib.settings.history import Change, active_at, glucose_summary
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import to_ns, values_at
from aapsml.lib.shared.units import HIGH, LOW


class QueryTableSettings(BaseModel):
    """Meal cutting and bolus-timing windows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sitting_gap_min: float = Field(gt=0)
    bolus_before_min: float = Field(gt=0)
    bolus_after_min: float = Field(gt=0)
    on_time_min: float = Field(gt=0)
    upfront_until_min: float = Field(gt=0)
    later_min_u: float = Field(gt=0)
    outcome_hours: float = Field(gt=0)
    reading_tolerance_min: float = Field(gt=0)


SETTINGS = config_for(__name__, QueryTableSettings)


def minutes(delta: pd.Series) -> pd.Series:
    """A time difference in minutes."""
    result: pd.Series = delta.dt.total_seconds() / 60
    return result


def profile_value(times: pd.Series, switches: list[ProfileSwitch], schedule: str) -> np.ndarray:
    """The value of one profile schedule in force at each time, glucose schedules in mmol/L."""
    local = local_times(times, switches)
    out = np.full(len(times), np.nan)
    for i, (time, at) in enumerate(zip(times, local, strict=True)):
        profile = active_at(switches, time)
        minute = (at.hour * 60 + at.minute - 60 * profile.shift_hours) % 1440
        value = float(value_at(getattr(profile, schedule), np.array([minute]))[0])
        out[i] = glucose_in_mmol(value, profile) if schedule in ("isf", "target_low", "target_high") else value
    return out


def sittings(treatments: pd.DataFrame) -> pd.DataFrame:
    """Carb entries grouped into sittings: start, end, total grams, entries, and the extended part."""
    carbs = treatments[treatments["carbs"] > 0].sort_values("time").reset_index(drop=True)
    carbs["meal"] = (carbs["time"].diff() > pd.Timedelta(minutes=SETTINGS.sitting_gap_min)).cumsum()
    extended = carbs["duration_min"].fillna(0) > 0
    carbs["extended_g"] = np.where(extended, carbs["carbs"], 0.0)
    carbs["extended_min"] = np.where(extended, carbs["duration_min"].fillna(0), 0.0)
    return (
        carbs.groupby("meal")
        .agg(
            start=("time", "min"),
            end=("time", "max"),
            carbs_g=("carbs", "sum"),
            carb_entries=("carbs", "size"),
            extended_carbs_g=("extended_g", "sum"),
            extended_minutes=("extended_min", "max"),
        )
        .reset_index(drop=True)
    )


def assign_boluses(meals: pd.DataFrame, boluses: pd.DataFrame) -> np.ndarray:
    """For each bolus, the meal it belongs to (-1 for none).

    A bolus belongs to a meal from `bolus_before_min` before its first carbs to `bolus_after_min` after its last, and
    never past the point where the next meal's window opens.
    """
    before = pd.Timedelta(minutes=SETTINGS.bolus_before_min)
    opens = to_ns(meals["start"] - before)
    closes = np.minimum(
        to_ns(meals["end"] + pd.Timedelta(minutes=SETTINGS.bolus_after_min)),
        np.append(opens[1:], np.iinfo(np.int64).max),
    )
    times = to_ns(boluses["time"])
    meal = np.searchsorted(opens, times, side="right") - 1
    inside = (meal >= 0) & (times < closes[np.maximum(meal, 0)])
    assigned: np.ndarray = np.where(inside, meal, -1)
    return assigned


def bolus_timing(meals: pd.DataFrame, boluses: pd.DataFrame) -> pd.DataFrame:
    """Each meal's boluses timed against its first carbs: when the first came, what came upfront and what came later."""
    meal_boluses = boluses.assign(meal=assign_boluses(meals, boluses))
    meal_boluses = meal_boluses[meal_boluses["meal"] >= 0]
    meal_start_ns = to_ns(meals["start"])[meal_boluses["meal"].to_numpy()]
    meal_boluses = meal_boluses.assign(offset=(to_ns(meal_boluses["time"]) - meal_start_ns) / 6e10)
    upfront = meal_boluses["offset"] <= SETTINGS.upfront_until_min
    grouped = meal_boluses.groupby("meal")
    timing = pd.DataFrame(
        {
            "bolus_u": grouped["insulin"].sum(),
            "boluses": grouped["insulin"].size(),
            "first_bolus_min": grouped["offset"].min(),
            "upfront_u": meal_boluses[upfront].groupby("meal")["insulin"].sum(),
            "later_u": meal_boluses[~upfront].groupby("meal")["insulin"].sum(),
            "bolus_offsets_min": grouped["offset"].agg(lambda o: ", ".join(f"{v:+.0f}" for v in sorted(o))),
        },
    ).reindex(range(len(meals)))
    timing[["bolus_u", "upfront_u", "later_u"]] = timing[["bolus_u", "upfront_u", "later_u"]].fillna(0.0)
    timing["boluses"] = timing["boluses"].fillna(0).astype(int)
    first = timing["first_bolus_min"]
    when = np.select(
        [first.isna(), first < -SETTINGS.on_time_min, first <= SETTINGS.on_time_min],
        ["no bolus", "pre-bolus", "at the meal"],
        default="after the meal",
    )
    split = (timing["later_u"] >= SETTINGS.later_min_u) & (timing["upfront_u"] > 0)
    timing["bolus_timing"] = np.where(split, np.char.add(when.astype(str), " + later bolus"), when)
    timing["prebolus_min"] = (-first).clip(lower=0)
    return timing.reset_index(drop=True)


def meals_table(tables: Tables, switches: list[ProfileSwitch], changes: list[Change]) -> pd.DataFrame:
    """One row per sitting: carbs, bolus timing, AAPS's extra insulin, what glucose did, and the profile in force."""
    meals = sittings(tables.treatments)
    boluses = tables.treatments[
        (tables.treatments["insulin"] > 0) & ~tables.treatments["is_smb"].fillna(False).astype(bool)
    ]
    smbs = tables.treatments[
        (tables.treatments["insulin"] > 0) & tables.treatments["is_smb"].fillna(False).astype(bool)
    ]
    meals = pd.concat([meals, bolus_timing(meals, boluses.sort_values("time"))], axis=1)
    hours = pd.Timedelta(hours=SETTINGS.outcome_hours)
    after = meals["start"] + hours
    tolerance = pd.Timedelta(minutes=SETTINGS.reading_tolerance_min)
    cgm = tables.cgm.sort_values("time").reset_index(drop=True)
    meals["local_start"] = local_times(meals["start"], switches)
    meals["local_hour"] = meals["local_start"].dt.hour
    meals["weekday"] = meals["local_start"].dt.day_name()
    meals["smb_u"] = sum_between(smbs["time"], smbs["insulin"].to_numpy(dtype=float), meals["start"], after)
    net = (tables.basal["delivered"] - tables.basal["scheduled"]).to_numpy() / 60
    meals["extra_basal_u"] = sum_between(tables.basal["time"], net, meals["start"], after)
    meals["bg_start"] = values_at(meals["start"], cgm, tolerance)
    for hour in (1, 2, 3, 4):
        meals[f"bg_{hour}h"] = values_at(meals["start"] + pd.Timedelta(hours=hour), cgm, tolerance)
    peaks = [cgm.loc[(cgm["time"] >= s) & (cgm["time"] <= e)] for s, e in zip(meals["start"], after, strict=True)]
    meals["bg_peak"] = [float(p["bg"].max()) if len(p) else np.nan for p in peaks]
    meals["minutes_to_peak"] = [
        float(minutes(pd.Series([p.loc[p["bg"].idxmax(), "time"] - s])).iloc[0]) if len(p) else np.nan
        for p, s in zip(peaks, meals["start"], strict=True)
    ]
    meals["bg_min"] = [peak_between(cgm, s, e, np.nanmin) for s, e in zip(meals["start"], after, strict=True)]
    meals["rise"] = meals["bg_peak"] - meals["bg_start"]
    meals["change_4h"] = meals["bg_4h"] - meals["bg_start"]
    meals["went_low"] = meals["bg_min"] < LOW
    meals["time_in_range"] = [((p["bg"] >= LOW) & (p["bg"] <= HIGH)).mean() if len(p) else np.nan for p in peaks]
    meals["time_above_10"] = [(p["bg"] > HIGH).mean() if len(p) else np.nan for p in peaks]
    following = meals["start"].shift(-1)
    meals["clean"] = ((following - meals["start"]) > hours).fillna(True)
    meals["carb_ratio"] = profile_value(meals["start"], switches, "carb_ratio")
    meals["isf"] = profile_value(meals["start"], switches, "isf")
    meals["grams_per_unit_given"] = meals["carbs_g"] / meals["bolus_u"].where(meals["bolus_u"] > 0)
    meals["settings_period"] = settings_period(meals["start"], changes)
    return meals.rename(columns={"start": "time", "end": "last_carbs_time", "local_start": "local_time"})


def settings_period(times: pd.Series, changes: list[Change]) -> np.ndarray:
    """The number of the settings period each time falls in: 0 before the first change, then one more per change."""
    starts = np.sort(to_ns(pd.Series([c.time for c in changes]))) if changes else np.array([], dtype=np.int64)
    period: np.ndarray = np.searchsorted(starts, to_ns(times), side="right")
    return period


def settings_table(
    switches: list[ProfileSwitch],
    changes: list[Change],
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
) -> pd.DataFrame:
    """Each settings period: when it ran, what changed to start it, and the profile in force, as readable schedules."""
    starts = [data_start, *[c.time for c in changes]]
    ends = [*[c.first for c in changes], data_end]

    def schedule(profile: ProfileSwitch, name: str) -> str:
        values = getattr(profile, name)
        glucose = name in ("isf", "target_low", "target_high")
        return ", ".join(
            f"{start // 60:02d}:{start % 60:02d} {glucose_in_mmol(v, profile) if glucose else v:g}"
            for start, v in values
        )

    rows = []
    for period, (start, end) in enumerate(zip(starts, ends, strict=True)):
        profile = active_at(switches, start)
        change = changes[period - 1] if period else None
        rows.append(
            {
                "settings_period": period,
                "time": start,
                "end_time": end,
                "days": (end - start).total_seconds() / 86400,
                "changed": ""
                if change is None
                else ", ".join([*change.schedules, *(p.name for p in change.preferences)]),
                "preferences_changed": ""
                if change is None
                else "; ".join(f"{p.name} {p.before} to {p.after}" for p in change.preferences),
                **{
                    name: schedule(profile, name)
                    for name in ("basal", "isf", "carb_ratio", "target_low", "target_high")
                },
            },
        )
    return pd.DataFrame(rows)


def days_table(tables: Tables, switches: list[ProfileSwitch]) -> pd.DataFrame:
    """Per local day: glucose figures, insulin by kind and carbs."""
    cgm = tables.cgm.assign(day=local_times(tables.cgm["time"], switches).dt.date)
    rows = []
    for day, readings in cgm.groupby("day"):
        summary = glucose_summary(readings, readings["time"].min(), readings["time"].max())
        rows.append(
            {
                "day": pd.Timestamp(str(day)),
                "readings": len(readings),
                "mean_bg": summary.mean,
                "cv": float(readings["bg"].std() / readings["bg"].mean()),
                "time_in_range": summary.in_range,
                "time_below_3_9": summary.below,
                "time_below_3_0": summary.very_low,
                "time_above_10": summary.above,
                "time_above_13_9": summary.very_high,
            },
        )
    days = pd.DataFrame(rows)
    treatments = tables.treatments.assign(day=pd.to_datetime(local_times(tables.treatments["time"], switches).dt.date))
    smb = treatments["is_smb"].fillna(False).astype(bool)
    insulin = treatments["insulin"].fillna(0)
    basal_day = pd.to_datetime(local_times(tables.basal["time"], switches).dt.date)
    totals = pd.DataFrame(
        {
            "bolus_u": insulin[~smb].groupby(treatments["day"]).sum(),
            "smb_u": insulin[smb].groupby(treatments["day"]).sum(),
            "carbs_g": treatments["carbs"].fillna(0).groupby(treatments["day"]).sum(),
            "basal_u": (tables.basal["delivered"] / 60).groupby(basal_day).sum(),
        },
    )
    days = days.merge(totals, left_on="day", right_index=True, how="left").fillna(
        {"bolus_u": 0, "smb_u": 0, "carbs_g": 0},
    )
    days["total_insulin_u"] = days["bolus_u"] + days["smb_u"] + days["basal_u"]
    return days


def with_local(table: pd.DataFrame, switches: list[ProfileSwitch], column: str = "time") -> pd.DataFrame:
    """A table with the phone-local time next to its UTC time column."""
    return table.assign(
        **{f"local_{column}" if column != "time" else "local_time": local_times(table[column], switches)},
    )


def query_tables(tables: Tables, switches: list[ProfileSwitch], changes: list[Change]) -> dict[str, pd.DataFrame]:
    """Every table to query, by name."""
    data_start, data_end = tables.cgm["time"].min(), tables.cgm["time"].max()
    target = float(np.median([glucose_in_mmol(v, switches[-1]) for _, v in switches[-1].target_low]))
    lows = low_episodes(tables, switches).rename(
        columns={"start": "time", "end": "end_time", "local_start": "local_time"},
    )
    fasting = fasting_stretches(tables, switches).rename(
        columns={"start": "time", "end": "end_time", "local_start": "local_time"},
    )
    loop_columns = [
        "t0", "bg", "iob", "cob", "sensitivity_ratio", "target_bg", "eventual_bg", "insulin_req", "suggested_rate",
        "enacted_rate", "smb_allowed", "learned_rate", "learned_smb", "learned_forecast_30", "learned_forecast_60",
        "learned_used",
    ]  # fmt: skip
    loops = tables.loops.reindex(columns=loop_columns).rename(columns={"t0": "time"})
    return {
        "glucose": with_local(tables.cgm[["time", "bg"]], switches),
        "treatments": with_local(
            tables.treatments[
                ["time", "event_type", "insulin", "carbs", "is_smb", "absolute", "duration_min", "notes"]
            ],
            switches,
        ),
        "loops": with_local(loops, switches),
        "basal": tables.basal[["time", "scheduled", "delivered"]],
        "meals": meals_table(tables, switches, changes),
        "corrections": corrections(tables, switches, target).rename(columns={"local_time": "local_time"}),
        "lows": lows,
        "fasting": fasting,
        "days": days_table(tables, switches),
        "settings": settings_table(switches, changes, data_start, data_end),
    }
