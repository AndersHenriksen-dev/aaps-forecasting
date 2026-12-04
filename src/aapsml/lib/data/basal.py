"""The active profile over time, and the basal insulin actually delivered, minute by minute.

AAPS adjusts insulin through temp basals. Where no temp basal runs, the pump delivers the scheduled basal of the active
profile. The schedule comes from the `profileJson` stored with each Profile Switch: its local-time blocks, scaled by the
switch's percentage and shifted by its timeshift.

The profile's timezone is also the best record of the phone's local time: devicestatus `utcOffset` is always 0 in this
data, so local times come from here too.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aapsml.lib.data.nightscout import Document
from aapsml.lib.shared.units import UNITS

MINUTES_PER_DAY = 1440

# A daily schedule: (start minute of the local day, value), sorted by start minute.
Schedule = tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class ProfileSwitch:
    """A profile that became active at `time`, with its schedules in the profile's own units."""

    time: pd.Timestamp
    timezone: str
    units: str
    dia_hours: float
    basal: Schedule
    isf: Schedule
    carb_ratio: Schedule
    target_low: Schedule
    target_high: Schedule
    factor: float
    shift_hours: int


def _schedule(blocks: list[Document]) -> Schedule:
    return tuple(sorted((int(b["timeAsSeconds"]) // 60, float(b["value"])) for b in blocks))


def parse_profile_switch(treatment: Document) -> ProfileSwitch:
    """Read the profile stored with one Profile Switch treatment."""
    profile: Document = json.loads(treatment["profileJson"])
    return ProfileSwitch(
        time=pd.Timestamp(treatment["date"], unit="ms", tz="UTC"),
        timezone=str(profile.get("timezone", "UTC")),
        units=str(profile.get("units", "mmol")),
        dia_hours=float(profile.get("dia", 5)),
        basal=_schedule(profile["basal"]),
        isf=_schedule(profile["sens"]),
        carb_ratio=_schedule(profile["carbratio"]),
        target_low=_schedule(profile["target_low"]),
        target_high=_schedule(profile["target_high"]),
        factor=float(treatment.get("percentage", 100)) / 100,
        shift_hours=int(treatment.get("timeshift", 0) or 0),
    )


def profile_switches(treatments: list[Document]) -> list[ProfileSwitch]:
    """Every profile switch that stores its profile, oldest first."""
    found = [
        parse_profile_switch(t)
        for t in treatments
        if t.get("eventType") == "Profile Switch" and t.get("profileJson")
    ]
    return sorted(found, key=lambda s: s.time)


def value_at(schedule: Schedule, minute_of_day: np.ndarray) -> np.ndarray:
    """The schedule's value for each local minute of the day."""
    starts = np.array([start for start, _ in schedule])
    values = np.array([value for _, value in schedule])
    return values[np.searchsorted(starts, minute_of_day, side="right") - 1]


def _active_masks(times: pd.DatetimeIndex, switches: list[ProfileSwitch]) -> list[tuple[ProfileSwitch, np.ndarray]]:
    """Each switch with the times it was active; the first switch also covers earlier times."""
    masks = []
    for i, switch in enumerate(switches):
        start = switch.time if i > 0 else times.min()
        end = switches[i + 1].time if i + 1 < len(switches) else times.max() + pd.Timedelta(minutes=1)
        masks.append((switch, np.asarray((times >= start) & (times < end))))
    return masks


def local_times(times: pd.Series, switches: list[ProfileSwitch]) -> pd.Series:
    """Phone-local wall-clock times (naive), using the timezone of the profile active at each time."""
    index = pd.DatetimeIndex(times)
    out = pd.Series(pd.NaT, index=times.index, dtype="datetime64[ns]")
    for switch, mask in _active_masks(index, switches):
        out[mask] = index[mask].tz_convert(switch.timezone).tz_localize(None).as_unit("ns")
    return out


def scheduled_basal(minutes: pd.DatetimeIndex, switches: list[ProfileSwitch]) -> tuple[np.ndarray, np.ndarray]:
    """Scheduled basal rate (U/h) and local minute of day, for each minute."""
    rate = np.full(len(minutes), np.nan)
    local_minute = np.full(len(minutes), -1, dtype=int)
    for switch, mask in _active_masks(minutes, switches):
        local = minutes[mask].tz_convert(switch.timezone)
        local_minute[mask] = (local.hour * 60 + local.minute).to_numpy()
        shifted = (local_minute[mask] - 60 * switch.shift_hours) % MINUTES_PER_DAY
        rate[mask] = value_at(switch.basal, shifted) * switch.factor
    return rate, local_minute


def basal_table(
    treatments: pd.DataFrame,
    switches: list[ProfileSwitch],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Per minute between start and end: scheduled and delivered basal (U/h) and the local minute of day."""
    minutes = pd.date_range(start.floor("min"), end.ceil("min"), freq="min", tz="UTC")
    scheduled, local_minute = scheduled_basal(minutes, switches)
    delivered = scheduled.copy()
    temps = treatments[treatments["event_type"] == "Temp Basal"].sort_values("time")
    if not temps.empty:
        starts = temps["time"].dt.floor("min").to_numpy()
        ends = (temps["time"] + pd.to_timedelta(temps["duration_min"], unit="m")).dt.floor("min").to_numpy()
        ends = np.minimum(ends, np.append(starts[1:], ends[-1:]))  # a new temp basal cancels the running one
        first = np.searchsorted(minutes.to_numpy(), starts)
        last = np.searchsorted(minutes.to_numpy(), ends)
        for a, b, rate in zip(first, last, temps["absolute"].to_numpy(dtype=float), strict=True):
            delivered[a:b] = rate
    return pd.DataFrame({"time": minutes, "scheduled": scheduled, "delivered": delivered, "local_minute": local_minute})


def glucose_in_mmol(value: float, switch: ProfileSwitch) -> float:
    """A profile glucose value (ISF or target) in mmol/L, whatever units the profile is stored in."""
    return value / UNITS.mgdl_per_mmol if switch.units.lower().startswith("mg") else value


def isf_at(times: pd.Series, switches: list[ProfileSwitch]) -> np.ndarray:
    """The profile ISF (mmol/L per U) active at each time, from the active profile's local-time schedule."""
    index = pd.DatetimeIndex(times)
    isf = np.full(len(index), np.nan)
    for switch, mask in _active_masks(index, switches):
        local = index[mask].tz_convert(switch.timezone)
        minute = ((local.hour * 60 + local.minute).to_numpy() - 60 * switch.shift_hours) % MINUTES_PER_DAY
        isf[mask] = [glucose_in_mmol(v, switch) for v in value_at(switch.isf, minute)]
    return isf
