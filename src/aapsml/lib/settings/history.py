"""Setting changes over time: what changed, what the rules recommended from the data before, and what followed.

AAPS uploads every profile switch to Nightscout with the whole profile, so profile changes (targets, basal, ISF, carb
ratio) come from the data itself; preference changes (SMB, max IOB, autosens limits and others) come from
`preferences`. Each change starts a new evidence period. Recommendations use only the data of one period: the settings
shape what the loop does (a higher basal changes how meals and corrections play out), so data from other periods
describes a different setup. Until the newest period has enough data, the one before it stays the evidence.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.basal import ProfileSwitch, Schedule, glucose_in_mmol, value_at
from aapsml.lib.data.tables import Tables, tables_between
from aapsml.lib.settings.preferences import PreferenceChange, Value
from aapsml.lib.settings.proposals import block_labels, review_settings
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.units import HIGH, LOW


class HistorySettings(BaseModel):
    """How edits group into changes, and the glucose levels the before-and-after summary counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    change_group_minutes: int = Field(gt=0)
    lead_in_hours: float = Field(gt=0)
    min_review_days: float = Field(gt=0)
    very_low_mmol: float = Field(gt=0)
    very_high_mmol: float = Field(gt=0)


SETTINGS = config_for(__name__, HistorySettings)


@dataclass(frozen=True)
class ScheduleInfo:
    """A profile schedule: its name on the site, its tab, and the proposal it is recommended under (None: no rule)."""

    label: str
    tab: str
    proposal: str | None
    all_day: bool  # recommended as one value for the whole day
    glucose: bool  # stored in the profile's glucose units


SCHEDULES = {
    "target_low": ScheduleInfo("target low (mmol/L)", "target", "target low (mmol/L)", True, True),
    "target_high": ScheduleInfo("target high (mmol/L)", "target", None, True, True),
    "basal": ScheduleInfo("basal (U/h)", "basal", "basal (U/h)", False, False),
    "isf": ScheduleInfo("ISF (mmol/L per U)", "isf", "ISF (mmol/L per U)", True, True),
    "carb_ratio": ScheduleInfo("carb ratio (g per U)", "carb_ratio", "carb ratio (g per U)", False, False),
}


@dataclass(frozen=True)
class Change:
    """One change to the settings, possibly saved as several edits a few minutes apart."""

    first: pd.Timestamp  # the first edit: the period before ends here
    time: pd.Timestamp  # the last edit: the period after starts here
    before: ProfileSwitch
    after: ProfileSwitch
    schedules: list[str]  # the profile schedules that differ, as in SCHEDULES
    preferences: list[PreferenceChange]


@dataclass(frozen=True)
class EvidencePeriod:
    """The period recommendations are made from, and a newer change still too recent to judge, if any."""

    start: pd.Timestamp
    end: pd.Timestamp
    newer: Change | None
    ready: pd.Timestamp | None  # when the newer change has enough data to be judged


@dataclass(frozen=True)
class ChangeRow:
    """One value of one changed setting: before, what the rules recommended, and what it was set to."""

    setting: str
    tab: str | None
    block: str
    before: Value
    recommended: Value | None  # None: not enough evidence, or no rule for this setting
    after: Value


@dataclass(frozen=True)
class GlucoseSummary:
    """The consensus glucose figures for one period."""

    start: pd.Timestamp
    end: pd.Timestamp
    days: float
    mean: float
    in_range: float
    below: float
    very_low: float
    above: float
    very_high: float


@dataclass(frozen=True)
class ChangeReview:
    """A change with its values and the glucose in the periods before and after it."""

    change: Change
    rows: list[ChangeRow]
    before: GlucoseSummary
    after: GlucoseSummary


def changed_schedules(before: ProfileSwitch, after: ProfileSwitch) -> list[str]:
    """The schedules that differ between two profiles."""
    return [name for name in SCHEDULES if getattr(before, name) != getattr(after, name)]


def active_at(switches: list[ProfileSwitch], time: pd.Timestamp) -> ProfileSwitch:
    """The profile active at a time; the first one also covers earlier times."""
    earlier = [s for s in switches if s.time <= time]
    return earlier[-1] if earlier else switches[0]


def net_preferences(changes: list[PreferenceChange]) -> list[PreferenceChange]:
    """Several changes of the same preference as one, from its first old value to its last new one; reverts dropped."""
    merged = []
    for name, group in itertools.groupby(sorted(changes, key=lambda c: (c.name, c.time)), key=lambda c: c.name):
        steps = list(group)
        if steps[0].before != steps[-1].after:
            merged.append(PreferenceChange(steps[-1].time, name, steps[0].before, steps[-1].after))
    return merged


def setting_changes(switches: list[ProfileSwitch], preferences: list[PreferenceChange]) -> list[Change]:
    """Every change to the profile's schedules or the tracked preferences, oldest first.

    Edits less than `change_group_minutes` apart are one change. Re-activating the same profile is not a change.
    """
    edits = [new.time for old, new in itertools.pairwise(switches) if changed_schedules(old, new)]
    times = sorted([*edits, *(p.time for p in preferences)])
    gap = pd.Timedelta(minutes=SETTINGS.change_group_minutes)
    groups: list[list[pd.Timestamp]] = []
    for time in times:
        if groups and time - groups[-1][-1] <= gap:
            groups[-1].append(time)
        else:
            groups.append([time])
    changes = []
    for group in groups:
        first, last = group[0], group[-1]
        before = active_at(switches, first - pd.Timedelta(milliseconds=1))
        after = active_at(switches, last)
        moved = net_preferences([p for p in preferences if first <= p.time <= last])
        schedules = changed_schedules(before, after)
        if schedules or moved:
            changes.append(Change(first, last, before, after, schedules, moved))
    return changes


def evidence_period(changes: list[Change], data_start: pd.Timestamp, data_end: pd.Timestamp) -> EvidencePeriod:
    """The latest period between changes with at least `min_review_days` of data, or the newest when none has."""
    starts = [data_start, *[max(c.time, data_start) for c in changes]]
    ends = [*[c.first for c in changes], data_end]
    enough = pd.Timedelta(days=SETTINGS.min_review_days)
    for index in reversed(range(len(starts))):
        if ends[index] - starts[index] >= enough:
            newer = changes[-1] if index < len(changes) else None
            return EvidencePeriod(starts[index], ends[index], newer, newer.time + enough if newer else None)
    return EvidencePeriod(starts[-1], ends[-1], None, None)


def period_tables(tables: Tables, start: pd.Timestamp, end: pd.Timestamp) -> Tables:
    """The tables for one evidence period."""
    return tables_between(tables, start, end, pd.Timedelta(hours=SETTINGS.lead_in_hours))


def glucose_summary(cgm: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> GlucoseSummary:
    """Time in range and around it, from the readings of one period."""
    bg = cgm["bg"]
    return GlucoseSummary(
        start=start,
        end=end,
        days=(end - start).total_seconds() / 86400,
        mean=float(bg.mean()),
        in_range=float(((bg >= LOW) & (bg <= HIGH)).mean()),
        below=float((bg < LOW).mean()),
        very_low=float((bg < SETTINGS.very_low_mmol).mean()),
        above=float((bg > HIGH).mean()),
        very_high=float((bg > SETTINGS.very_high_mmol).mean()),
    )


def recommended(proposals: pd.DataFrame | None, setting: str | None, block: str, current: float) -> float | None:
    """The proposed value for one block, or None when there is no rule or not enough evidence."""
    if proposals is None or setting is None:
        return None
    rows = proposals[(proposals["setting"] == setting) & (proposals["block"] == block)]
    if rows.empty:  # targets are only proposed when lows are too frequent; otherwise the rule says keep
        return current
    row = rows.iloc[0]
    return float(row["proposed"]) if bool(row["enough"]) else None


def schedule_rows(change: Change, proposals: pd.DataFrame | None) -> list[ChangeRow]:
    """The changed profile values: per block for schedules that vary through the day, one value for the rest."""
    rows = []
    for name in change.schedules:
        info = SCHEDULES[name]
        before: Schedule = getattr(change.before, name)
        after: Schedule = getattr(change.after, name)
        if info.all_day:
            old, new = float(np.median([v for _, v in before])), float(np.median([v for _, v in after]))
            if info.glucose:
                old, new = glucose_in_mmol(old, change.before), glucose_in_mmol(new, change.after)
            pairs = [("all day", old, new)]
        else:
            pairs = [
                (block, old, float(value_at(after, np.array([start]))[0]))
                for (start, old), block in zip(before, block_labels(before), strict=True)
            ]
        rows += [
            ChangeRow(info.label, info.tab, block, old, recommended(proposals, info.proposal, block, old), new)
            for block, old, new in pairs
            if not np.isclose(old, new)
        ]
    return rows


def preference_rows(change: Change) -> list[ChangeRow]:
    """The changed preferences, which no rule here recommends a number for."""
    return [ChangeRow(p.preference.label, p.preference.tab, "", p.before, None, p.after) for p in change.preferences]


def change_history(tables: Tables, switches: list[ProfileSwitch], changes: list[Change]) -> list[ChangeReview]:
    """Every change, newest first, with what the rules recommended from the period before it."""
    data_start, data_end = tables.cgm["time"].min(), tables.cgm["time"].max() + pd.Timedelta(minutes=1)
    starts = [data_start, *[c.time for c in changes]]
    ends = [*[c.first for c in changes], data_end]
    reviews = []
    for index, change in enumerate(changes):
        if change.first <= data_start:
            continue
        before = period_tables(tables, starts[index], ends[index])
        rows = preference_rows(change)
        if change.schedules:
            known = [s for s in switches if s.time < change.first]
            long_enough = ends[index] - starts[index] >= pd.Timedelta(days=SETTINGS.min_review_days)
            proposals = review_settings(before, known, smb_blocked=False).proposals if long_enough else None
            rows = schedule_rows(change, proposals) + rows
        after = period_tables(tables, change.time, ends[index + 1])
        reviews.append(
            ChangeReview(
                change=change,
                rows=rows,
                before=glucose_summary(before.cgm, starts[index], ends[index]),
                after=glucose_summary(after.cgm, change.time, ends[index + 1]),
            ),
        )
    return reviews[::-1]
