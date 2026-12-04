"""AAPS preferences over time, and when each one changed.

AAPS uploads only part of its preferences. Its configuration snapshot (algorithm, autosens limits, smoothing) arrives
with some loop runs, and every loop run's log says whether SMBs were allowed. Max IOB, max basal and the SMB and UAM
switches are uploaded by no stock AAPS; the AAPS fork logs them with each loop run, so they appear from the build that
added it onwards.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.nightscout import Document
from aapsml.lib.shared.config import config_for

Value = float | bool | str


class Preference(BaseModel):
    """One tracked preference: its name on the site, the tab it belongs to, and where it is recorded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    tab: str | None
    source: Literal["configuration", "loop"]
    key: str  # a dotted path into the configuration snapshot, or a loop-table column


class PreferenceSettings(BaseModel):
    """The tracked preferences, and how long a new value must hold to count as a change."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_hold_minutes: int = Field(gt=0)
    preferences: dict[str, Preference]


SETTINGS = config_for(__name__, PreferenceSettings)


@dataclass(frozen=True)
class PreferenceChange:
    """One preference that changed value."""

    time: pd.Timestamp
    name: str
    before: Value
    after: Value

    @property
    def preference(self) -> Preference:
        """What the preference is called and where it belongs."""
        return SETTINGS.preferences[self.name]


def dig(document: Document, path: str) -> object:
    """The value at a dotted path in a nested document, or None."""
    value: object = document
    for part in path.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def configuration_values(devicestatus: list[Document], path: str) -> pd.Series:
    """One configuration value from every snapshot that holds it, indexed by upload time."""
    found = {
        pd.Timestamp(status["created_at"]): value
        for status in devicestatus
        if isinstance(status.get("configuration"), dict)
        and status.get("created_at")
        and (value := dig(status["configuration"], path)) is not None
    }
    return pd.Series(found, dtype=object).sort_index()


def loop_values(loops: pd.DataFrame, column: str) -> pd.Series:
    """One loop-table column where it has a value, indexed by loop time."""
    if column not in loops:
        return pd.Series(dtype=object)
    return loops.set_index("t0")[column].dropna().sort_index()


def settled_values(values: pd.Series, hold: pd.Timedelta) -> list[tuple[pd.Timestamp, Value]]:
    """The runs of equal values that lasted at least `hold`, as (start, value), with neighbouring equal runs merged.

    A run lasts until the next run starts; the last one until its latest observation.
    """
    if values.empty:
        return []
    starts = values.ne(values.shift()).to_numpy()
    run_times = values.index[starts]
    run_values = values[starts].tolist()
    ends = [*run_times[1:], values.index[-1]]
    settled: list[tuple[pd.Timestamp, Value]] = []
    for start, end, value in zip(run_times, ends, run_values, strict=True):
        if end - start >= hold and (not settled or settled[-1][1] != value):
            settled.append((start, value))
    return settled


def preference_changes(devicestatus: list[Document], loops: pd.DataFrame) -> list[PreferenceChange]:
    """Every settled change of a tracked preference, oldest first."""
    hold = pd.Timedelta(minutes=SETTINGS.min_hold_minutes)
    changes = []
    for name, preference in SETTINGS.preferences.items():
        values = (
            configuration_values(devicestatus, preference.key)
            if preference.source == "configuration"
            else loop_values(loops, preference.key)
        )
        runs = settled_values(values, hold)
        changes += [
            PreferenceChange(time, name, before, after) for (_, before), (time, after) in itertools.pairwise(runs)
        ]
    return sorted(changes, key=lambda change: change.time)
