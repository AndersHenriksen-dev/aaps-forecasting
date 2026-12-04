"""Preferences over time: read from AAPS's configuration and the loop log, with short flips ignored."""

from __future__ import annotations

import pandas as pd

from aapsml.lib.data.nightscout import Document
from aapsml.lib.settings.preferences import configuration_values, preference_changes, settled_values
from tests.helpers import at

HOUR = pd.Timedelta(hours=1)


def test_a_value_counts_only_once_it_has_held_long_enough() -> None:
    times = [at(m) for m in (0, 60, 120, 125, 180, 240)]
    values = pd.Series([False, False, True, False, False, False], index=times)  # a 5-minute flip to True
    assert settled_values(values, HOUR) == [(at(0), False)]


def test_a_lasting_change_is_found_with_its_start() -> None:
    times = [at(m) for m in (0, 60, 120, 180, 240)]
    values = pd.Series([8.0, 8.0, 6.0, 6.0, 6.0], index=times)
    assert settled_values(values, HOUR) == [(at(0), 8.0), (at(120), 6.0)]


def test_configuration_values_follow_a_dotted_path() -> None:
    statuses: list[Document] = [
        {"created_at": "2026-10-01T00:00:00Z", "configuration": {"sensitivityConfiguration": {"autosens_max": 3}}},
        {"created_at": "2026-10-01T00:05:00Z"},
        {"created_at": "2026-10-02T00:00:00Z", "configuration": {"sensitivityConfiguration": {"autosens_max": 2}}},
    ]
    found = configuration_values(statuses, "sensitivityConfiguration.autosens_max")
    assert found.tolist() == [3, 2]


def test_changes_come_from_the_loop_log() -> None:
    loops = pd.DataFrame(
        {
            "t0": [at(m) for m in range(0, 300, 60)],
            "smb_allowed": [False, False, True, True, True],
            "pref_max_iob_setting": [None, 8.0, 8.0, 6.0, 6.0],  # logged from the fork's build onwards
        },
    )
    changes = preference_changes([], loops)
    assert [(c.name, c.before, c.after, c.time) for c in changes] == [
        ("smb_allowed", False, True, at(120)),
        ("max_iob", 8.0, 6.0, at(180)),  # its first logged value is where it starts, not a change
    ]
