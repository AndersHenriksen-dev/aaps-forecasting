"""Settings proposals: limits on each change, schedule blocks, fasting time and the observations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.data.tables import Tables
from aapsml.lib.settings.proposals import (
    SETTINGS,
    block_labels,
    block_of,
    capped,
    markdown_table,
    smb_was_blocked,
    target_proposals,
    time_since_last,
)
from tests.helpers import START, at, switch

EMPTY = pd.DataFrame()


def test_a_proposal_moves_at_most_the_allowed_fraction() -> None:
    limit = SETTINGS.max_change_fraction
    assert capped(1.0, 3.0, 0.05) == 1.0 + limit
    assert capped(1.0, 0.1, 0.05) == 1.0 - limit
    assert capped(1.0, 1.05, 0.05) == 1.05


def test_a_proposal_rounds_to_a_settable_step_towards_the_current_value() -> None:
    assert capped(0.45, 1.05, 0.05) == 0.5  # the 20% cap is 0.54, which the pump cannot set
    assert capped(10.0, 9.22, 0.1) == 9.3
    assert capped(1.0, 1.07, 0.05) == 1.05


def test_a_proposal_from_a_value_off_the_pump_grid_lands_on_the_grid() -> None:
    assert capped(0.54, 1.0, 0.05) == 0.6  # cap 0.648; 0.54 + 2 steps would be 0.64, which the pod rounds to 0.65
    assert capped(0.48, 1.0, 0.05) == 0.55
    assert capped(0.54, 0.545, 0.05) == 0.54  # no grid value between the current value and the estimate


def test_schedule_blocks_are_labelled_and_found_by_local_minute() -> None:
    schedule = ((0, 0.5), (360, 1.0), (1320, 0.6))
    assert block_labels(schedule) == ["00:00-06:00", "06:00-22:00", "22:00-24:00"]
    assert block_of(schedule, np.array([0, 359, 360, 1439])).tolist() == [0, 0, 1, 2]


def test_hours_since_the_last_event_are_infinite_before_the_first() -> None:
    hours = time_since_last(pd.Series([at(0), at(90), at(300)]), pd.Series([at(60), at(240)]))
    assert np.isinf(hours[0])
    assert np.allclose(hours[1:], [0.5, 1.0])


def test_the_low_target_is_raised_only_when_time_below_range_is_too_high() -> None:
    times = pd.Series([START + pd.Timedelta(minutes=5 * i) for i in range(100)])
    profile = switch([(0, 0.5)])

    def tables_with(bg: np.ndarray) -> Tables:
        return Tables(pd.DataFrame({"time": times, "bg": bg}), EMPTY, EMPTY, EMPTY, EMPTY)

    assert target_proposals(tables_with(np.full(100, 6.0)), profile, [profile]) == []
    rows = target_proposals(tables_with(np.where(np.arange(100) < 10, 3.5, 6.0)), profile, [profile])
    assert len(rows) == 1
    assert rows[0]["proposed"] == 5.5 + SETTINGS.target_raise_mmol
    assert "10.0% of readings" in str(rows[0]["evidence"])


def test_blocked_smbs_are_found_in_the_loop_log() -> None:
    blocked = {"openaps": {"suggested": {"consoleError": ["SMB disabled (!microBolusAllowed)"]}}}
    assert smb_was_blocked([{"openaps": {"suggested": {}}}, blocked])
    assert not smb_was_blocked([{"openaps": {"suggested": {"consoleError": ["all fine"]}}}, {}])


def test_markdown_tables_leave_missing_values_empty() -> None:
    table = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"]})
    assert markdown_table(table) == "| a | b |\n|---|---|\n| 1.0 | x |\n|  | y |"
