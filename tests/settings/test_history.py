"""Settings history: edits group into changes, evidence starts after the last one, and changed values line up."""

from __future__ import annotations

import dataclasses

import pandas as pd

from aapsml.lib.data.basal import ProfileSwitch, Schedule
from aapsml.lib.data.tables import Tables, tables_between
from aapsml.lib.settings.guidance import block_status
from aapsml.lib.settings.history import evidence_period, glucose_summary, schedule_rows, setting_changes
from aapsml.lib.settings.preferences import PreferenceChange
from tests.helpers import at, switch

BASE = switch([(0, 0.5), (300, 0.45)])


def edited(minutes: float, **schedules: Schedule) -> ProfileSwitch:
    """The base profile saved at a later time, with some schedules replaced."""
    return dataclasses.replace(BASE, time=at(minutes), **schedules)  # type: ignore[arg-type]  # mypy reads ** as every field


def test_edits_a_few_minutes_apart_are_one_change_and_reactivations_are_none() -> None:
    switches = [
        BASE,
        edited(60),  # the same profile again: not a change
        edited(24 * 60, target_low=((0, 6.3),)),
        edited(24 * 60 + 9, target_low=((0, 6.3),), basal=((0, 0.6), (300, 0.54))),
    ]
    changes = setting_changes(switches, [])
    assert len(changes) == 1
    assert changes[0].first == at(24 * 60)
    assert changes[0].time == at(24 * 60 + 9)
    assert changes[0].schedules == ["target_low", "basal"]


def test_a_preference_change_near_a_profile_edit_joins_it_and_one_undone_is_dropped() -> None:
    later = edited(600, basal=((0, 0.6), (300, 0.54)))
    preferences = [
        PreferenceChange(at(620), "max_iob", 8.0, 6.0),
        PreferenceChange(at(3000), "uam", True, False),
        PreferenceChange(at(3010), "uam", False, True),
    ]
    changes = setting_changes([BASE, later], preferences)
    assert len(changes) == 1
    assert changes[0].schedules == ["basal"]
    assert [(p.name, p.before, p.after) for p in changes[0].preferences] == [("max_iob", 8.0, 6.0)]


def test_the_evidence_is_the_latest_period_with_enough_data() -> None:
    day = 24 * 60
    assert evidence_period([], at(0), at(day)).start == at(0)
    changes = setting_changes([BASE, edited(3 * day, basal=((0, 0.6), (300, 0.54)))], [])
    settled = evidence_period(changes, at(0), at(6 * day))
    assert (settled.start, settled.end, settled.newer) == (at(3 * day), at(6 * day), None)
    recent = evidence_period(changes, at(0), at(3 * day + 60))  # one hour after the change: the period before it
    assert (recent.start, recent.end) == (at(0), at(3 * day))
    assert recent.newer == changes[0]
    assert recent.ready == at(5 * day)  # two days after the change


def test_changed_values_line_up_with_what_was_recommended() -> None:
    after = edited(600, basal=((0, 0.6), (300, 0.54)))
    change = setting_changes([BASE, after], [])[0]
    proposals = pd.DataFrame(
        {
            "setting": ["basal (U/h)", "basal (U/h)"],
            "block": ["00:00-05:00", "05:00-24:00"],
            "enough": [True, False],
            "proposed": [0.6, 0.45],
        },
    )
    rows = schedule_rows(change, proposals)
    assert [(r.block, r.before, r.recommended, r.after) for r in rows] == [
        ("00:00-05:00", 0.5, 0.6, 0.6),
        ("05:00-24:00", 0.45, None, 0.54),  # not enough evidence: no recommendation
    ]


def test_a_period_keeps_earlier_treatments_for_the_time_since_the_last_meal() -> None:
    times = pd.Series([at(m) for m in range(0, 600, 60)])
    frame = pd.DataFrame({"time": times, "bg": 6.0})
    loops = pd.DataFrame({"t0": times})
    tables = Tables(frame, frame.assign(carbs=1.0), loops, loops, frame)
    period = tables_between(tables, at(300), at(480), pd.Timedelta(hours=2))
    assert period.cgm["time"].tolist() == [at(300), at(360), at(420)]
    assert period.treatments["time"].min() == at(180)


def test_glucose_summary_counts_the_consensus_ranges() -> None:
    cgm = pd.DataFrame({"bg": [2.9, 3.5, 6.0, 6.0, 11.0, 14.5, 6.0, 6.0, 6.0, 6.0]})
    summary = glucose_summary(cgm, at(0), at(1440))
    assert summary.days == 1
    assert (summary.very_low, summary.below, summary.in_range) == (0.1, 0.2, 0.6)
    assert (summary.above, summary.very_high) == (0.2, 0.1)


def test_a_block_setting_waits_while_a_block_lacks_evidence() -> None:
    rows = pd.DataFrame({"current": [0.5, 0.5], "proposed": [0.5, 0.5], "enough": [True, False]})
    assert block_status(rows) == "wait"
    assert block_status(rows.assign(enough=True)) == "keep"
    assert block_status(rows.assign(proposed=[0.55, 0.5])) == "change"
