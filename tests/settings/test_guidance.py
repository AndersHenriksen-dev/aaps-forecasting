"""Guidance: every setting cites a source, cases are picked from both ends, and AAPS limits are read from its logs."""

from __future__ import annotations

import pandas as pd

from aapsml.lib.settings.guidance import (
    SETTINGS,
    Recommendation,
    confidence,
    latest_configuration,
    latest_number,
    pick,
    waiting,
)
from tests.helpers import switch


def test_every_setting_cites_at_least_one_known_source() -> None:
    for setting in SETTINGS.settings.values():
        assert setting.sources
        assert all(name in SETTINGS.sources for name in setting.sources)


def test_cases_are_picked_from_the_top_middle_and_bottom() -> None:
    table = pd.DataFrame({"score": [5.0, 1.0, 3.0, 4.0, 2.0]})
    assert pick(table, "score", ("top", "middle", "bottom")) == [(0, "top"), (2, "middle"), (1, "bottom")]


def test_a_single_case_is_shown_once() -> None:
    assert pick(pd.DataFrame({"score": [1.0]}), "score", ("top", "middle", "bottom")) == [(0, "bottom")]


def test_few_cases_mean_low_confidence() -> None:
    assert confidence(3) == "low"
    assert confidence(100) == "high"
    assert confidence(100, agree=False) == "medium"


def test_aaps_limits_come_from_the_newest_loop_runs() -> None:
    devicestatus: list[dict[str, object]] = [
        {"openaps": {"suggested": {"reason": "temp 4.00 to maxSafeBasal: 4, max_iob 8.0"}}},
        {
            "openaps": {"suggested": {"reason": "to maxSafeBasal: 5"}},
            "configuration": {"sensitivityConfiguration": {"autosens_max": 3}},
        },
    ]
    assert latest_number(devicestatus, r"maxSafeBasal: ([0-9.]+)") == 5.0
    assert latest_number(devicestatus, r"max_iob ([0-9.]+)") == 8.0
    assert latest_configuration(devicestatus)["sensitivityConfiguration"] == {"autosens_max": 3}


def test_a_recent_change_holds_back_every_recommendation_and_shows_the_current_values() -> None:
    profile = switch([(0, 0.65), (300, 0.6)])
    advice = Recommendation(
        key="basal", current="0.6 to 0.54 U/h", recommended="+8%", status="change", confidence="high",
        summary="Raise it.", reasons=["AAPS delivered more."],
    )  # fmt: skip
    held = waiting(advice, profile, "Wed 18 Nov 2026 17:57", "Fri 20 Nov 2026 17:57")
    assert (held.status, held.recommended) == ("wait", "not enough data yet")
    assert "Fri 20 Nov 2026 17:57" in held.summary
    assert held.current == "0.6 to 0.65 U/h in 2 blocks"
    assert [(b.start, b.current, b.proposed) for b in held.blocks] == [("00:00", 0.65, 0.65), ("05:00", 0.6, 0.6)]
    assert held.cases == [] and held.reasons == []


def test_the_forks_preferences_line_wins_over_orefs_occasional_mentions() -> None:
    older = {"openaps": {"suggested": {"reason": "adj. req. rate: 6 to maxSafeBasal: 5.4"}}}
    line = "PREFS v1 max_iob=8.0 max_basal=6.5 max_iob_setting=8.0 max_basal_setting=5.0"  # constrained, then set
    newer = {"openaps": {"suggested": {"consoleLog": [line]}}}
    assert latest_number([older, newer], r"PREFS v1 [^\n]*max_basal_setting=([0-9.]+)") == 5.0
    assert latest_number([older, newer], r"PREFS v1 [^\n]*max_iob_setting=([0-9.]+)") == 8.0
