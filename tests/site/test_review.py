"""The app's review: complete new schedules per profile setting, and when a review is due."""

from __future__ import annotations

import dataclasses

import pandas as pd

from aapsml.lib.settings.proposals import SETTINGS as PROPOSALS
from aapsml.lib.site.review import review_json, schedule_change
from aapsml.lib.site.snapshots import Json
from tests.helpers import switch

PROFILE = dataclasses.replace(
    switch([(0, 0.6), (300, 0.54)]),
    isf=((0, 2.5), (720, 3.0)),
    carb_ratio=((0, 11.0), (480, 9.3)),
    target_low=((0, 6.3),),
    target_high=((0, 6.3),),
)
PROPOSALS_TABLE = pd.DataFrame(
    {
        "setting": ["basal (U/h)", "basal (U/h)", "ISF (mmol/L per U)", "carb ratio (g per U)", "carb ratio (g per U)",
                    "target low (mmol/L)"],
        "current": [0.6, 0.54, 2.75, 11.0, 9.3, 6.3],
        "proposed": [0.65, 0.6, 2.475, 11.0, 9.0, 6.8],
    },
)  # fmt: skip


def values(change: list[Json] | None, schedule: str) -> list[object]:
    assert change is not None
    item = next(item for item in change if item["schedule"] == schedule)
    blocks = item["values"]
    assert isinstance(blocks, list)
    return [(block["seconds"], block["value"]) for block in blocks]


def test_block_settings_take_each_blocks_proposal() -> None:
    assert values(schedule_change("basal", PROFILE, PROPOSALS_TABLE), "basal") == [(0, 0.65), (18000, 0.6)]
    assert values(schedule_change("carb_ratio", PROFILE, PROPOSALS_TABLE), "carb_ratio") == [(0, 11.0), (28800, 9.0)]


def test_isf_moves_every_block_by_the_proposed_factor() -> None:
    assert values(schedule_change("isf", PROFILE, PROPOSALS_TABLE), "isf") == [(0, 2.2), (43200, 2.7)]  # x 0.9


def test_targets_rise_together() -> None:
    change = schedule_change("target", PROFILE, PROPOSALS_TABLE)
    rise = 6.3 + PROPOSALS.target_raise_mmol
    assert values(change, "target_low") == [(0, round(rise, 2))]
    assert values(change, "target_high") == [(0, round(rise, 2))]


def test_each_block_carries_the_value_it_was_computed_from() -> None:
    change = schedule_change("basal", PROFILE, PROPOSALS_TABLE)
    assert change is not None
    blocks = change[0]["values"]
    assert isinstance(blocks, list)
    assert [block["from"] for block in blocks] == [0.6, 0.54]


def test_settings_outside_the_profile_have_no_schedule() -> None:
    assert schedule_change("max_iob", PROFILE, PROPOSALS_TABLE) is None


def page(key: str, status: str) -> Json:
    return {"key": key, "name": key, "status": status, "confidence": "high", "current": "", "recommended": "",
            "summary": "", "aaps_path": "", "apply": None}  # fmt: skip


def test_a_review_is_due_only_with_a_change_and_no_recent_settings_change() -> None:
    built = pd.Timestamp("2026-11-19 12:00", tz="UTC")
    pages = [page("target", "keep"), page("basal", "change")]
    due = review_json(pages, {"pending_change": None}, built, "mmol")
    assert (due["due"], due["next"]) == (True, "basal")
    held = review_json(pages, {"pending_change": "Wed 18 Nov", "ready_utc": "2026-11-20T16:57:36+00:00"}, built, "mmol")
    assert (held["due"], held["next"], held["ready"]) == (False, None, "2026-11-20T16:57:36+00:00")
    quiet = review_json([page("basal", "keep")], {"pending_change": None}, built, "mmol")
    assert quiet["due"] is False
