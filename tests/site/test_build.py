"""The website: pages render with their recommendation, citations and chart data."""

from __future__ import annotations

import json
import re

import numpy as np

from aapsml.lib.site.build import Json, clean, render_site

PAGE: Json = {
    "key": "basal",
    "name": "Basal rates",
    "tab": "Basal",
    "status": "change",
    "confidence": "high",
    "current": "0.40 U/h",
    "recommended": "0.48 U/h",
    "summary": "Raise it.",
    "reasons": ["AAPS delivered 2x."],
    "rule": "Hold glucose flat while fasting.",
    "aaps_path": "Profile > Basal",
    "step": "10 to 20%",
    "sources": [
        {"title": "Your AAPS profile", "publisher": "AAPS documentation", "url": "https://example.org/profile"},
    ],
    "overview": {"kind": "lows_by_hour", "rows": [{"hour": 0, "lows": 2}]},
    "unit": "U/h",
    "blocks": [
        {
            "start": "00:00",
            "end": "24:00",
            "current": 0.4,
            "proposed": 0.45,
            "change": 0.125,
            "basis": "AAPS gave more",
        },
    ],
    "cases": [{"label": "clearest", "caption": "A night", "start": 0, "end": 1, "trace": {"cgm_t": [0], "cgm": [6.0]}}],
    "history": [],
}
FACTS: Json = {
    "from": "01 Sep 2026",
    "to": "14 Nov 2026",
    "days": 71,
    "tdd": 43.7,
    "time_in_range": 0.85,
    "time_below": 0.058,
    "time_very_low": 0.01,
    "basal_share": 0.43,
    "scheduled_share": 0.24,
    "autosens_median": 1.45,
    "aaps_version": "3.4",
}
SUMMARY: Json = {
    "days": 3.4, "mean": 7.3, "in_range": 0.86, "below": 0.018, "very_low": 0.002, "above": 0.12, "very_high": 0.03,
}  # fmt: skip
ROWS: list[Json] = [
    {"setting": "basal (U/h)", "block": "00:00-05:00", "before": "0.5", "recommended": "0.6", "after": "0.6",
     "direction": "up"},
    {"setting": "basal (U/h)", "block": "05:00-09:00", "before": "0.45", "recommended": None, "after": "0.54",
     "direction": "up"},
]  # fmt: skip
CHANGE: Json = {"when": "Sun 15 Nov 2026 08:49", "anchor": "change-202611150749", "rows": ROWS}
HISTORY: Json = {
    "periods": [
        {**CHANGE, "what": "basal (U/h), 2 blocks", "summary": SUMMARY},
        {"when": "Fri 04 Sep 2026 19:24", "anchor": None, "what": "start of the data", "summary": SUMMARY},
    ],
    "changes": [CHANGE],
    "applied": [
        {"when": "Fri 20 Nov 2026 08:00", "note": "Settings review: Basal rates changed as recommended on 2026-11-20"},
    ],
}
BUILT = "Sun 15 Nov 2026 09:00"


def test_the_statistics_page_is_rendered_with_its_data_and_linked_from_every_page() -> None:
    data: Json = {"origin": "2026-11-01", "cgm": {"t": [0, 5], "bg": [60, 61]}, "days": [], "meals": [], "changes": []}
    files = render_site([PAGE], FACTS, HISTORY, BUILT, statistics=data)
    assert '"origin": "2026-11-01"' in files["statistics.html"]
    assert 'href="statistics.html"' in files["basal.html"]
    archived = render_site([PAGE], FACTS, HISTORY, BUILT, {"change": "x", "built": "y", "reconstructed": False})
    assert "statistics.html" not in archived
    assert 'href="../../statistics.html"' in archived["basal.html"]


def test_the_index_and_one_page_per_setting_are_rendered() -> None:
    files = render_site([PAGE], FACTS, HISTORY, BUILT)
    assert set(files) == {"index.html", "history.html", "basal.html"}
    assert 'href="basal.html"' in files["index.html"]


def test_a_setting_page_shows_the_recommendation_its_sources_and_valid_chart_data() -> None:
    html = render_site([PAGE], FACTS, HISTORY, BUILT)["basal.html"]
    assert "0.48 U/h" in html
    assert 'href="https://example.org/profile"' in html
    found = re.search(r'<script type="application/json" id="page-data">(.*?)</script>', html, re.S)
    assert found is not None
    data = json.loads(found.group(1))
    assert data["cases"][0]["label"] == "clearest"
    assert data["overview"]["kind"] == "lows_by_hour"


def test_chart_values_are_json_safe() -> None:
    assert clean(float("nan")) is None
    assert clean(np.float64(1.23456)) == 1.235
    assert clean(np.int64(3)) == 3


def test_every_page_has_tabs_with_the_current_one_marked() -> None:
    files = render_site([PAGE], FACTS, HISTORY, BUILT)
    assert '<a href="index.html" aria-current="page">Overview</a>' in files["index.html"]
    assert 'href="basal.html" aria-current="page"' in files["basal.html"]


def test_time_blocks_are_shown_as_a_table() -> None:
    html = render_site([PAGE], FACTS, HISTORY, BUILT)["basal.html"]
    assert "00:00-24:00" in html
    assert "+12%" in html


def test_the_history_page_has_one_row_per_period_and_the_details_of_each_change() -> None:
    html = render_site([PAGE], FACTS, HISTORY, BUILT)["history.html"]
    assert html.count("86.0%") == 2  # one row per period: after the change, and from the start of the data
    assert 'href="#change-202611150749"' in html
    assert '<details id="change-202611150749"' in html
    assert ">none<" in html  # the 05:00 block had too little evidence to recommend from


def test_the_history_page_lists_the_changes_applied_from_the_app() -> None:
    html = render_site([PAGE], FACTS, HISTORY, BUILT)["history.html"]
    assert "Changes applied from the AAPS app" in html
    assert "Basal rates changed as recommended" in html


def test_a_setting_page_ends_with_every_change_and_this_settings_values() -> None:
    other = {**CHANGE, "anchor": "change-202611100800", "what": "max IOB (U) 8 to 6", "rows": [], "summary": SUMMARY}
    page = {**PAGE, "history": [{**CHANGE, "what": "basal (U/h), 2 blocks", "summary": SUMMARY}, other]}
    archives = frozenset({"change-202611150749", "change-202611100800"})
    html = render_site([page], FACTS, HISTORY, BUILT, archives=archives)["basal.html"]
    assert html.index("<h2>History</h2>") > html.index("How to change it in AAPS")
    assert "0.54" in html  # this setting's own values for the change that touched it
    assert "(not this setting)" in html
    assert 'href="past/change-202611100800/basal.html"' in html  # a copy even where basal did not change
    assert "No settings changes in the data yet." in render_site([PAGE], FACTS, HISTORY, BUILT)["basal.html"]


def test_a_setting_without_enough_data_says_so() -> None:
    html = render_site([{**PAGE, "status": "wait"}], FACTS, HISTORY, BUILT)["basal.html"]
    assert "wait for data" in html


def test_a_waiting_page_shows_the_current_values_and_no_recommended_chart() -> None:
    page = {**PAGE, "status": "wait", "recommended": "not enough data yet", "reasons": []}
    html = render_site([page], FACTS, HISTORY, BUILT)["basal.html"]
    assert "By time of day now" in html
    assert "<h2>Why</h2>" not in html
    assert '"status": "wait"' in html


def test_changes_with_a_saved_copy_link_to_the_site_as_it_was() -> None:
    files = render_site([PAGE], FACTS, HISTORY, BUILT, archives=frozenset({"change-202611150749"}))
    assert 'href="past/change-202611150749/index.html"' in files["history.html"]
    assert "past/change-" not in render_site([PAGE], FACTS, HISTORY, BUILT)["history.html"]


def test_the_overview_ends_with_every_change_and_its_copy() -> None:
    html = render_site([PAGE], FACTS, HISTORY, BUILT, archives=frozenset({"change-202611150749"}))["index.html"]
    assert html.index("<h2>History</h2>") > html.index("<h2>Settings</h2>")
    assert 'href="past/change-202611150749/index.html"' in html
    assert "start of the data" not in html  # the opening period is not a change


def test_an_archived_copy_says_what_it_is_and_links_back() -> None:
    archive = {"change": "Sun 15 Nov 2026 08:49", "built": "Sun 15 Nov 2026 08:40", "reconstructed": True}
    html = render_site([PAGE], FACTS, HISTORY, BUILT, archive)["basal.html"]
    assert "Archive: the site as it was before the change on Sun 15 Nov 2026 08:49" in html
    assert "Rebuilt from the data" in html
    assert 'href="../../index.html"' in html
