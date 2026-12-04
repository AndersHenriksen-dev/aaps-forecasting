"""Small drawing helpers shared by every figure."""

from __future__ import annotations

from aapsml.lib.reporting.style import SETTINGS, merge_events, signed
from tests.helpers import at


def test_events_closer_than_the_gap_share_one_label() -> None:
    merged = merge_events([at(0), at(10), at(100)], [2.0, 3.0, 1.0])
    assert merged == [(at(0), 5.0), (at(100), 1.0)]


def test_signed_numbers_use_a_true_minus_sign() -> None:
    assert (signed(-0.84, 2), signed(0.4)) == ("−0.84", "+0.4")


def test_both_themes_define_full_ramps() -> None:
    for theme in SETTINGS.themes.values():
        assert len(theme.oranges) == len(theme.blues) == 8
        assert len(theme.diverging) == 7
