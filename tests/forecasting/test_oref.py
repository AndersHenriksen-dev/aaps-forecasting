"""Which of oref's curves counts as AAPS's forecast."""

from __future__ import annotations

import pandas as pd

from aapsml.lib.data.tables import loop_tables
from aapsml.lib.forecasting.oref import selected_forecast, selected_minimum
from tests.helpers import START, devicestatus


def test_the_cob_curve_is_used_with_carbs_on_board_and_uam_without() -> None:
    curves = {"IOB": [90.0] * 13, "COB": [180.0] * 13, "UAM": [126.0] * 13}
    later = START + pd.Timedelta(minutes=5)
    predictions, loops = loop_tables([devicestatus(START, curves, cob=30), devicestatus(later, curves, cob=0)])
    selected = selected_forecast(predictions, loops, [60]).set_index("t0")["selected"]
    assert selected[START] == 10.0
    assert selected[later] == 7.0


def test_a_curve_that_ends_early_falls_back_to_the_next_one_at_that_horizon() -> None:
    curves = {"IOB": [90.0] * 25, "COB": [180.0] * 7}  # COB stops after 30 minutes
    predictions, loops = loop_tables([devicestatus(START, curves, cob=30)])
    selected = selected_forecast(predictions, loops, [30, 60]).set_index("horizon_min")["selected"]
    assert (selected[30], selected[60]) == (10.0, 5.0)


def test_the_window_minimum_looks_only_inside_the_window() -> None:
    curves = {"IOB": [90.0, 90.0, 36.0] + [90.0] * 10, "ZT": [90.0] * 12 + [18.0]}
    predictions, loops = loop_tables([devicestatus(START, curves)])
    lowest = selected_minimum(predictions, loops, window_min=30, step_min=5).iloc[0]
    assert (lowest["selected_min"], lowest["any_curve_min"]) == (2.0, 2.0)
    assert selected_minimum(predictions, loops, window_min=60, step_min=5).iloc[0]["any_curve_min"] == 1.0
