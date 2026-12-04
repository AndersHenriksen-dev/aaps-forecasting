"""Statistics data: readings as compact local minutes, what the loop did each minute, and daily totals."""

from __future__ import annotations

import pandas as pd

from aapsml.lib.data.tables import Tables
from aapsml.lib.site.statistics import cgm_columns, daily_rows, loop_states
from tests.helpers import START, at, switch

PROFILE = switch([(0, 0.5)])


def test_readings_become_local_minutes_and_tenths() -> None:
    cgm = pd.DataFrame({"time": [at(10), at(0)], "bg": [6.04, 5.5]})
    columns = cgm_columns(cgm, [PROFILE], START.tz_localize(None))
    assert columns == {"t": [0, 10], "bg": [55, 60]}


def test_each_minute_is_a_zero_temp_or_below_at_or_above_the_schedule() -> None:
    basal = pd.DataFrame({"delivered": [0.0, 0.3, 0.5, 0.51, 0.9], "scheduled": [0.5] * 5})
    assert loop_states(basal).tolist() == [
        "zero temp", "below schedule", "at schedule", "at schedule", "above schedule",
    ]  # fmt: skip


def test_days_add_up_insulin_carbs_and_loop_minutes_per_hour() -> None:
    minutes = pd.date_range(START, periods=120, freq="min", tz="UTC")
    basal = pd.DataFrame({"time": minutes, "scheduled": 0.6, "delivered": [1.2] * 60 + [0.0] * 60})
    treatments = pd.DataFrame(
        {"time": [at(30), at(40)], "insulin": [2.0, 0.3], "carbs": [40.0, 0.0], "is_smb": [None, True]},
    )
    loops = pd.DataFrame({"t0": [at(5), at(10), at(15)], "sensitivity_ratio": [1.0, 1.2, 1.4]})
    tables = Tables(pd.DataFrame({"time": [], "bg": []}), treatments, pd.DataFrame(), loops, basal)
    [day] = daily_rows(tables, [PROFILE])
    assert (day["basal"], day["bolus"], day["smb"], day["carbs"], day["autosens"]) == (1.2, 2.0, 0.3, 40.0, 1.2)
    assert day["above schedule"] == [60] + [0] * 23
    assert day["zero temp"] == [0, 60] + [0] * 22
