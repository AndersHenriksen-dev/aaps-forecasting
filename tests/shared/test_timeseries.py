"""Matching events to points in time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.shared.timeseries import values_at, window_sums
from tests.helpers import at, ramp


def test_window_sums_count_an_event_at_t0_but_not_one_just_after() -> None:
    t0 = pd.Series([at(60)])
    times = pd.Series([at(50), at(60), at(61), at(20)])
    sums = window_sums(t0, times, np.array([1.0, 2.0, 50.0, 4.0]), [(0, 30), (30, 60)], "x")
    assert sums["x_0_30"][0] == 3.0
    assert sums["x_30_60"][0] == 4.0


def test_values_at_takes_the_nearest_reading_within_the_tolerance_only() -> None:
    cgm = ramp(10)
    found = values_at(pd.Series([at(10), at(12.5)]), cgm, pd.Timedelta(minutes=1))
    assert np.isclose(found[0], 5.7)
    assert np.isnan(found[1])
