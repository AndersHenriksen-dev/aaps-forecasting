"""Low-glucose targets, inputs and warning scores."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.forecasting.lows import model_inputs, operating_point, precision_at_recall, window_minimum
from tests.helpers import ramp


def test_the_window_minimum_starts_after_t0() -> None:
    cgm = ramp()
    assert np.isclose(window_minimum(pd.Series([cgm["time"][10]]), cgm, 30)[0], cgm["bg"][11])


def test_the_targets_and_aaps_window_minima_are_never_model_inputs() -> None:
    columns = ["t0", "lag_0", "iob", "min_30", "aaps_sel_min_30", "aaps_all_min_30", "target_30", "aaps_selected_30"]
    assert model_inputs(pd.DataFrame(columns=columns)) == ["lag_0", "iob"]


def test_operating_points_count_hits_misses_and_false_alarms() -> None:
    is_low = np.array([True, True, False, False])
    recall, precision, warnings = operating_point(is_low, np.array([True, False, True, False]))
    assert (recall, precision, warnings) == (0.5, 0.5, 2)


def test_precision_at_a_recall_takes_the_highest_scores_first() -> None:
    is_low = np.array([True, False, True, False])
    assert precision_at_recall(is_low, np.array([0.9, 0.8, 0.7, 0.1]), recall=1.0) == 2 / 3
