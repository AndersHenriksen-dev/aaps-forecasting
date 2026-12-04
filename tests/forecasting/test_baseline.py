"""Scoring AAPS and the naive forecasts over every loop run."""

from __future__ import annotations

import numpy as np

from aapsml.lib.data.tables import loop_tables
from aapsml.lib.forecasting.baseline import score_baseline
from aapsml.lib.forecasting.features import build_features
from tests.helpers import devicestatus, ramp, ramp_mgdl


def test_a_perfect_aaps_forecast_scores_zero_and_persistence_lags_by_the_slope() -> None:
    cgm = ramp(72)
    documents = [
        devicestatus(cgm["time"][k], {"IOB": ramp_mgdl(k, 25), "UAM": ramp_mgdl(k, 25)}) for k in range(12, 36)
    ]
    predictions, loops = loop_tables(documents)
    scores = score_baseline(build_features(cgm, [30, 60, 90, 120], loops=loops, predictions=predictions))
    assert np.isclose(scores.loc[(60, "AAPS:selected"), "MAE"], 0)
    assert np.isclose(scores.loc[(60, "linear"), "MAE"], 0)
    assert np.isclose(scores.loc[(60, "persistence"), "MAE"], 1.2)
    assert scores.xs(60, level="horizon_min")["n"].nunique() == 1
