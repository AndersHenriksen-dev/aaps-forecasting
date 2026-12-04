"""The split, the naive forecasts and the scores every comparison uses."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.forecasting.features import build_features
from aapsml.lib.forecasting.models import chronological_split, naive_forecasts, score_forecast
from tests.helpers import ramp


def test_the_split_leaves_a_gap_of_the_longest_horizon() -> None:
    features = build_features(ramp(400), [60])
    train, test = chronological_split(features, 0.25, gap_min=60)
    assert test["t0"].min() - train["t0"].max() >= pd.Timedelta(minutes=60)


def test_on_a_straight_ramp_the_trend_is_exact_and_persistence_lags() -> None:
    features = build_features(ramp(slope=0.1), [30]).dropna()
    forecasts = naive_forecasts(features, 30)
    assert np.allclose(forecasts["linear"], features["target_30"])
    assert np.allclose(features["target_30"] - forecasts["persistence"], 0.6)


def test_scores_split_out_errors_where_the_outcome_was_low_or_high() -> None:
    scores = score_forecast(np.array([4.0, 6.0, 12.0]), np.array([3.0, 6.0, 11.0]))
    assert (scores["MAE"], scores["MAE_<3.9"], scores["MAE_>10.0"]) == (2 / 3, 1.0, 1.0)
