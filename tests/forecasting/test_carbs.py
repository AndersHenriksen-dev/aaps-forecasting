"""Carb episodes are grouped by how they were entered, not assumed to be meals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.forecasting.carbs import NO_CARBS, episode_context, episodes
from tests.helpers import at, treatments


def test_episodes_are_grouped_by_how_they_were_entered() -> None:
    found = episodes(
        treatments(
            [
                (at(0), 10, None),
                (at(300), 40, None),
                (at(305), None, 4.0),
                (at(600), 60, None),
                (at(610), None, 6.0),
                (at(680), 40, None),
                (at(760), 40, None),
                (at(840), 30, None),
                (at(1200), 25, None),
                (at(1250), 25, None),
            ],
        ),
    )
    assert found["category"].tolist() == ["small, unbolused", "single, bolused", "series (3+)", "other"]
    series = found.iloc[2]
    assert (series["entries"], series["total_g"], series["bolus_u"]) == (4, 170, 6.0)
    assert np.isclose(series["span_h"], 4.0)


def test_the_context_is_the_latest_episode_that_started_within_the_lookback() -> None:
    found = episodes(treatments([(at(0), 10, None), (at(300), 40, None), (at(305), None, 4.0)]))
    context = episode_context(pd.Series([at(-10), at(30), at(330), at(300 + 7 * 60)]), found)
    assert context["category"].tolist() == [NO_CARBS, "small, unbolused", "single, bolused", NO_CARBS]
    assert context["since_start"].tolist()[1:3] == ["0-1 h", "0-1 h"]
