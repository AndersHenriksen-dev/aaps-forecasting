"""Features use only what is known at the forecast moment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.forecasting.features import build_features, episode_features
from tests.helpers import at, ramp, treatments


def test_lags_and_targets_line_up_in_time() -> None:
    features = build_features(ramp(), horizons=[30])
    row = features.iloc[20]
    assert np.allclose([row["lag_0"], row["lag_5"], row["lag_60"]], [7.5, 7.4, 6.3])
    assert np.isclose(row["target_30"], 8.1)
    assert np.isnan(features.iloc[5]["lag_60"])  # not enough history yet


def test_treatments_after_t0_never_reach_the_features() -> None:
    cgm = ramp()
    t0 = cgm["time"][50]
    entered = treatments(
        [(t0 - pd.Timedelta(minutes=10), None, 1.0), (t0, None, 2.0), (t0 + pd.Timedelta(minutes=1), 100.0, 50.0)],
    )
    row = build_features(cgm, [30], entered).iloc[50]
    assert row["bolus_0_30"] == 3.0
    assert row["carbs_0_30"] == 0.0


def test_loop_origins_use_the_state_at_the_loop_and_only_earlier_readings() -> None:
    cgm = ramp()
    loop_t0 = cgm["time"][40] + pd.Timedelta(seconds=50)
    loops = pd.DataFrame(
        {
            "t0": [loop_t0],
            "iob": [1.5],
            "basal_iob": [0.2],
            "activity": [0.01],
            "cob": [0.0],
            "sensitivity_ratio": [1.0],
            "target_bg": [6.0],
            "eventual_bg": [7.2],
        },
    )
    row = build_features(cgm, [30], loops=loops).iloc[0]
    assert row["t0"] == loop_t0
    assert (row["lag_0"], row["lag_5"]) == (cgm["bg"][40], cgm["bg"][39])
    assert (row["iob"], row["aaps_eventual_bg"]) == (1.5, 7.2)


def test_episode_features_describe_the_episode_so_far_and_ignore_later_entries() -> None:
    entered = treatments(
        [
            (at(0), 60, None),
            (at(-10), None, 6.0),
            (at(60), 40, None),
            (at(120), 40, None),
            (at(500), 30, None),
        ],
    )
    found = episode_features(pd.Series([at(-30), at(30), at(119), at(130), at(420), at(501)]), entered)
    assert found.loc[0, "ep_entries"] == 0
    assert found.loc[1, ["ep_entries", "ep_grams", "ep_bolus_u"]].tolist() == [1, 60, 6.0]
    assert found.loc[2, ["ep_entries", "ep_grams"]].tolist() == [2, 100]  # the entry at 120 min is not visible at 119
    assert np.isclose(found.loc[3, "ep_hours_since_last"], 10 / 60)
    assert found.loc[4, "ep_entries"] == 0  # more than 6 hours after the episode started
    assert found.loc[5, ["ep_entries", "ep_grams", "ep_bolus_u"]].tolist() == [1, 30, 0.0]
