"""Sequences for the GRU and TCN: oldest step first, nothing from the future."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from aapsml.lib.data.basal import basal_table
from aapsml.lib.data.tables import Tables
from aapsml.lib.forecasting.sequence import (
    CHANNELS,
    OUT_STEPS,
    SETTINGS,
    GRUModel,
    TCNModel,
    build_sequences,
    build_targets,
)
from tests.helpers import START, ramp, switch, treatments

STEPS = SETTINGS.history_min // 5


def _tables(cgm: pd.DataFrame, t0: pd.Timestamp) -> Tables:
    entered = treatments([(t0 - pd.Timedelta(minutes=3), 30.0, 2.0), (t0 + pd.Timedelta(minutes=2), 80.0, 9.0)])
    entered["event_type"], entered["absolute"], entered["duration_min"] = "Bolus", np.nan, np.nan
    basal = basal_table(entered, [switch([(0, 0.6)])], START, START + pd.Timedelta(hours=20))
    loops = pd.DataFrame({"t0": [t0], "iob": [1.0], "cob": [20.0]})
    return Tables(cgm=cgm, treatments=entered, predictions=pd.DataFrame(), loops=loops, basal=basal)


def _unscaled(x: np.ndarray, channel: str) -> np.ndarray:
    scale = SETTINGS.scales.get(channel)
    values = x[..., CHANNELS.index(channel)]
    return values * scale.spread + scale.centre if scale else values


def test_sequences_are_oldest_first_and_never_see_the_future() -> None:
    cgm = ramp(240)
    t0 = cgm["time"][200] + pd.Timedelta(seconds=40)
    x = build_sequences(pd.DataFrame({"t0": [t0]}), _tables(cgm, t0))
    assert x.shape == (1, STEPS, len(CHANNELS))
    assert np.allclose(_unscaled(x, "bg")[0], cgm["bg"][201 - STEPS : 201])
    assert np.isclose(_unscaled(x, "carbs")[0].sum(), 30.0)  # the carbs entered after t0 are not visible
    assert np.isclose(_unscaled(x, "insulin")[0, -1], 2.0 + 0.6 * 5 / 60)  # the bolus plus 5 minutes of basal
    assert np.isclose(_unscaled(x, "cob")[0, -1], 20.0)


def test_targets_are_changes_from_the_latest_reading() -> None:
    cgm = ramp()
    targets = build_targets(pd.DataFrame({"t0": [cgm["time"][10]], "lag_0": [cgm["bg"][10]]}), cgm)
    assert targets.shape == (1, OUT_STEPS)
    assert np.allclose(targets[0, :3], [0.1, 0.2, 0.3])


def test_both_networks_predict_every_future_step() -> None:
    x = torch.zeros(4, STEPS, len(CHANNELS))
    assert GRUModel(len(CHANNELS))(x).shape == (4, OUT_STEPS)
    assert TCNModel(len(CHANNELS))(x).shape == (4, OUT_STEPS)


def test_the_tcn_hidden_state_at_a_step_ignores_later_steps() -> None:
    torch.manual_seed(0)
    model = TCNModel(len(CHANNELS)).eval()
    x = torch.randn(1, STEPS, len(CHANNELS))
    later_changed = x.clone()
    later_changed[:, 20:] += 5.0
    assert torch.allclose(model.hidden(x)[:, :, :20], model.hidden(later_changed)[:, :, :20])
