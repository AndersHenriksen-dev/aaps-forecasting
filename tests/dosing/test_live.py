"""Live input parity: the phone's inputs against ours, input by input."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.dosing.live import at_phone_time, compare_inputs, summarize
from tests.helpers import at

FEATURES = pd.DataFrame({"t0": [at(0), at(5)], "lag_0": [6.0, 6.5], "basal_0_30": [0.25, 0.25], "cob": [np.nan, 10.0]})


def test_matching_inputs_show_no_difference() -> None:
    loops = pd.DataFrame(
        {"t0": [at(0)], "learned_input_t0": [1.0], "learned_input_lag_0": [6.0], "learned_input_cob": [np.nan]},
    )
    comparisons = compare_inputs(FEATURES, loops)
    assert set(comparisons["input"]) == {"lag_0", "cob"}
    assert comparisons["difference"].abs().max() == 0
    assert summarize(comparisons).empty


def test_a_differing_input_is_named_with_its_largest_difference() -> None:
    loops = pd.DataFrame(
        {
            "t0": [at(0), at(5)],
            "learned_input_basal_0_30": [0.25, 0.30],
            "learned_input_cob": [np.nan, 10.0],
        },
    )
    summary = summarize(compare_inputs(FEATURES, loops))
    assert summary["input"].tolist() == ["basal_0_30"]
    assert summary["loop_runs"].tolist() == [1]
    assert np.isclose(summary["largest"].iloc[0], 0.05)


def test_loop_runs_without_inputs_are_skipped() -> None:
    loops = pd.DataFrame({"t0": [at(0)], "learned_rate": [1.0]})
    assert compare_inputs(FEATURES, loops).empty


def test_noted_loop_runs_are_timed_when_the_phone_built_their_inputs() -> None:
    phone_ms = at(0).value // 1_000_000 - 600
    loops = pd.DataFrame({"t0": [at(0), at(5)], "learned_input_t0": [phone_ms, np.nan]})
    timed = at_phone_time(loops)
    assert timed["t0"].tolist() == [at(0) - pd.Timedelta(milliseconds=600), at(5)]
