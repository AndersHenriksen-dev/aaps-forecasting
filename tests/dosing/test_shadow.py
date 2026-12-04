"""The shadow controller: oref's rules on the learned forecast, and when it hands back to oref."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.dosing.shadow import (
    SETTINGS,
    decide,
    fallback_reasons,
    learned_rates,
    learned_smbs,
    recent_accuracy,
    safety_threshold,
)
from aapsml.lib.forecasting.features import LAG_COLUMNS
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from tests.helpers import ramp


def forecasts(**changes: list[float]) -> pd.DataFrame:
    """Two loop runs with a flat 6 mmol/L forecast, target 6, ISF 2 and schedule 1 U/h, then `changes` applied."""
    rows = {
        "target_bg": [6.0, 6.0], "effective_isf": [2.0, 2.0], "scheduled": [1.0, 1.0], "iob": [0.0, 0.0],
        "oref_rate": [0.8, 0.8], "lag0_age_min": [3.0, 3.0], "recent_mae": [0.5, 0.5],
        "recent_n": [float(SETTINGS.min_recent_forecasts)] * 2,
        **{f"forecast_{h}": [6.0, 6.0] for h in MODELS.horizons},
        **{f"low_{h}": [6.0, 6.0] for h in SETTINGS.guard_horizons},
        **{column: [6.0, 6.0] for column in LAG_COLUMNS},
    }  # fmt: skip
    return pd.DataFrame({**rows, **changes})


CAUTIOUS_HIGH = {f"low_{h}": [9.0, 9.0] for h in SETTINGS.guard_horizons}


def test_the_safety_threshold_is_halfway_between_target_and_floor() -> None:
    assert np.allclose(safety_threshold(np.array([6.0])), (6.0 + SETTINGS.safety_floor_mmol) / 2)


def test_on_target_the_controller_keeps_the_scheduled_basal() -> None:
    rate, suspended = learned_rates(forecasts())
    assert np.allclose(rate, 1.0)
    assert not suspended.any()


def test_a_high_forecast_adds_insulin_within_the_maximum_basal() -> None:
    eventual = f"forecast_{max(MODELS.horizons)}"
    rate, _ = learned_rates(forecasts(**{eventual: [7.0, 20.0]}))
    expected = 1.0 + 0.5 * 60 / SETTINGS.decision_interval_min
    assert np.allclose(rate, [expected, SETTINGS.max_basal_u_per_h])


def test_no_basal_above_the_schedule_once_iob_is_at_the_maximum() -> None:
    eventual = f"forecast_{max(MODELS.horizons)}"
    rate, _ = learned_rates(forecasts(**{eventual: [9.0, 9.0], "iob": [0.0, SETTINGS.max_iob_u]}))
    assert rate[0] > 1.0
    assert rate[1] == 1.0


def test_a_low_percentile_forecast_below_the_threshold_suspends() -> None:
    eventual = f"forecast_{max(MODELS.horizons)}"
    guard = f"low_{SETTINGS.guard_horizons[-1]}"
    rate, suspended = learned_rates(forecasts(**{eventual: [9.0, 9.0], guard: [3.5, 6.0]}))
    assert suspended.tolist() == [True, False]
    assert rate[0] == 0.0


def test_fallback_reports_the_first_failing_check() -> None:
    first = f"forecast_{MODELS.horizons[0]}"
    reasons = fallback_reasons(forecasts(lag0_age_min=[30.0, 3.0], **{first: [30.0, 30.0]}))
    assert reasons.tolist() == ["latest reading too old", "forecast outside physiological limits"]
    assert fallback_reasons(forecasts(recent_mae=[5.0, 0.5])).tolist() == ["recent forecasts too inaccurate", ""]


def test_a_fallback_uses_orefs_rate_and_says_why() -> None:
    decided = decide(forecasts(recent_n=[0.0, float(SETTINGS.min_recent_forecasts)]))
    assert decided["controller_used"].tolist() == ["oref", "learned"]
    assert decided["chosen_rate"].tolist() == [0.8, 1.0]
    assert decided["fallback_reason"].tolist() == ["too few recent forecasts to judge", ""]


def test_recent_accuracy_only_counts_forecasts_whose_outcome_is_already_known() -> None:
    cgm = ramp(readings=200, slope=0.0, start_bg=6.0)
    t0 = cgm["time"].iloc[:100].reset_index(drop=True)
    mae, n = recent_accuracy(t0, np.full(100, 7.0), cgm)
    assert n[0] == 0
    assert np.isnan(mae[0])
    assert n[5] == 0
    assert n[6] == 1  # the first outcome becomes known 30 minutes after the first forecast
    assert n[7] == 2
    assert np.allclose(mae[n > 0], 1.0)


def test_an_smb_is_half_the_insulin_required_rounded_down_to_the_pump_step() -> None:
    eventual = f"forecast_{max(MODELS.horizons)}"
    rows = forecasts(**{eventual: [7.0, 6.0]}, **CAUTIOUS_HIGH)  # 1 mmol/L over target at ISF 2: 0.5 U required
    assert np.allclose(learned_smbs(rows), [0.25, 0.0])


def test_an_smb_is_capped_by_minutes_of_basal_and_by_max_iob() -> None:
    eventual = f"forecast_{max(MODELS.horizons)}"
    rows = forecasts(**{eventual: [20.0, 20.0], "iob": [0.0, SETTINGS.max_iob_u - 0.12]}, **CAUTIOUS_HIGH)
    smb = learned_smbs(rows)
    assert np.isclose(smb[0], 1.0 * SETTINGS.max_smb_basal_minutes / 60)
    assert np.isclose(smb[1], 0.10)


def test_no_smb_unless_the_cautious_forecasts_stay_above_target_by_the_margin() -> None:
    eventual = f"forecast_{max(MODELS.horizons)}"
    just_below = 6.0 + SETTINGS.smb_guard_margin_mmol - 0.01
    rows = forecasts(**{eventual: [12.0, 12.0], **{f"low_{h}": [just_below, 7.0] for h in SETTINGS.guard_horizons}})
    smb = learned_smbs(rows)
    assert smb[0] == 0.0
    assert smb[1] > 0
