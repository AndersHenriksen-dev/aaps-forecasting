"""Cases from the data: fasting stretches as basal tests, corrections, lows and the helpers behind them."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.data.tables import Tables
from aapsml.lib.settings.examples import corrections, fasting_stretches, low_episodes, runs, sum_between, verdict
from tests.helpers import START, at, switch

HOURS = 12
PROFILE = [switch([(0, 0.5)])]


def tables(
    bg: np.ndarray,
    delivered: float,
    boluses: tuple[tuple[float, float], ...] = (),
    carbs: tuple[tuple[float, float], ...] = (),
) -> Tables:
    """Readings every 5 minutes, a flat schedule of 0.5 U/h, and the given (minute, amount) boluses and carbs."""
    cgm = pd.DataFrame({"time": [at(5 * i) for i in range(len(bg))], "bg": bg})
    minutes = pd.date_range(START, at(HOURS * 60), freq="min")
    basal = pd.DataFrame(
        {"time": minutes, "scheduled": 0.5, "delivered": delivered, "local_minute": minutes.hour * 60 + minutes.minute},
    )
    rows = [(at(m), "Correction Bolus", u, 0.0) for m, u in boluses] + [(at(m), "Carbs", 0.0, g) for m, g in carbs]
    treatments = pd.DataFrame(
        rows or [(at(-600), "Note", 0.0, 0.0)],
        columns=["time", "event_type", "insulin", "carbs"],
    )
    loops = pd.DataFrame({"t0": cgm["time"], "cob": 0.0, "iob": 0.0, "bg": bg})
    return Tables(cgm, treatments, pd.DataFrame(), loops, basal)


def test_runs_break_at_false_values_and_at_gaps_in_readings() -> None:
    times = pd.Series([at(0), at(5), at(10), at(60), at(65), at(70)])
    found = runs(times, np.array([True, True, False, True, True, True]))
    assert found["start"].tolist() == [at(0), at(60)]
    assert found["end"].tolist() == [at(5), at(70)]


def test_sum_between_adds_the_values_inside_each_window() -> None:
    times = pd.Series([at(m) for m in range(10)])
    total = sum_between(times, np.ones(10), pd.Series([at(2), at(0)]), pd.Series([at(5), at(10)]))
    assert total.tolist() == [3.0, 10.0]


def test_verdict_labels_below_inside_and_above() -> None:
    assert verdict(np.array([-2.0, 0.0, 2.0]), -1, 1, ("low", "ok", "high")).tolist() == ["low", "ok", "high"]


def test_a_steady_fast_on_double_the_schedule_is_a_basal_test_that_says_too_low() -> None:
    found = fasting_stretches(tables(np.full(HOURS * 12, 6.0), delivered=1.0), PROFILE)
    assert len(found) == 1
    row = found.iloc[0]
    assert np.isclose(row["ratio"], 2.0)
    assert bool(row["basal_test"])
    assert row["verdict"] == "schedule too low"


def test_a_fast_that_falls_into_a_low_is_not_a_basal_test() -> None:
    found = fasting_stretches(tables(np.linspace(6.0, 3.5, HOURS * 12), delivered=0.5), PROFILE)
    assert not found["basal_test"].any()


def test_a_correction_that_lands_low_is_called_too_strong() -> None:
    bg = np.concatenate([np.full(48, 12.0), np.linspace(12.0, 3.5, 48), np.full(48, 4.5)])
    found = corrections(tables(bg, 0.5, boluses=((235, 3.0),)), PROFILE, target=5.8)
    assert len(found) == 1
    assert found.iloc[0]["verdict"] == "went low: correction too strong"


def test_a_bolus_with_carbs_nearby_is_not_a_correction() -> None:
    found = corrections(
        tables(np.full(HOURS * 12, 12.0), 0.5, boluses=((240, 3.0),), carbs=((300, 20.0),)),
        PROFILE,
        5.8,
    )
    assert found.empty


def test_a_low_after_a_bolus_without_carbs_says_so() -> None:
    bg = np.concatenate([np.full(60, 7.0), np.full(6, 3.5), np.full(78, 6.0)])
    found = low_episodes(tables(bg, 0.5, boluses=((240, 2.0),)), PROFILE)
    assert len(found) == 1
    assert found.iloc[0]["pattern"] == "after a bolus without carbs"
    assert found.iloc[0]["minutes"] == 30
