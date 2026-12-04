"""Query tables: meals cut into sittings, boluses timed against the first carbs, and every column described."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aapsml.lib.query.tables import assign_boluses, bolus_timing, settings_period, sittings
from tests.helpers import at


def treatments(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    """Treatments from (minute, carbs, insulin) rows."""
    return pd.DataFrame(
        {
            "time": [at(m) for m, _, _ in rows],
            "carbs": [c or np.nan for _, c, _ in rows],
            "insulin": [u or np.nan for _, _, u in rows],
            "duration_min": np.nan,
        },
    )


def test_carb_entries_close_together_are_one_sitting() -> None:
    meals = sittings(treatments([(0, 60, 0), (20, 70, 0), (200, 30, 0)]))
    assert meals["carbs_g"].tolist() == [130, 30]
    assert meals["carb_entries"].tolist() == [2, 1]


def test_a_bolus_belongs_to_the_meal_whose_window_holds_it() -> None:
    meals = sittings(treatments([(0, 60, 0), (300, 40, 0)]))
    boluses = treatments([(-30, 0, 4), (100, 0, 1), (250, 0, 2), (600, 0, 1)])
    # 250 min is past meal 1's 180-minute window, but the next meal's window opens at 300 - 60 = 240
    assert assign_boluses(meals, boluses).tolist() == [0, 0, 1, -1]


def test_bolus_timing_names_the_pattern() -> None:
    meals = sittings(treatments([(0, 120, 0), (500, 50, 0), (1000, 40, 0), (1500, 30, 0)]))
    boluses = treatments([(-20, 0, 6), (40, 0, 2), (500, 0, 3), (1030, 0, 2)])
    timing = bolus_timing(meals, boluses)
    assert timing["bolus_timing"].tolist() == ["pre-bolus + later bolus", "at the meal", "after the meal", "no bolus"]
    assert timing["prebolus_min"].tolist()[:3] == [20, 0, 0]
    assert timing["bolus_offsets_min"][0] == "-20, +40"
    assert (timing["upfront_u"][0], timing["later_u"][0]) == (6, 2)


def test_each_time_falls_in_the_settings_period_after_the_changes_before_it() -> None:
    class Change:
        def __init__(self, time: pd.Timestamp) -> None:
            self.time = time

    changes = [Change(at(100)), Change(at(200))]
    period = settings_period(pd.Series([at(50), at(100), at(150), at(250)]), changes)  # type: ignore[arg-type]
    assert period.tolist() == [0, 1, 1, 2]
