"""Weekly test folds after the first training span."""

from __future__ import annotations

import pandas as pd

from aapsml.lib.forecasting.walkforward import make_folds


def test_folds_are_weekly_and_a_short_leftover_joins_the_last_one() -> None:
    t0 = pd.Series(pd.date_range("2026-09-01", "2026-10-14 06:00", freq="5min", tz="UTC"))
    folds = make_folds(t0)
    assert folds[0].start == pd.Timestamp("2026-09-22", tz="UTC")
    assert all(f.stop - f.start == pd.Timedelta(days=7) for f in folds[:-1])
    assert len(folds) == 3
    assert folds[-1].stop > t0.max()
