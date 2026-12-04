"""When a scheduled sync is due, and when the data is stale."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from aapsml.lib.automation.sync import is_due, staleness_report
from aapsml.lib.data.tables import Tables

NOW = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)


def test_a_sync_is_due_the_first_time_and_after_the_minimum_days_only() -> None:
    assert is_due(None, NOW, 7)
    assert not is_due(NOW - timedelta(days=6, hours=23), NOW, 7)
    assert is_due(NOW - timedelta(days=7), NOW, 7)


def test_stale_data_gets_a_warning() -> None:
    fresh, old = pd.Timestamp(NOW - timedelta(hours=1)), pd.Timestamp(NOW - timedelta(hours=30))
    tables = Tables(
        cgm=pd.DataFrame({"time": [fresh]}),
        treatments=pd.DataFrame(),
        predictions=pd.DataFrame(),
        loops=pd.DataFrame({"t0": [old]}),
        basal=pd.DataFrame(),
    )
    report = staleness_report(tables, NOW)
    assert not any("WARNING: cgm" in line for line in report)
    assert any("WARNING: loops is 30 h old" in line for line in report)
