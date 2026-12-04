"""The query tables on disk: every column described, written whole, and SQL that can read only the tables."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from aapsml.lib.query.schema import SETTINGS, undescribed, write_query_tables
from aapsml.lib.query.sql import connect

BUILT = pd.Timestamp("2026-11-20 03:30", tz="UTC")


def test_a_column_without_a_description_is_found() -> None:
    glucose = pd.DataFrame({"time": [], "bg": [], "local_time": [], "mystery": []})
    assert undescribed({"glucose": glucose, "nowhere": pd.DataFrame()}) == ["glucose.mystery", "nowhere"]


def test_every_described_table_has_a_description() -> None:
    assert all(table.description and table.columns for table in SETTINGS.tables.values())


def test_tables_are_written_with_a_schema_and_queried_read_only(tmp_path: Path) -> None:
    glucose = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-11-19 08:00"], utc=True),
            "bg": [6.2],
            "local_time": [pd.Timestamp("2026-11-19 09:00")],
        },
    )
    write_query_tables({"glucose": glucose}, tmp_path, BUILT)
    schema = json.loads((tmp_path / "schema.json").read_text(encoding="utf-8"))
    assert schema["tables"]["glucose"]["rows"] == 1
    assert schema["tables"]["glucose"]["columns"][1] == {
        "name": "bg",
        "type": "float64",
        "description": "Glucose (mmol/L).",
    }
    assert not list(tmp_path.glob(".*.tmp"))
    connection = connect(tmp_path)
    assert connection.sql("SELECT bg FROM glucose").fetchall() == [(6.2,)]
    with pytest.raises(duckdb.PermissionException):
        connection.sql(f"SELECT * FROM read_parquet('{(tmp_path / 'glucose.parquet').as_posix()}')").fetchall()
    with pytest.raises(duckdb.Error):
        connection.execute("SET enable_external_access = true")
