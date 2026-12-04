"""The query tables on disk: parquet files and a schema.json that says what every table and column means.

The descriptions come from `config/query/schema.yaml`; the schema also gives each column's type, each table's row count
and time span, and when the tables were built. Files are written next to each other and swapped in one by one, so a
reader never sees a half-written table.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from aapsml.lib.data.basal import profile_switches
from aapsml.lib.data.tables import read_raw, read_tables
from aapsml.lib.query.tables import query_tables
from aapsml.lib.settings.history import setting_changes
from aapsml.lib.settings.preferences import preference_changes
from aapsml.lib.shared.config import config_for

Json = dict[str, object]


class TableSchema(BaseModel):
    """What one table holds and what each column means."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str
    columns: dict[str, str]


class QuerySchema(BaseModel):
    """Every query table's description."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tables: dict[str, TableSchema]


SETTINGS = config_for(__name__, QuerySchema)


def undescribed(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Tables and columns that have no description, as 'table' or 'table.column'."""
    missing = []
    for name, table in tables.items():
        described = SETTINGS.tables.get(name)
        if described is None:
            missing.append(name)
            continue
        missing += [f"{name}.{column}" for column in table.columns if column not in described.columns]
    return missing


def time_span(table: pd.DataFrame) -> list[str] | None:
    """The first and last value of a table's time column, when it has one."""
    column = "time" if "time" in table else "day" if "day" in table else None
    if column is None or table.empty:
        return None
    return [str(table[column].min()), str(table[column].max())]


def schema_json(tables: dict[str, pd.DataFrame], built: pd.Timestamp) -> Json:
    """Every table with its description, row count, time span and columns (name, type, meaning)."""
    return {
        "built": built.isoformat(),
        "units": "glucose mmol/L, insulin U, carbs g; time columns UTC, local_* columns the phone's local time",
        "tables": {
            name: {
                "description": SETTINGS.tables[name].description,
                "rows": len(table),
                "time_span": time_span(table),
                "columns": [
                    {
                        "name": column,
                        "type": str(table[column].dtype),
                        "description": SETTINGS.tables[name].columns[column],
                    }
                    for column in table.columns
                ],
            }
            for name, table in tables.items()
        },
    }


def write_query_tables(tables: dict[str, pd.DataFrame], folder: Path, built: pd.Timestamp) -> list[Path]:
    """Write each table as parquet and the schema, each through a temporary file swapped in at the end."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in tables.items():
        path = folder / f"{name}.parquet"
        temporary = folder / f".{name}.parquet.tmp"
        table.to_parquet(temporary, index=False)
        os.replace(temporary, path)
        written.append(path)
    schema = folder / "schema.json"
    temporary = folder / ".schema.json.tmp"
    temporary.write_text(json.dumps(schema_json(tables, built), indent=1), encoding="utf-8")
    os.replace(temporary, schema)
    return [*written, schema]


def run_query_tables(raw_dir: Path, processed_dir: Path, out_dir: Path) -> list[Path]:
    """Build the query tables from the processed data and write them with their schema."""
    tables = read_tables(processed_dir, skip=frozenset({"predictions"}))
    switches = profile_switches(read_raw(raw_dir, "treatments"))
    changes = setting_changes(switches, preference_changes(read_raw(raw_dir, "devicestatus"), tables.loops))
    found = query_tables(tables, switches, changes)
    missing = undescribed(found)
    if missing:
        raise SystemExit(f"Describe these in config/query/schema.yaml first: {', '.join(missing)}")
    return write_query_tables(found, out_dir, pd.Timestamp.now(tz="UTC"))
