"""Read-only SQL on the query tables, with DuckDB.

The tables are loaded into an in-memory database, then DuckDB's access to files and the network is switched off and
its configuration locked, so a query can read the tables and nothing else. The tables are small (tens of MB in memory).
"""

from __future__ import annotations

from pathlib import Path

import duckdb


def connect(folder: Path, memory_limit: str = "300MB") -> duckdb.DuckDBPyConnection:
    """An in-memory database holding every table in the folder, closed to files, the network and settings changes."""
    connection = duckdb.connect(":memory:", config={"memory_limit": memory_limit, "threads": 1})
    for path in sorted(folder.glob("*.parquet")):
        connection.execute(f'CREATE TABLE "{path.stem}" AS SELECT * FROM read_parquet(?)', [path.as_posix()])
    connection.execute("SET enable_external_access = false")
    connection.execute("SET lock_configuration = true")
    return connection
