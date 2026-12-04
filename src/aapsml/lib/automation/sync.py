"""Scheduled sync: mirror new Nightscout data, rebuild the tables, check freshness, optionally retrain.

Windows Task Scheduler starts this daily and at every logon (see scripts/). It only syncs when the last successful sync
is at least a minimum number of days old, so a run missed while the PC was off, or one that failed offline, simply
happens at the next start. Only successful syncs are recorded, and the download is incremental, so nothing is lost.

If the newest reading or loop run is old, the log says so: that usually means AAPS has stopped uploading (NSClientV3
stalled or blocked by connectivity settings), which is otherwise easy to miss for weeks.
"""

from __future__ import annotations

import traceback
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.automation.retrain import retrain
from aapsml.lib.data.download import download
from aapsml.lib.data.nightscout import client_from_env
from aapsml.lib.data.tables import Tables, rebuild_tables
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.paths import Paths


class SyncSettings(BaseModel):
    """When data counts as stale, and the names of the log and last-success files in the data folder."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stale_hours: float = Field(gt=0)
    log_file: str
    last_success_file: str


SETTINGS = config_for(__name__, SyncSettings)


def is_due(last_success: datetime | None, now: datetime, min_days: float) -> bool:
    """Whether the last successful sync is old enough to sync again."""
    return last_success is None or (now - last_success).total_seconds() / 86400 >= min_days


def staleness_report(tables: Tables, now: datetime) -> list[str]:
    """How fresh the newest reading and loop run are, with a warning for each that is stale."""
    lines = []
    for name, newest in (("cgm", tables.cgm["time"].max()), ("loops", tables.loops["t0"].max())):
        age_hours = (now - newest.to_pydatetime()).total_seconds() / 3600
        lines.append(f"{name}: newest {newest:%Y-%m-%d %H:%M} UTC ({age_hours:.1f} h old)")
        if age_hours > SETTINGS.stale_hours:
            lines.append(
                f"WARNING: {name} is {age_hours:.0f} h old. Check the AAPS NSClient tab; uploads may have stopped.",
            )
    return lines


def read_last_success(path: Path) -> datetime | None:
    """When the last sync succeeded, or None if it never has."""
    try:
        return datetime.fromisoformat(path.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def sync_and_rebuild(paths: Paths, now: datetime) -> str:
    """Download new data, rebuild the tables and report what changed and how fresh it is."""
    counts = download(client_from_env(), paths.raw)
    tables = rebuild_tables(paths.raw, paths.processed)
    return "\n".join([f"new or updated: {counts}", *staleness_report(tables, now)])


def run_scheduled_sync(paths: Paths, min_days: float, with_retrain: bool) -> str | None:
    """Sync if due, record success, optionally retrain, and append everything to the log. None when not due."""
    data_dir = paths.raw.parent
    last_success_path, log_path = data_dir / SETTINGS.last_success_file, data_dir / SETTINGS.log_file
    now = datetime.now(UTC)
    if not is_due(read_last_success(last_success_path), now, min_days):
        return None
    try:
        body = sync_and_rebuild(paths, now)
        last_success_path.write_text(now.isoformat())
        if with_retrain:
            # A failed retrain is logged but keeps the sync; the next sync retrains again.
            try:
                retrain(paths, with_sequence=True, run_time=datetime.now())
                body += "\nretrain: done, see reports/history.csv"
            except Exception:
                body += "\nretrain: FAILED\n" + traceback.format_exc()
    except Exception:
        body = "ERROR (will retry at the next scheduled start)\n" + traceback.format_exc()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"=== {datetime.now():%Y-%m-%d %H:%M}\n{body}\n")
    return body
