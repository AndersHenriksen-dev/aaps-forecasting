"""Snapshots of what the site showed, so each settings change can be looked at with the pages it was made from.

Every build saves the data behind its pages (not the HTML) as one gzipped JSON file. Only the snapshots that matter are
kept: the last one built before each settings change, and the newest. A change from before snapshots existed gets a
reconstruction instead: the pages rebuilt from the data available just before it, with the rules as they are now. It is
saved like a snapshot, so it is built only once, and the site labels it as a reconstruction.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

Json = dict[str, object]
SCHEMA = 1  # bumped when the page data changes shape; snapshots with another schema are not shown


@dataclass(frozen=True)
class Snapshot:
    """The data behind every page of one build."""

    built: pd.Timestamp  # UTC; for a reconstruction, the start of the change it shows the site before
    reconstructed: bool
    pages: list[Json]
    facts: Json
    history: Json

    @property
    def name(self) -> str:
        """The snapshot's file name, unique per build."""
        kind = "reconstructed" if self.reconstructed else "built"
        return f"{kind}-{self.built:%Y%m%dT%H%M%S}.json.gz"


def to_json(snapshot: Snapshot) -> Json:
    """A snapshot as one JSON document."""
    return {
        "schema": SCHEMA,
        "built": snapshot.built.isoformat(),
        "reconstructed": snapshot.reconstructed,
        "pages": snapshot.pages,
        "facts": snapshot.facts,
        "history": snapshot.history,
    }


def from_json(document: Json) -> Snapshot | None:
    """A snapshot from its JSON document, or None when it was saved with another schema."""
    if document.get("schema") != SCHEMA:
        return None
    pages = document["pages"]
    facts, history = document["facts"], document["history"]
    if not (isinstance(pages, list) and isinstance(facts, dict) and isinstance(history, dict)):
        return None
    return Snapshot(pd.Timestamp(str(document["built"])), bool(document["reconstructed"]), pages, facts, history)


def pick_snapshot(snapshots: list[Snapshot], change_start: pd.Timestamp) -> Snapshot | None:
    """What the site showed just before a change: the last build before it, or else its reconstruction."""
    built = [s for s in snapshots if not s.reconstructed and s.built < change_start]
    if built:
        return max(built, key=lambda s: s.built)
    return next((s for s in snapshots if s.reconstructed and s.built == change_start), None)


def load_snapshots(folder: Path) -> list[Snapshot]:
    """Every snapshot in the folder that the current site can show."""
    found = []
    for path in sorted(folder.glob("*.json.gz")):
        snapshot = from_json(json.loads(gzip.decompress(path.read_bytes())))
        if snapshot is not None:
            found.append(snapshot)
    return found


def store_snapshots(folder: Path, kept: list[Snapshot]) -> None:
    """Write the snapshots to keep that are not saved yet, and delete every other snapshot file."""
    folder.mkdir(parents=True, exist_ok=True)
    names = {snapshot.name for snapshot in kept}
    for snapshot in kept:
        path = folder / snapshot.name
        if not path.exists():
            path.write_bytes(gzip.compress(json.dumps(to_json(snapshot)).encode("utf-8")))
    for path in folder.glob("*.json.gz"):
        if path.name not in names:
            path.unlink()
