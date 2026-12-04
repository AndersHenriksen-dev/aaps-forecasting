"""Mirror Nightscout collections to local JSONL files, fetching only what changed since the last run.

The run can be repeated freely while AAPS is still backfilling. Raw documents are appended to
`<raw>/<collection>.jsonl`, and `<raw>/state.json` keeps the srvModified cursor per collection. Duplicates and later
revisions of a document are resolved in `aapsml.lib.data.tables`.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.nightscout import NightscoutClient
from aapsml.lib.shared.config import config_for


class DownloadSettings(BaseModel):
    """Which collections to mirror, and in how large pages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    collections: list[str]
    page_size: int = Field(gt=0, le=1000)


SETTINGS = config_for(__name__, DownloadSettings)


def read_cursors(state_path: Path) -> dict[str, int]:
    """The srvModified cursor per collection, or none on a first run."""
    if not state_path.exists():
        return {}
    return {name: int(value) for name, value in json.loads(state_path.read_text()).items()}


def mirror_collection(client: NightscoutClient, collection: str, raw_dir: Path, cursors: dict[str, int]) -> int:
    """Append new or changed documents of one collection; save the cursor after every page, so a cut run resumes."""
    state_path = raw_dir / "state.json"
    count = 0
    with open(raw_dir / f"{collection}.jsonl", "a", encoding="utf-8") as out:
        for page in client.iter_modified_since(collection, cursors.get(collection, 0), SETTINGS.page_size):
            out.writelines(json.dumps(doc, separators=(",", ":")) + "\n" for doc in page)
            out.flush()
            count += len(page)
            cursors[collection] = max(cursors.get(collection, 0), max(int(d["srvModified"]) for d in page))
            state_path.write_text(json.dumps(cursors, indent=2))
    return count


def download(client: NightscoutClient, raw_dir: Path) -> dict[str, int]:
    """Mirror every configured collection and return how many documents each one added."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cursors = read_cursors(raw_dir / "state.json")
    return {collection: mirror_collection(client, collection, raw_dir, cursors) for collection in SETTINGS.collections}
