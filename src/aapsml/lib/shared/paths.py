"""Where the project keeps its data, reports and figures, relative to the project root."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from aapsml.lib.shared.config import config_for

PROJECT_ROOT = Path(__file__).resolve().parents[4]


class Paths(BaseModel):
    """Folders, relative to the project root."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw: Path
    processed: Path
    reports: Path
    figures: Path
    site: Path
    snapshots: Path
    query: Path


def _absolute(paths: Paths) -> Paths:
    return Paths(**{name: PROJECT_ROOT / value for name, value in paths.model_dump().items()})


PATHS = _absolute(config_for(__name__, Paths))
