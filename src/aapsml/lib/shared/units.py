"""Glucose units and the clinical thresholds every analysis shares.

Nightscout and oref store mg/dL; this project works in mmol/L. The conversion happens once, in
`aapsml.lib.data.tables`, so every table, feature, metric and report downstream is in mmol/L.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.shared.config import config_for


class Units(BaseModel):
    """Conversion factor and glucose thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mgdl_per_mmol: float = Field(gt=0)
    low: float = Field(gt=0)
    high: float = Field(gt=0)


UNITS = config_for(__name__, Units)
LOW = UNITS.low
HIGH = UNITS.high


def to_mmol(mgdl: float) -> float:
    """Convert a glucose value from mg/dL to mmol/L."""
    return mgdl / UNITS.mgdl_per_mmol
