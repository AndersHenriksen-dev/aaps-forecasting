"""The shadow controller running on the phone, checked against this project: are its inputs the same as ours?

With shadow mode on, every loop run carries the model's inputs as the phone built them (`learned_input_<name>`
columns of the loop table). This module builds the same inputs here from Nightscout and compares them, input by input,
so a difference in how the phone reads its data shows up as the inputs it affects, not as an unexplained forecast gap.

A difference can also be real: the phone builds its inputs at the moment of the loop run, while Nightscout may later
hold data the phone did not have then (a treatment uploaded after the loop ran, for example).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.tables import read_tables
from aapsml.lib.forecasting.features import features_from_tables
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from aapsml.lib.shared.config import config_for

PREFIX = "learned_input_"


class LiveSettings(BaseModel):
    """How close the phone's and this project's inputs must be to count as the same."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tolerance: float = Field(gt=0)


SETTINGS = config_for(__name__, LiveSettings)


@dataclass(frozen=True)
class InputParity:
    """Every compared input, and the inputs that differ by more than the tolerance in any loop run."""

    comparisons: pd.DataFrame
    summary: pd.DataFrame


def compare_inputs(features: pd.DataFrame, loops: pd.DataFrame) -> pd.DataFrame:
    """One row per loop run and input: the phone's value, ours, and the difference (phone minus ours)."""
    phone_columns = [c for c in loops.columns if str(c).startswith(PREFIX) and str(c) != f"{PREFIX}t0"]
    names = [str(c).removeprefix(PREFIX) for c in phone_columns if str(c).removeprefix(PREFIX) in features.columns]
    if not names:
        return pd.DataFrame(columns=["t0", "input", "phone", "ours", "difference"])
    noted = loops.dropna(subset=phone_columns, how="all")[["t0", *[f"{PREFIX}{n}" for n in names]]]
    merged = noted.merge(features[["t0", *names]], on="t0", how="inner")
    rows = []
    for name in names:
        phone = pd.to_numeric(merged[f"{PREFIX}{name}"], errors="coerce").to_numpy(dtype=float)
        ours = merged[name].to_numpy(dtype=float)
        both_missing = np.isnan(phone) & np.isnan(ours)
        rows.append(
            pd.DataFrame(
                {
                    "t0": merged["t0"],
                    "input": name,
                    "phone": phone,
                    "ours": ours,
                    "difference": np.where(both_missing, 0.0, phone - ours),
                },
            ),
        )
    return pd.concat(rows, ignore_index=True)


def summarize(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Per input that differs anywhere: in how many loop runs, and by how much at most."""
    off = comparisons[~(comparisons["difference"].abs() <= SETTINGS.tolerance)]
    return (
        off.groupby("input")
        .agg(loop_runs=("t0", "nunique"), largest=("difference", lambda d: float(d.abs().max())))
        .sort_values("largest", ascending=False)
        .reset_index()
    )


def at_phone_time(loops: pd.DataFrame) -> pd.DataFrame:
    """The loop table with each noted loop run timed when the phone built its inputs.

    AAPS stamps the uploaded loop run a moment after the inputs were built (the phone uses the run's start, which
    AAPS also uploads as `deliverAt`), so comparing at the uploaded time would show a gap of under a second in every
    input that depends on the time, such as the age of the latest reading.
    """
    column = f"{PREFIX}t0"
    if column not in loops.columns:
        return loops
    phone = pd.to_datetime(pd.to_numeric(loops[column], errors="coerce"), unit="ms", utc=True)
    return loops.assign(t0=phone.fillna(loops["t0"]))


def run_input_parity(processed_dir: Path, reports_dir: Path) -> InputParity:
    """Compare the phone's inputs with ours for every loop run that carries them, and save the comparison."""
    tables = read_tables(processed_dir)
    loops = at_phone_time(tables.loops)
    features = features_from_tables(replace(tables, loops=loops), MODELS.horizons)
    comparisons = compare_inputs(features, loops)
    parity = InputParity(comparisons, summarize(comparisons))
    reports_dir.mkdir(parents=True, exist_ok=True)
    parity.comparisons.to_csv(reports_dir / "live_input_parity.csv", index=False)
    return parity
