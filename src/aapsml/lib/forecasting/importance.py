"""Which inputs the learned model relies on: permutation importance by group of inputs.

Shuffling a group's columns together (across test rows) breaks their link to the outcome while keeping their spread;
the rise in test error is what the model loses without that group. Groups rather than single columns, because the
lags, windows and AAPS-state columns carry overlapping information that single-column shuffles would understate.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.tables import read_tables
from aapsml.lib.forecasting.features import SETTINGS as FEATURES
from aapsml.lib.forecasting.features import feature_groups, features_from_tables
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from aapsml.lib.forecasting.models import chronological_split, make_gbm
from aapsml.lib.shared.config import config_for


class ImportanceSettings(BaseModel):
    """Which horizon to explain and how many shuffles to average."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    horizon: int = Field(gt=0)
    repeats: int = Field(gt=0)


SETTINGS = config_for(__name__, ImportanceSettings)
GROUPS: dict[str, Callable[[str], bool]] = {
    "CGM history": lambda c: c.startswith("lag_") and c != "lag0_age_min",
    "Recent change (deltas)": lambda c: c in ("d5", "d15", "d30"),
    "Time of day": lambda c: c.startswith("tod_"),
    "Delivered and net basal": lambda c: c.startswith(("basal_", "netbasal_")),
    "Boluses": lambda c: c.startswith("bolus_"),
    "Carbs": lambda c: c.startswith("carbs_"),
    "AAPS IOB/COB/autosens": lambda c: c in FEATURES.aaps_state,
    "Reading age": lambda c: c == "lag0_age_min",
}


def group_importance(features: pd.DataFrame) -> pd.DataFrame:
    """Rise in test MAE when each group is shuffled: mean and spread over repeats, plus the unshuffled MAE."""
    groups = feature_groups(features)
    inputs = groups.base + groups.aaps_state
    target = f"target_{SETTINGS.horizon}"
    train, test = chronological_split(features, MODELS.test_fraction, max(MODELS.horizons))
    train, test = train.dropna(subset=[target]), test.dropna(subset=[target])
    model = make_gbm().fit(train[inputs], train[target] - train["lag_0"])
    change = test[target] - test["lag_0"]
    baseline = float(np.abs(model.predict(test[inputs]) - change).mean())
    rng = np.random.default_rng(0)
    rows = []
    for name, belongs in GROUPS.items():
        columns = [c for c in inputs if belongs(c)]
        rises = []
        for _ in range(SETTINGS.repeats):
            shuffled = test[inputs].copy()
            shuffled[columns] = test[columns].to_numpy()[rng.permutation(len(test))]
            rises.append(float(np.abs(model.predict(shuffled) - change).mean()) - baseline)
        rows.append({"group": name, "rise": np.mean(rises), "sd": np.std(rises), "baseline_mae": baseline})
    return pd.DataFrame(rows).sort_values("rise").round(4)


def run_importance(processed_dir: Path, reports_dir: Path) -> pd.DataFrame:
    """Read the tables, compute the group importance and save it."""
    importance = group_importance(features_from_tables(read_tables(processed_dir), MODELS.horizons))
    reports_dir.mkdir(parents=True, exist_ok=True)
    importance.to_csv(reports_dir / "feature_importance.csv", index=False)
    return importance
