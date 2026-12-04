"""The shadow controller's models as plain JSON, and golden test vectors, for running the same controller in AAPS.

The phone cannot run scikit-learn, so each gradient-boosted model is written out as its trees: per node the feature,
the threshold, which way a missing value goes, the children and the leaf value. A tree walk over that JSON gives the
same prediction as `predict`, and `walk` here is the reference walk the phone's version is tested against.

The golden vectors are real rows with every input and the expected output at each step (forecasts, then the
controller's rate and fallback reason), so the port to Kotlin can be checked number for number. The models are trained
on all the data: these are the models that would run, not the ones that were evaluated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingRegressor

from aapsml.lib.data.basal import ProfileSwitch, profile_switches
from aapsml.lib.data.tables import Tables, read_raw, read_tables
from aapsml.lib.dosing.shadow import SETTINGS as SHADOW
from aapsml.lib.dosing.shadow import add_context, decide, fit_models, forecast_rows
from aapsml.lib.forecasting.features import SETTINGS as FEATURES
from aapsml.lib.forecasting.features import features_from_tables
from aapsml.lib.forecasting.lows import model_inputs
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import to_ns

Json = dict[str, object]


class ExportSettings(BaseModel):
    """The export format's version and how many golden rows to write."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(gt=0)
    golden_rows: int = Field(gt=0)
    raw_rows: int = Field(ge=0)
    seed: int


SETTINGS = config_for(__name__, ExportSettings)


class TreeJson(TypedDict):
    """One tree as parallel node arrays; node 0 is the root."""

    feature: list[int]
    threshold: list[float]
    missing_left: list[bool]
    left: list[int]
    right: list[int]
    leaf: list[bool]
    value: list[float]


class ModelJson(TypedDict):
    """One model: the baseline every prediction starts from, and the trees whose leaves are added to it."""

    baseline: float
    trees: list[TreeJson]


def tree_json(model: HistGradientBoostingRegressor) -> ModelJson:
    """A fitted model's baseline and trees, node arrays per tree."""
    trees: list[TreeJson] = []
    for (predictor,) in model._predictors:  # one tree per boosting round for a single-output regressor
        nodes = predictor.nodes
        trees.append(
            {
                "feature": nodes["feature_idx"].astype(int).tolist(),
                "threshold": nodes["num_threshold"].astype(float).tolist(),
                "missing_left": nodes["missing_go_to_left"].astype(bool).tolist(),
                "left": nodes["left"].astype(int).tolist(),
                "right": nodes["right"].astype(int).tolist(),
                "leaf": nodes["is_leaf"].astype(bool).tolist(),
                "value": nodes["value"].astype(float).tolist(),
            },
        )
    return {"baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def walk(model: ModelJson, x: np.ndarray) -> np.ndarray:
    """Predict from exported JSON: baseline plus each tree's leaf; a value at or below the threshold goes left."""
    out = np.full(len(x), model["baseline"])
    for tree in model["trees"]:
        for row in range(len(x)):
            node = 0
            while not tree["leaf"][node]:
                value = x[row, tree["feature"][node]]
                go_left = tree["missing_left"][node] if np.isnan(value) else value <= tree["threshold"][node]
                node = tree["left"][node] if go_left else tree["right"][node]
            out[row] += tree["value"][node]
    return out


def data_hash(features: pd.DataFrame) -> str:
    """A short fingerprint of the training rows, so a model on the phone can be traced to its data."""
    stamp = f"{len(features)}|{features['t0'].min()}|{features['t0'].max()}"
    return hashlib.sha256(stamp.encode()).hexdigest()[:16]


def model_document(models: dict[str, HistGradientBoostingRegressor], inputs: list[str], features: pd.DataFrame) -> Json:
    """Everything the phone needs to run the models, with the settings the controller uses."""
    return {
        "schema_version": SETTINGS.schema_version,
        "data_hash": data_hash(features),
        "trained_from": f"{features['t0'].min():%Y-%m-%dT%H:%M}Z",
        "trained_to": f"{features['t0'].max():%Y-%m-%dT%H:%M}Z",
        "features": inputs,
        "target": "glucose change from the latest reading (mmol/L)",
        "controller": SHADOW.model_dump(),
        "models": {name: tree_json(model) for name, model in models.items()},
    }


def epoch_ms(times: pd.Series) -> list[int]:
    """Times as milliseconds since the epoch, the unit AAPS stores them in."""
    return [int(t) for t in to_ns(times) // 1_000_000]


def raw_window(tables: Tables, t0: pd.Timestamp) -> Json:
    """The data the phone holds at a loop run, enough to rebuild that run's features.

    Readings, boluses, carbs and the basal per minute, back as far as the longest feature window reaches.
    """
    lookback = pd.Timedelta(minutes=max(end for _, end in FEATURES.windows_min) + 1)
    cgm = tables.cgm[(tables.cgm["time"] > t0 - lookback) & (tables.cgm["time"] <= t0)]
    treatments = tables.treatments[(tables.treatments["time"] > t0 - lookback) & (tables.treatments["time"] <= t0)]
    treatments = treatments[(treatments["insulin"].fillna(0) > 0) | (treatments["carbs"].fillna(0) > 0)]
    basal = tables.basal[(tables.basal["time"] > t0 - lookback) & (tables.basal["time"] <= t0)]
    at_t0 = tables.basal[tables.basal["time"] <= t0.floor("min")].tail(1)
    return {
        "t0": int(t0.value // 1_000_000),
        "local_minute": int(at_t0["local_minute"].iloc[0]),
        "cgm": [[t, float(bg)] for t, bg in zip(epoch_ms(cgm["time"]), cgm["bg"], strict=True)],
        "treatments": [
            [t, float(np.nan_to_num(u)), float(np.nan_to_num(g))]
            for t, u, g in zip(epoch_ms(treatments["time"]), treatments["insulin"], treatments["carbs"], strict=True)
        ],
        "basal": [
            [t, float(s), float(d)]
            for t, s, d in zip(epoch_ms(basal["time"]), basal["scheduled"], basal["delivered"], strict=True)
        ],
    }


def golden_vectors(
    features: pd.DataFrame,
    inputs: list[str],
    models: dict[str, HistGradientBoostingRegressor],
    tables: Tables,
    switches: list[ProfileSwitch],
) -> list[Json]:
    """Sample rows with their inputs, each model's forecast and the controller's decision.

    The controller runs over every row first, so each sampled decision sees the same recent accuracy it would live.
    """
    decided_all = decide(add_context(forecast_rows(features, inputs, models), tables, switches))
    chosen = features.reset_index(drop=True).sample(
        min(SETTINGS.golden_rows, len(features)),
        random_state=SETTINGS.seed,
    )
    positions = chosen.sort_values("t0").index
    sample = features.reset_index(drop=True).loc[positions]
    decided = decided_all.loc[positions]
    context_columns = [
        "lag0_age_min",
        "target_bg",
        "iob",
        "scheduled",
        "effective_isf",
        "oref_rate",
        "recent_mae",
        "recent_n",
    ]
    decision_columns = [
        "learned_rate",
        "learned_smb",
        "learned_suspends",
        "fallback_reason",
        "controller_used",
        "chosen_rate",
    ]
    rows: list[Json] = []
    for (_, row), (_, decision) in zip(sample.iterrows(), decided.iterrows(), strict=True):
        rows.append(
            {
                "t0": f"{row['t0']:%Y-%m-%dT%H:%M:%S}Z",
                **({"raw": raw_window(tables, row["t0"])} if len(rows) < SETTINGS.raw_rows else {}),
                "inputs": {name: none_if_nan(row[name]) for name in inputs},
                "forecasts": {name: none_if_nan(decision[name]) for name in models},
                "context": {name: none_if_nan(decision[name]) for name in context_columns},
                "decision": {name: none_if_nan(decision[name]) for name in decision_columns},
            },
        )
    return rows


def none_if_nan(value: object) -> object:
    """A JSON-safe value: NaN as null, numpy scalars as Python ones."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def export_models(raw_dir: Path, processed_dir: Path, out_dir: Path) -> list[Path]:
    """Train the deployed models on all data and write the model and golden-vector JSON files."""
    tables = read_tables(processed_dir)
    switches = profile_switches(read_raw(raw_dir, "treatments"))
    features = features_from_tables(tables, MODELS.horizons)
    inputs = model_inputs(features)
    models = fit_models(features, inputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "learned_model.json"
    golden_path = out_dir / "golden_vectors.json"
    model_path.write_text(json.dumps(model_document(models, inputs, features)), encoding="utf-8")
    golden = golden_vectors(features, inputs, models, tables, switches)
    golden_path.write_text(
        json.dumps({"schema_version": SETTINGS.schema_version, "rows": golden}, indent=1),
        encoding="utf-8",
    )
    return [model_path, golden_path]
