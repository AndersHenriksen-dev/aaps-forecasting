"""Sequence models (GRU and TCN) on the raw 5-minute series, against gradient boosting and AAPS.

Each forecast origin (an AAPS loop run) gets the last few hours as a sequence of 5-minute steps, oldest first:
glucose (forward-filled over gaps, with a flag where it was missing), insulin delivered, net basal, carbs, AAPS's IOB
and COB, and local time of day. Glucose channels are anchored at the latest reading at or before t0, like the lags in
aapsml.lib.forecasting.features; the others end at t0 itself, so a bolus or a loop run between the reading and t0 is
included, as the gradient-boosting features include it.

The networks predict the change from the latest reading at every step out to the longest horizon. Missing targets are
masked out of the loss. They train on the same chronological split as aapsml.lib.forecasting.models, with the end of
the training period as the validation set for early stopping, are averaged over several seeds, and are scored on
exactly the test pairs of the gradient-boosting comparison.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn

from aapsml.lib.data.tables import Tables, read_tables
from aapsml.lib.forecasting.features import SETTINGS as FEATURES
from aapsml.lib.forecasting.features import TOLERANCE, features_from_tables
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from aapsml.lib.forecasting.models import chronological_split, score_forecast
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import NS_PER_MINUTE, match_asof, to_ns, values_at


class Scale(BaseModel):
    """Centre and spread used to normalise one channel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    centre: float
    spread: float = Field(gt=0)


class TrainingSettings(BaseModel):
    """Optimiser and early-stopping settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    epochs: int = Field(gt=0)
    seeds: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    batch_size: int = Field(gt=0)
    patience_epochs: int = Field(gt=0)
    validation_fraction: float = Field(gt=0, lt=1)


class SequenceSettings(BaseModel):
    """Inputs, network sizes and training for the sequence models."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    history_min: int = Field(gt=0)
    max_state_age_min: float = Field(gt=0)
    scales: dict[str, Scale]
    target_scale: float = Field(gt=0)
    gru_hidden: int = Field(gt=0)
    gru_layers: int = Field(gt=0)
    tcn_channels: int = Field(gt=0)
    tcn_kernel: int = Field(gt=1)
    tcn_dilations: list[int]
    dropout: float = Field(ge=0, lt=1)
    training: TrainingSettings


SETTINGS = config_for(__name__, SequenceSettings)
CHANNELS = ["bg", "bg_missing", "insulin", "net_basal", "carbs", "iob", "cob", "tod_sin", "tod_cos"]
STEP = FEATURES.cadence_min
OUT_STEPS = max(MODELS.horizons) // STEP


@dataclass(frozen=True)
class SequenceComparison:
    """Scores per horizon and method, and the merged test forecasts."""

    scores: pd.DataFrame
    forecasts: pd.DataFrame


def bin_sums(edges_ns: np.ndarray, event_ns: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Sum of values in (edge[j], edge[j + 1]] for each row of an edge matrix."""
    order = np.argsort(event_ns)
    cumulative = np.concatenate([[0.0], np.cumsum(np.nan_to_num(values[order].astype(float)))])
    return np.diff(cumulative[np.searchsorted(event_ns[order], edges_ns, side="right")], axis=1)


def glucose_channels(
    anchor: pd.Series,
    cgm: pd.DataFrame,
    offsets: list[pd.Timedelta],
) -> tuple[np.ndarray, np.ndarray]:
    """Glucose at each step before the latest reading, forward-filled, and where it was missing."""
    glucose = np.column_stack([values_at(anchor - offset, cgm, TOLERANCE) for offset in offsets])
    missing = ~np.isfinite(glucose)
    return pd.DataFrame(glucose).ffill(axis=1).bfill(axis=1).to_numpy(), missing


def treatment_channels(t0: pd.Series, tables: Tables, offsets: list[pd.Timedelta]) -> dict[str, np.ndarray]:
    """Insulin, net basal and carbs in the 5 minutes ending at each step."""
    step_ns = np.column_stack([to_ns(t0 - offset) for offset in offsets])
    edges = np.concatenate([step_ns[:, :1] - STEP * NS_PER_MINUTE, step_ns], axis=1)
    treatment_ns, basal_ns = to_ns(tables.treatments["time"]), to_ns(tables.basal["time"])
    delivered = tables.basal["delivered"].to_numpy() / 60  # a U/h rate delivers rate/60 units in one minute
    net = (tables.basal["delivered"] - tables.basal["scheduled"]).to_numpy() / 60
    return {
        "insulin": bin_sums(edges, treatment_ns, tables.treatments["insulin"].to_numpy())
        + bin_sums(edges, basal_ns, delivered),
        "net_basal": bin_sums(edges, basal_ns, net),
        "carbs": bin_sums(edges, treatment_ns, tables.treatments["carbs"].to_numpy()),
    }


def state_channels(t0: pd.Series, tables: Tables, offsets: list[pd.Timedelta]) -> dict[str, np.ndarray]:
    """AAPS's IOB and COB and the local time of day at each step."""
    channels: dict[str, list[np.ndarray]] = {name: [] for name in ("iob", "cob", "tod_sin", "tod_cos")}
    state_age = pd.Timedelta(minutes=SETTINGS.max_state_age_min)
    for offset in offsets:
        state = match_asof(t0 - offset, tables.loops[["t0", "iob", "cob"]], "t0", ["iob", "cob"], "backward", state_age)
        local = match_asof(
            (t0 - offset).dt.floor("min"),
            tables.basal,
            "time",
            ["local_minute"],
            "backward",
            pd.Timedelta(minutes=1),
        )
        minute = local["local_minute"].fillna(0).to_numpy(dtype=float)
        channels["iob"].append(state["iob"].fillna(0).to_numpy())
        channels["cob"].append(state["cob"].fillna(0).to_numpy())
        channels["tod_sin"].append(np.sin(2 * np.pi * minute / 1440))
        channels["tod_cos"].append(np.cos(2 * np.pi * minute / 1440))
    return {name: np.column_stack(columns) for name, columns in channels.items()}


def build_sequences(origins: pd.DataFrame, tables: Tables) -> np.ndarray:
    """Normalised input sequences, shape (origins, steps, channels), oldest step first."""
    steps = SETTINGS.history_min // STEP
    offsets = [pd.Timedelta(minutes=STEP * k) for k in range(steps - 1, -1, -1)]
    t0 = origins["t0"].reset_index(drop=True)
    readings = tables.cgm.rename(columns={"time": "reading_time"})
    anchor = match_asof(
        t0,
        readings,
        "reading_time",
        ["bg"],
        "backward",
        pd.Timedelta(minutes=FEATURES.max_reading_age_min),
    )["reading_time"]
    glucose, missing = glucose_channels(anchor, tables.cgm, offsets)
    channels = {"bg": glucose, "bg_missing": missing.astype(float)}
    channels |= treatment_channels(t0, tables, offsets) | state_channels(t0, tables, offsets)
    for name, scale in SETTINGS.scales.items():
        channels[name] = (channels[name] - scale.centre) / scale.spread
    return np.stack([channels[name] for name in CHANNELS], axis=-1).astype(np.float32)


def build_targets(origins: pd.DataFrame, cgm: pd.DataFrame) -> np.ndarray:
    """Change from the latest reading at every step out to the longest horizon; NaN where there is no reading."""
    future = np.column_stack(
        [values_at(origins["t0"] + pd.Timedelta(minutes=STEP * k), cgm, TOLERANCE) for k in range(1, OUT_STEPS + 1)],
    )
    change: np.ndarray = future - origins["lag_0"].to_numpy()[:, None]
    return change


class GRUModel(nn.Module):
    """A GRU over the sequence; its last hidden state predicts every future step."""

    def __init__(self, channels: int) -> None:
        """Build the layers from the configured sizes."""
        super().__init__()
        hidden = SETTINGS.gru_hidden
        self.gru = nn.GRU(channels, hidden, num_layers=SETTINGS.gru_layers, batch_first=True, dropout=SETTINGS.dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, OUT_STEPS))

    def forward(self, x: Tensor) -> Tensor:
        """Predict the scaled change at every future step."""
        out, _ = self.gru(x)
        prediction: Tensor = self.head(out[:, -1])
        return prediction


class TCNModel(nn.Module):
    """Causal dilated 1-D convolutions with residual connections; the last step predicts every future step."""

    def __init__(self, channels: int) -> None:
        """Build the layers from the configured sizes."""
        super().__init__()
        width, kernel = SETTINGS.tcn_channels, SETTINGS.tcn_kernel
        self.inp = nn.Conv1d(channels, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.ConstantPad1d(((kernel - 1) * dilation, 0), 0.0),
                nn.Conv1d(width, width, kernel, dilation=dilation),
                nn.ReLU(),
                nn.Dropout(SETTINGS.dropout),
            )
            for dilation in SETTINGS.tcn_dilations
        )
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, OUT_STEPS))

    def hidden(self, x: Tensor) -> Tensor:
        """Hidden state at every step, shape (batch, width, steps)."""
        h: Tensor = self.inp(x.transpose(1, 2))
        for block in self.blocks:
            h = h + block(h)
        return h

    def forward(self, x: Tensor) -> Tensor:
        """Predict the scaled change at every future step."""
        prediction: Tensor = self.head(self.hidden(x)[:, :, -1])
        return prediction


def masked_mse(prediction: Tensor, target: Tensor) -> Tensor:
    """Mean squared error over the targets that exist."""
    present = torch.isfinite(target)
    return ((prediction - torch.nan_to_num(target)) ** 2 * present).sum() / present.sum()


def train_network(
    model: nn.Module,
    train: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    seed: int,
) -> tuple[nn.Module, float]:
    """Train with early stopping on the validation loss; return the best model and its loss in scaled units."""
    settings = SETTINGS.training
    torch.manual_seed(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=4)
    x_train, y_train = torch.tensor(train[0]), torch.tensor(train[1] / SETTINGS.target_scale, dtype=torch.float32)
    x_val, y_val = torch.tensor(validation[0]), torch.tensor(validation[1] / SETTINGS.target_scale, dtype=torch.float32)
    best_loss, best_state, epochs_without_gain = np.inf, copy.deepcopy(model.state_dict()), 0
    for _ in range(settings.epochs):
        model.train()
        for batch in torch.randperm(len(x_train)).split(settings.batch_size):
            optimiser.zero_grad()
            masked_mse(model(x_train[batch]), y_train[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        model.eval()
        with torch.no_grad():
            loss = masked_mse(model(x_val), y_val).item()
        scheduler.step(loss)
        if loss < best_loss - 1e-5:
            best_loss, best_state, epochs_without_gain = loss, copy.deepcopy(model.state_dict()), 0
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= settings.patience_epochs:
                break
    model.load_state_dict(best_state)
    return model, float(best_loss)


def predict_change(model: nn.Module, x: np.ndarray) -> np.ndarray:
    """Predicted change in mmol/L at every future step."""
    model.eval()
    with torch.no_grad():
        prediction: np.ndarray = model(torch.tensor(x)).numpy() * SETTINGS.target_scale
    return prediction


def ensemble_forecasts(x: np.ndarray, y: np.ndarray, parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each architecture's seed-averaged predicted change for the test rows."""
    networks: dict[str, type[nn.Module]] = {"gru": GRUModel, "tcn": TCNModel}
    forecasts = {}
    for name, network in networks.items():
        runs = []
        for seed in range(SETTINGS.training.seeds):
            torch.manual_seed(seed)
            model, _ = train_network(
                network(len(CHANNELS)),
                (x[parts["fit"]], y[parts["fit"]]),
                (x[parts["validation"]], y[parts["validation"]]),
                seed,
            )
            runs.append(predict_change(model, x[parts["test"]]))
        forecasts[name] = np.mean(runs, axis=0)
    return forecasts


def score_against_reference(
    test: pd.DataFrame,
    changes: dict[str, np.ndarray],
    reference: pd.DataFrame,
) -> SequenceComparison:
    """Score the sequence models on exactly the test pairs of the gradient-boosting comparison."""
    rows, merged = [], []
    for horizon in MODELS.horizons:
        step = horizon // STEP - 1
        mine = pd.DataFrame(
            {"t0": test["t0"].to_numpy()} | {n: test["lag_0"].to_numpy() + c[:, step] for n, c in changes.items()},
        )
        paired = reference[reference["horizon_min"] == horizon].merge(mine, on="t0", how="inner")
        merged.append(paired)
        actual = paired["actual"].to_numpy()
        rows += [
            {"horizon_min": horizon, "method": m} | score_forecast(paired[m].to_numpy(), actual)
            for m in ("persistence", "AAPS:selected", "gbm_full", *changes)
        ]
    return SequenceComparison(
        pd.DataFrame(rows).set_index(["horizon_min", "method"]).round(2),
        pd.concat(merged, ignore_index=True),
    )


def compare_sequence_models(features: pd.DataFrame, tables: Tables, reference: pd.DataFrame) -> SequenceComparison:
    """Build sequences, train the GRU and TCN ensembles and score them beside the reference forecasts."""
    x, y = build_sequences(features, tables), build_targets(features, tables.cgm)
    train, test = chronological_split(features, MODELS.test_fraction, max(MODELS.horizons))
    fit, validation = chronological_split(train, SETTINGS.training.validation_fraction, max(MODELS.horizons))
    parts = {
        name: features.index.get_indexer(part.index)
        for name, part in (("fit", fit), ("validation", validation), ("test", test))
    }
    return score_against_reference(features.iloc[parts["test"]], ensemble_forecasts(x, y, parts), reference)


def run_sequence_comparison(processed_dir: Path, reports_dir: Path) -> SequenceComparison:
    """Read the tables and the gradient-boosting test forecasts, compare the sequence models and save the reports."""
    tables = read_tables(processed_dir)
    reference = pd.read_parquet(reports_dir / "test_predictions.parquet")
    comparison = compare_sequence_models(features_from_tables(tables, MODELS.horizons), tables, reference)
    comparison.scores.to_csv(reports_dir / "sequence_comparison.csv")
    comparison.forecasts.to_parquet(reports_dir / "sequence_test_predictions.parquet", index=False)
    return comparison
