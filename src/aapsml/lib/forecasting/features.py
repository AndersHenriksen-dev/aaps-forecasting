"""Features for glucose forecasting, built only from what is known at the forecast moment.

Each forecast origin t0 is an AAPS loop run when loops are available, otherwise a CGM reading. Anchoring at loop runs
means the models and AAPS forecast from the same moment and are scored on the same targets.

- CGM history: the latest reading at or before t0 (`lag_0`) and the readings 5, 10, ... minutes before it, plus deltas
- time of day as sin/cos, in phone-local time
- insulin: bolus units and delivered basal units in past windows, and net basal (delivered minus scheduled)
- carbs: grams in past windows
- carb episode so far (prefix "ep_", only with episodes=True): an opt-in ablation that did not improve any model
- AAPS state: IOB, basal IOB, insulin activity, COB, autosens ratio and target as AAPS computed them at t0
- AAPS forecast (prefix "aaps_"): oref's selected curve at each horizon and eventualBG, kept apart so a model can be
  trained with or without them

Targets are the CGM reading nearest t0 + h, the same targets AAPS is scored on. All glucose is in mmol/L.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.tables import Tables
from aapsml.lib.forecasting.oref import selected_forecast_wide
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import NS_PER_MINUTE, match_asof, to_ns, values_at, window_sums


class FeatureSettings(BaseModel):
    """How far back the features look and how readings are matched in time."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lags: int = Field(ge=4)
    cadence_min: int = Field(gt=0)
    match_tolerance_min: float = Field(gt=0)
    max_reading_age_min: float = Field(gt=0)
    windows_min: list[tuple[int, int]]
    aaps_state: list[str]
    episode_gap_min: float = Field(gt=0)
    episode_lookback_hours: float = Field(gt=0)
    episode_bolus_lead_min: float = Field(ge=0)


SETTINGS = config_for(__name__, FeatureSettings)
TOLERANCE = pd.Timedelta(minutes=SETTINGS.match_tolerance_min)
LAG_COLUMNS = [f"lag_{SETTINGS.cadence_min * k}" for k in range(SETTINGS.lags)]
EPISODE_COLUMNS = ["ep_entries", "ep_grams", "ep_bolus_u", "ep_hours_since_start", "ep_hours_since_last"]


@dataclass(frozen=True)
class FeatureGroups:
    """Column names by what they describe, so models can be trained on chosen subsets."""

    cgm_only: list[str]
    base: list[str]
    aaps_state: list[str]
    aaps_forecast: list[str]


def cgm_history(t0: pd.Series, cgm: pd.DataFrame) -> pd.DataFrame:
    """The latest reading at t0, its age, and the readings at fixed steps before it."""
    readings = cgm.rename(columns={"time": "reading_time"})
    latest = match_asof(
        t0,
        readings,
        "reading_time",
        ["bg"],
        "backward",
        pd.Timedelta(minutes=SETTINGS.max_reading_age_min),
    )
    history = pd.DataFrame(
        {
            "lag_0": latest["bg"].to_numpy(dtype=float),
            "lag0_age_min": ((t0.reset_index(drop=True) - latest["reading_time"]).dt.total_seconds() / 60).to_numpy(),
        },
    )
    for k in range(1, SETTINGS.lags):
        step = SETTINGS.cadence_min * k
        history[f"lag_{step}"] = values_at(latest["reading_time"] - pd.Timedelta(minutes=step), cgm, TOLERANCE)
    history["d5"] = history["lag_0"] - history["lag_5"]
    history["d15"] = history["lag_0"] - history["lag_15"]
    history["d30"] = history["lag_0"] - history["lag_30"]
    return history


def time_of_day(t0: pd.Series, basal: pd.DataFrame | None) -> pd.DataFrame:
    """Local time of day as a point on a circle, so 23:55 and 00:05 are close."""
    if basal is not None and len(basal):
        local = match_asof(t0.dt.floor("min"), basal, "time", ["local_minute"], "backward", pd.Timedelta(minutes=1))
        minute = local["local_minute"].to_numpy(dtype=float)
    else:
        minute = (t0.dt.hour * 60 + t0.dt.minute).to_numpy(dtype=float)
    return pd.DataFrame({"tod_sin": np.sin(2 * np.pi * minute / 1440), "tod_cos": np.cos(2 * np.pi * minute / 1440)})


def insulin_and_carbs(t0: pd.Series, treatments: pd.DataFrame | None, basal: pd.DataFrame | None) -> pd.DataFrame:
    """Bolus, carb, delivered basal and net basal totals in past windows."""
    sums: dict[str, np.ndarray] = {}
    windows = SETTINGS.windows_min
    if treatments is not None and len(treatments):
        sums |= window_sums(t0, treatments["time"], treatments["insulin"].to_numpy(), windows, "bolus")
        sums |= window_sums(t0, treatments["time"], treatments["carbs"].to_numpy(), windows, "carbs")
    if basal is not None and len(basal):
        per_minute = basal["delivered"].to_numpy() / 60  # a U/h rate delivers rate/60 units in one minute
        net_per_minute = (basal["delivered"] - basal["scheduled"]).to_numpy() / 60
        sums |= window_sums(t0, basal["time"], per_minute, windows, "basal")
        sums |= window_sums(t0, basal["time"], net_per_minute, windows, "netbasal")
    return pd.DataFrame(sums, index=range(len(t0)))


def episode_features(t0: pd.Series, treatments: pd.DataFrame) -> pd.DataFrame:
    """The carb episode so far at each t0, from entries at or before t0 only.

    Episode membership is causal: whether an entry starts a new episode depends only on its gap to the previous
    entry, which is known when it is entered.
    """
    ns_per_hour = 60 * NS_PER_MINUTE
    carbs = treatments.loc[treatments["carbs"] > 0, ["time", "carbs"]].sort_values("time")
    out = pd.DataFrame(0.0, index=range(len(t0)), columns=EPISODE_COLUMNS)
    out[["ep_hours_since_start", "ep_hours_since_last"]] = np.nan
    if carbs.empty:
        return out
    carb_ns = to_ns(carbs["time"])
    starts_episode = np.concatenate([[True], np.diff(carb_ns) > SETTINGS.episode_gap_min * NS_PER_MINUTE])
    episode = np.cumsum(starts_episode) - 1
    first_of_episode = np.flatnonzero(starts_episode)
    grams = np.concatenate([[0.0], np.cumsum(carbs["carbs"].to_numpy(dtype=float))])
    boluses = treatments.loc[treatments["insulin"] > 0, ["time", "insulin"]].sort_values("time")
    bolus_ns = to_ns(boluses["time"])
    units = np.concatenate([[0.0], np.cumsum(boluses["insulin"].to_numpy(dtype=float))])

    t_ns = to_ns(t0.reset_index(drop=True))
    last = np.searchsorted(carb_ns, t_ns, side="right") - 1  # latest entry at or before t0
    first = np.where(last >= 0, first_of_episode[episode[np.maximum(last, 0)]], 0)
    start_ns = carb_ns[first]
    current = (last >= 0) & (t_ns - start_ns <= SETTINGS.episode_lookback_hours * ns_per_hour)
    bolus_first = np.searchsorted(bolus_ns, start_ns - SETTINGS.episode_bolus_lead_min * NS_PER_MINUTE, side="left")
    bolus_last = np.searchsorted(bolus_ns, t_ns, side="right")

    out.loc[current, "ep_entries"] = (last - first + 1)[current]
    out.loc[current, "ep_grams"] = (grams[last + 1] - grams[first])[current]
    out.loc[current, "ep_bolus_u"] = (units[bolus_last] - units[bolus_first])[current]
    out.loc[current, "ep_hours_since_start"] = ((t_ns - start_ns) / ns_per_hour)[current]
    out.loc[current, "ep_hours_since_last"] = ((t_ns - carb_ns[np.maximum(last, 0)]) / ns_per_hour)[current]
    return out


def aaps_state(t0: pd.Series, loops: pd.DataFrame) -> pd.DataFrame:
    """AAPS's own state at each loop run, and its eventual BG."""
    state = match_asof(t0, loops, "t0", [*SETTINGS.aaps_state, "eventual_bg"], "backward", pd.Timedelta(seconds=1))
    columns = {name: state[name].to_numpy(dtype=float) for name in SETTINGS.aaps_state}
    return pd.DataFrame(columns | {"aaps_eventual_bg": state["eventual_bg"].to_numpy(dtype=float)})


def targets(t0: pd.Series, cgm: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """The CGM reading nearest t0 + h for each horizon."""
    return pd.DataFrame({f"target_{h}": values_at(t0 + pd.Timedelta(minutes=h), cgm, TOLERANCE) for h in horizons})


def build_features(
    cgm: pd.DataFrame,
    horizons: list[int],
    treatments: pd.DataFrame | None = None,
    basal: pd.DataFrame | None = None,
    loops: pd.DataFrame | None = None,
    predictions: pd.DataFrame | None = None,
    episodes: bool = False,
) -> pd.DataFrame:
    """One row per forecast origin with every feature and target. Missing tables leave their features out."""
    cgm = cgm.sort_values("time").reset_index(drop=True)
    origins = loops["t0"] if loops is not None and len(loops) else cgm["time"]
    t0 = origins.sort_values().reset_index(drop=True)
    parts = [
        pd.DataFrame({"t0": t0}),
        cgm_history(t0, cgm),
        time_of_day(t0, basal),
        insulin_and_carbs(t0, treatments, basal),
    ]
    if episodes and treatments is not None and len(treatments):
        parts.append(episode_features(t0, treatments))
    if loops is not None and len(loops):
        parts.append(aaps_state(t0, loops))
    features = pd.concat(parts, axis=1)
    if loops is not None and len(loops) and predictions is not None and len(predictions):
        features = features.merge(selected_forecast_wide(predictions, loops, horizons), on="t0", how="left")
    return pd.concat([features, targets(t0, cgm, horizons)], axis=1)


def features_from_tables(tables: Tables, horizons: list[int], episodes: bool = False) -> pd.DataFrame:
    """Features and targets from every table, keeping only origins with a complete CGM history."""
    features = build_features(
        tables.cgm,
        horizons,
        tables.treatments,
        tables.basal,
        tables.loops,
        tables.predictions,
        episodes,
    )
    return features.dropna(subset=LAG_COLUMNS).reset_index(drop=True)


def feature_groups(features: pd.DataFrame) -> FeatureGroups:
    """Split the feature columns into CGM-only, base (no AAPS), AAPS state and AAPS forecast."""
    columns = [c for c in features.columns if c != "t0" and not c.startswith("target_")]
    forecast = [c for c in columns if c.startswith("aaps_")]
    state = [c for c in columns if c in SETTINGS.aaps_state]
    base = [c for c in columns if c not in forecast and c not in state]
    cgm_only = [c for c in base if c.startswith(("lag_", "d", "tod_")) and c != "lag0_age_min"]
    return FeatureGroups(cgm_only=cgm_only, base=base, aaps_state=state, aaps_forecast=forecast)
