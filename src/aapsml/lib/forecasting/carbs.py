"""How forecast errors develop after carb entries, without assuming carbs mean meals.

Carb entries in this data are not a clean record of meals. They also cover fat and protein (extra carbs entered in
steps over hours, because high-fat or high-protein food raises the insulin need long after eating), treat or prevent
lows, and top up. AAPS's labels don't separate these: every entry under 12 g is a "Carb Correction" and every larger
one a "Meal Bolus". So entries are grouped only by how they were entered:

- an episode is a run of carb entries closer together than the episode gap
- small, unbolused   a small total and no bolus around it
- single, bolused    one entry with a bolus nearby
- series             several entries; where stepwise fat/protein coverage shows up
- other              everything else

For every loop run in the walk-forward test weeks, the latest episode that started within the lookback sets its
category and the time since it started. Forecast errors are compared by category and time since start, with "no carbs"
as the reference. Bias = forecast - actual, so a negative bias means glucose came in higher than forecast.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.tables import read_tables
from aapsml.lib.forecasting.features import SETTINGS as FEATURES
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import to_ns


class CarbSettings(BaseModel):
    """How episodes are grouped and which forecasts are compared after them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    small_total_g: float = Field(gt=0)
    series_min_entries: int = Field(ge=2)
    hours_since_start_bins: list[float]
    horizons: list[int]
    methods: list[str]


SETTINGS = config_for(__name__, CarbSettings)
NO_CARBS = "no carbs recently"
CATEGORY_ORDER = [NO_CARBS, "small, unbolused", "single, bolused", "series (3+)", "other"]


@dataclass(frozen=True)
class CarbAnalysis:
    """The episodes, and forecast errors by episode type and by time since an episode started, per horizon."""

    episode_summary: pd.DataFrame
    by_category: dict[int, pd.DataFrame]
    by_time: dict[int, pd.DataFrame]


def episodes(treatments: pd.DataFrame) -> pd.DataFrame:
    """Carb episodes with their size, length, bolus and category."""
    carbs = treatments[treatments["carbs"] > 0].sort_values("time").reset_index(drop=True)
    carbs["episode"] = (carbs["time"].diff() > pd.Timedelta(minutes=FEATURES.episode_gap_min)).cumsum()
    found = (
        carbs.groupby("episode")
        .agg(
            start=("time", "min"),
            end=("time", "max"),
            entries=("carbs", "size"),
            total_g=("carbs", "sum"),
        )
        .reset_index(drop=True)
    )
    boluses = treatments.loc[treatments["insulin"] > 0, ["time", "insulin"]].sort_values("time")
    bolus_ns = to_ns(boluses["time"])
    units = np.concatenate([[0.0], np.cumsum(boluses["insulin"].to_numpy())])
    lead = pd.Timedelta(minutes=FEATURES.episode_bolus_lead_min)
    first = np.searchsorted(bolus_ns, to_ns(found["start"] - lead))
    last = np.searchsorted(bolus_ns, to_ns(found["end"] + lead), side="right")
    found["bolus_u"] = units[last] - units[first]
    found["category"] = np.select(
        [
            (found["total_g"] < SETTINGS.small_total_g) & (found["bolus_u"] == 0),
            (found["entries"] == 1) & (found["bolus_u"] > 0),
            found["entries"] >= SETTINGS.series_min_entries,
        ],
        ["small, unbolused", "single, bolused", "series (3+)"],
        default="other",
    )
    found["span_h"] = (found["end"] - found["start"]).dt.total_seconds() / 3600
    return found


def episode_context(t0: pd.Series, found: pd.DataFrame) -> pd.DataFrame:
    """The category of, and the hours since, the latest episode that started within the lookback before each t0."""
    query = pd.DataFrame({"t0": t0.reset_index(drop=True), "order": np.arange(len(t0))}).sort_values("t0")
    matched = pd.merge_asof(
        query,
        found[["start", "category"]].sort_values("start"),
        left_on="t0",
        right_on="start",
        direction="backward",
        tolerance=pd.Timedelta(hours=FEATURES.episode_lookback_hours),
    ).sort_values("order")
    hours = (matched["t0"] - matched["start"]).dt.total_seconds().to_numpy() / 3600
    bins = SETTINGS.hours_since_start_bins
    labels = [f"{a:g}-{b:g} h" for a, b in itertools.pairwise(bins)]
    since = pd.cut(hours, bins, right=False, labels=labels).astype(object)
    return pd.DataFrame(
        {
            "category": matched["category"].fillna(NO_CARBS).to_numpy(),
            "since_start": np.where(pd.isna(since), "-", since),
        },
    )


def error_table(forecasts: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """MAE and bias of each compared method within each group."""
    rows = []
    for key, group in forecasts.groupby(by, sort=False, dropna=False):
        row: dict[str, object] = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True)) | {
            "n": len(group),
        }
        for method in SETTINGS.methods:
            error = group[method] - group["actual"]
            row |= {f"{method} MAE": np.abs(error).mean(), f"{method} bias": error.mean()}
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_episodes(found: pd.DataFrame) -> pd.DataFrame:
    """Count and typical size of each episode type."""
    return (
        found.groupby("category")
        .agg(
            episodes=("total_g", "size"),
            median_g=("total_g", "median"),
            median_entries=("entries", "median"),
            median_span_h=("span_h", "median"),
            median_bolus_u=("bolus_u", "median"),
        )
        .reindex(CATEGORY_ORDER[1:])
        .round(2)
    )


def errors_by_context(forecasts: pd.DataFrame, found: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast errors by episode type, and by episode type and hours since the episode started."""
    with_context = pd.concat([forecasts.reset_index(drop=True), episode_context(forecasts["t0"], found)], axis=1)
    by_category = error_table(with_context, ["category"]).set_index("category").reindex(CATEGORY_ORDER).round(2)
    by_time = error_table(with_context[with_context["category"] != NO_CARBS], ["category", "since_start"])
    by_time["category"] = pd.Categorical(by_time["category"], CATEGORY_ORDER)
    by_time = by_time.sort_values(["category", "since_start"]).set_index(["category", "since_start"]).round(2)
    return by_category, by_time


def analyse_carbs(treatments: pd.DataFrame, forecasts: pd.DataFrame) -> CarbAnalysis:
    """Group the carb entries into episodes and compare forecast errors after each type, per horizon."""
    found = episodes(treatments)
    by_category, by_time = {}, {}
    for horizon in SETTINGS.horizons:
        by_category[horizon], by_time[horizon] = errors_by_context(
            forecasts[forecasts["horizon_min"] == horizon],
            found,
        )
    return CarbAnalysis(summarize_episodes(found), by_category, by_time)


def run_carb_analysis(processed_dir: Path, reports_dir: Path) -> CarbAnalysis:
    """Read the treatments and walk-forward forecasts, analyse them and save the reports."""
    forecasts = pd.read_parquet(reports_dir / "walkforward_predictions.parquet")
    analysis = analyse_carbs(read_tables(processed_dir).treatments, forecasts)
    analysis.episode_summary.to_csv(reports_dir / "carb_episodes.csv")
    for horizon in SETTINGS.horizons:
        analysis.by_category[horizon].to_csv(reports_dir / f"carb_errors_{horizon}min.csv")
        analysis.by_time[horizon].to_csv(reports_dir / f"carb_errors_by_time_{horizon}min.csv")
    return analysis
