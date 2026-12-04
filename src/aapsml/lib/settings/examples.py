"""Real cases from the data that show each setting at work: fasting stretches, meals, corrections and lows.

Each function returns one row per case with the numbers a clinical test looks at, so a recommendation can point at the
cases that decided it and the site can draw them:

- Fasting stretches are the closed-loop version of a basal test. With the loop running, glucose stays flat because AAPS
  changes the temp basal, so the test reads the delivered basal against the schedule instead of the glucose drift.
- Meals are the carb-ratio test: glucose should be back near where it started once the meal's insulin has acted.
- Corrections are the ISF test: a bolus given for a high, with no carbs around it, should bring glucose to target
  without a low.
- Lows record what came before them, so the pattern (after a meal, a correction or AAPS's own extra basal) is visible.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.basal import ProfileSwitch, isf_at, local_times
from aapsml.lib.data.tables import Tables
from aapsml.lib.settings.proposals import clean_meals, fasting_mask, meal_insulin
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import to_ns, values_at
from aapsml.lib.shared.units import LOW


class ExampleSettings(BaseModel):
    """How long a stretch or window is, and how far glucose may move before a case counts against a setting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_fasting_hours: float = Field(gt=0)
    basal_test_hours: float = Field(gt=0)
    basal_test_start_range: tuple[float, float]
    max_reading_gap_min: float = Field(gt=0)
    basal_ratio_tolerance: float = Field(gt=0, lt=1)
    return_tolerance_mmol: float = Field(gt=0)
    meal_outcome_hours: float = Field(gt=0)
    correction_min_bg: float = Field(gt=0)
    correction_hours: float = Field(gt=0)
    correction_carb_free_hours: float = Field(gt=0)
    low_lookback_hours: float = Field(gt=0)
    trace_before_hours: float = Field(ge=0)
    trace_after_hours: float = Field(gt=0)


SETTINGS = config_for(__name__, ExampleSettings)
NS_PER_MS = 1_000_000


@dataclass(frozen=True)
class Evidence:
    """Every case found in the data, one table per kind."""

    fasting: pd.DataFrame
    meals: pd.DataFrame
    corrections: pd.DataFrame
    lows: pd.DataFrame


def runs(times: pd.Series, mask: np.ndarray) -> pd.DataFrame:
    """Start and end of each unbroken run of True values, where readings further apart than allowed break a run."""
    gap = times.diff() > pd.Timedelta(minutes=SETTINGS.max_reading_gap_min)
    run_id = np.cumsum(~mask | gap.to_numpy())
    frame = pd.DataFrame({"time": times.to_numpy(), "run": run_id})[mask]
    grouped = frame.groupby("run")["time"]
    return pd.DataFrame({"start": grouped.min(), "end": grouped.max()}).reset_index(drop=True)


def sum_between(times: pd.Series, values: np.ndarray, start: pd.Series, end: pd.Series) -> np.ndarray:
    """The sum of the values whose time lies in [start, end) for each pair."""
    order = np.argsort(to_ns(times))
    cumulative = np.concatenate([[0.0], np.cumsum(np.nan_to_num(values[order]))])
    sorted_ns = to_ns(times)[order]
    total: np.ndarray = (
        cumulative[np.searchsorted(sorted_ns, to_ns(end))] - cumulative[np.searchsorted(sorted_ns, to_ns(start))]
    )
    return total


def verdict(value: np.ndarray, low: float, high: float, labels: tuple[str, str, str]) -> np.ndarray:
    """The low label below `low`, the high label above `high`, the middle label otherwise."""
    return np.select([value < low, value > high], [labels[0], labels[2]], default=labels[1])


def fasting_stretches(tables: Tables, switches: list[ProfileSwitch]) -> pd.DataFrame:
    """Fasting stretches long enough for a basal test, with the drift and the basal AAPS needed to hold it."""
    cgm = tables.cgm.sort_values("time").reset_index(drop=True)
    found = runs(cgm["time"], fasting_mask(cgm["time"], tables))
    found = found[(found["end"] - found["start"]) >= pd.Timedelta(hours=SETTINGS.min_fasting_hours)].reset_index(
        drop=True,
    )
    minutes = (found["end"] - found["start"]).dt.total_seconds() / 60
    scheduled = sum_between(
        tables.basal["time"],
        tables.basal["scheduled"].to_numpy() / 60,
        found["start"],
        found["end"],
    )
    delivered = sum_between(
        tables.basal["time"],
        tables.basal["delivered"].to_numpy() / 60,
        found["start"],
        found["end"],
    )
    tolerance = pd.Timedelta(minutes=2.5)
    found["hours"] = minutes / 60
    found["local_start"] = local_times(found["start"], switches)
    found["bg_start"] = values_at(found["start"], cgm, tolerance)
    found["bg_end"] = values_at(found["end"], cgm, tolerance)
    found["drift"] = found["bg_end"] - found["bg_start"]
    found["bg_min"] = [peak_between(cgm, s, e, np.nanmin) for s, e in zip(found["start"], found["end"], strict=True)]
    found["scheduled_u_per_h"] = scheduled / minutes * 60
    found["delivered_u_per_h"] = delivered / minutes * 60
    found["ratio"] = delivered / scheduled
    low, high = SETTINGS.basal_test_start_range
    # Walsh's basal test runs 6 to 8 hours from a glucose in range and passes when glucose stays within 1.7 mmol/L. With
    # the loop on, a stretch that passes that way, with no low, shows the basal it took to hold glucose steady; one that
    # starts high or falls into a low mostly shows AAPS correcting.
    found["basal_test"] = (
        (found["hours"] >= SETTINGS.basal_test_hours)
        & found["bg_start"].between(low, high)
        & (found["drift"].abs() <= SETTINGS.return_tolerance_mmol)
        & (found["bg_min"] >= LOW)
    )
    tolerance_ratio = SETTINGS.basal_ratio_tolerance
    found["verdict"] = verdict(
        found["ratio"].to_numpy(),
        1 - tolerance_ratio,
        1 + tolerance_ratio,
        ("schedule too high", "schedule about right", "schedule too low"),
    )
    return found


def meal_outcomes(tables: Tables, switches: list[ProfileSwitch], isf: float, fasting_rate: np.ndarray) -> pd.DataFrame:
    """Clean meals: glucose before, at the peak and after the outcome window, and the grams each unit covered."""
    meals = clean_meals(tables.treatments).reset_index(drop=True)
    insulin = meal_insulin(tables, meals, isf, fasting_rate)
    window = pd.Timedelta(hours=SETTINGS.meal_outcome_hours)
    tolerance = pd.Timedelta(minutes=5)
    out = meals[["start", "total_g", "bolus_u"]].rename(columns={"total_g": "grams"})
    out["local_start"] = local_times(out["start"], switches)
    out["bg_start"] = values_at(out["start"], tables.cgm, tolerance)
    out["bg_end"] = values_at(out["start"] + window, tables.cgm, tolerance)
    out["bg_peak"] = [peak_between(tables.cgm, s, s + window, np.nanmax) for s in out["start"]]
    out["change"] = out["bg_end"] - out["bg_start"]
    out["effective_units"] = insulin["effective_units"].to_numpy()
    out["grams_per_unit"] = out["grams"] / out["effective_units"].where(out["effective_units"] > 0)
    out["entered_grams_per_unit"] = out["grams"] / out["bolus_u"]
    band = SETTINGS.return_tolerance_mmol
    out["verdict"] = verdict(
        out["change"].to_numpy(),
        -band,
        band,
        ("ended low: ratio too strong", "back near start", "ended high: ratio too weak"),
    )
    return out.dropna(subset=["bg_start", "bg_end"]).reset_index(drop=True)


def peak_between(
    cgm: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    pick: Callable[[np.ndarray], float],
) -> float:
    """The highest or lowest reading between start and end, with `pick` np.nanmax or np.nanmin."""
    values = cgm.loc[(cgm["time"] >= start) & (cgm["time"] <= end), "bg"].to_numpy(dtype=float)
    return float(pick(values)) if len(values) else float("nan")


def corrections(tables: Tables, switches: list[ProfileSwitch], target: float) -> pd.DataFrame:
    """Boluses given for a high with no carbs around them: the drop, the lowest point and the ISF it implies."""
    boluses = tables.treatments[tables.treatments["insulin"] > 0].sort_values("time").reset_index(drop=True)
    carb_times = tables.treatments.loc[tables.treatments["carbs"] > 0, "time"]
    window = pd.Timedelta(hours=SETTINGS.correction_hours)
    clear = pd.Timedelta(hours=SETTINGS.correction_carb_free_hours)
    carb_ns = np.sort(to_ns(carb_times))
    bolus_ns = to_ns(boluses["time"])
    carbs_before = np.searchsorted(carb_ns, bolus_ns - int(clear.total_seconds() * 1e9))
    carbs_after = np.searchsorted(carb_ns, bolus_ns + int(window.total_seconds() * 1e9), side="right")
    no_carbs = carbs_after == carbs_before
    out = boluses.loc[no_carbs, ["time", "insulin"]].rename(columns={"insulin": "units"}).reset_index(drop=True)
    tolerance = pd.Timedelta(minutes=5)
    out["bg_start"] = values_at(out["time"], tables.cgm, tolerance)
    out = out[out["bg_start"] >= SETTINGS.correction_min_bg].reset_index(drop=True)
    out["local_time"] = local_times(out["time"], switches)
    out["bg_end"] = values_at(out["time"] + window, tables.cgm, tolerance)
    out["bg_nadir"] = [peak_between(tables.cgm, t, t + window, np.nanmin) for t in out["time"]]
    net = (tables.basal["delivered"] - tables.basal["scheduled"]).to_numpy() / 60
    out["extra_basal_u"] = sum_between(tables.basal["time"], net, out["time"], out["time"] + window)
    out["profile_isf"] = isf_at(out["time"], switches)
    out["drop"] = out["bg_start"] - out["bg_end"]
    out["implied_isf"] = out["drop"] / (out["units"] + out["extra_basal_u"].clip(lower=0))
    band = SETTINGS.return_tolerance_mmol
    out["verdict"] = np.select(
        [out["bg_nadir"] < LOW, out["bg_end"] > target + band],
        ["went low: correction too strong", "stayed high: correction too weak"],
        default="landed in range",
    )
    found: pd.DataFrame = out.dropna(subset=["bg_end"]).reset_index(drop=True)
    return found


def low_episodes(tables: Tables, switches: list[ProfileSwitch]) -> pd.DataFrame:
    """Each low: when, how deep and how long, and the insulin and carbs in the hours before it started."""
    cgm = tables.cgm.sort_values("time").reset_index(drop=True)
    found = runs(cgm["time"], (cgm["bg"] < LOW).to_numpy())
    lookback = pd.Timedelta(hours=SETTINGS.low_lookback_hours)
    before = found["start"] - lookback
    treatments = tables.treatments
    net = (tables.basal["delivered"] - tables.basal["scheduled"]).to_numpy() / 60
    found["local_start"] = local_times(found["start"], switches)
    found["minutes"] = (found["end"] - found["start"]).dt.total_seconds() / 60 + 5
    found["nadir"] = [peak_between(cgm, s, e, np.nanmin) for s, e in zip(found["start"], found["end"], strict=True)]
    found["bolus_before_u"] = sum_between(
        treatments["time"],
        treatments["insulin"].fillna(0).to_numpy(),
        before,
        found["start"],
    )
    found["carbs_before_g"] = sum_between(
        treatments["time"],
        treatments["carbs"].fillna(0).to_numpy(),
        before,
        found["start"],
    )
    found["extra_basal_before_u"] = sum_between(tables.basal["time"], net, before, found["start"])
    found["pattern"] = np.select(
        [
            (found["carbs_before_g"] > 0) & (found["bolus_before_u"] > 0),
            found["bolus_before_u"] > 0,
            found["extra_basal_before_u"] > 0.5,
        ],
        ["after a meal and its bolus", "after a bolus without carbs", "after AAPS's extra basal"],
        default="no extra insulin before",
    )
    return found


def trace(tables: Tables, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, list[object]]:
    """Glucose, basal and treatments between start and end, as lists ready for JSON (times in ms since epoch)."""
    lo, hi = (
        start - pd.Timedelta(hours=SETTINGS.trace_before_hours),
        end + pd.Timedelta(hours=SETTINGS.trace_after_hours),
    )

    def ms(times: pd.Series) -> list[object]:
        return [int(v) for v in to_ns(times) // NS_PER_MS]

    cgm = tables.cgm[(tables.cgm["time"] >= lo) & (tables.cgm["time"] <= hi)]
    basal = tables.basal[(tables.basal["time"] >= lo) & (tables.basal["time"] <= hi)].iloc[::5]
    treatments = tables.treatments[(tables.treatments["time"] >= lo) & (tables.treatments["time"] <= hi)]
    bolus = treatments[treatments["insulin"] > 0]
    carbs = treatments[treatments["carbs"] > 0]
    return {
        "cgm_t": ms(cgm["time"]),
        "cgm": [round(float(v), 2) for v in cgm["bg"]],
        "basal_t": ms(basal["time"]),
        "scheduled": [round(float(v), 3) for v in basal["scheduled"]],
        "delivered": [round(float(v), 3) for v in basal["delivered"]],
        "bolus_t": ms(bolus["time"]),
        "bolus": [round(float(v), 2) for v in bolus["insulin"]],
        "carbs_t": ms(carbs["time"]),
        "carbs": [round(float(v), 1) for v in carbs["carbs"]],
    }


def collect_evidence(
    tables: Tables,
    switches: list[ProfileSwitch],
    isf: float,
    fasting_rate: np.ndarray,
    target: float,
) -> Evidence:
    """Every kind of case, from the same tables."""
    return Evidence(
        fasting=fasting_stretches(tables, switches),
        meals=meal_outcomes(tables, switches, isf, fasting_rate),
        corrections=corrections(tables, switches, target),
        lows=low_episodes(tables, switches),
    )
