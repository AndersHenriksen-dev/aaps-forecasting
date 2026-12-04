"""Proposals for AAPS profile changes, each from direct evidence in the data and capped per round.

Four estimates, each a different view of the same question (does the profile match the insulin actually needed?):

- Basal: in fasting periods (no carbs entered for a while and no recent bolus), the basal AAPS actually delivered
  against what the profile scheduled, per profile block. AAPS raising basal when nothing else is going on means the
  schedule is too low.
- ISF: in carb-free periods, a robust regression of each 5-minute glucose change on AAPS's own insulin-activity
  estimate. oref expects a change of -activity x ISF x 5, so the slope gives the effective ISF in AAPS's own insulin
  model.
- Carb ratio: for single bolused carb entries with nothing else in the following hours, the insulin the entry actually
  took (bolus, plus AAPS's extra basal, plus the change in insulin on board, plus whatever glucose was left over divided
  by ISF), against the grams entered.
- Targets: the hours where time below 3.9 mmol/L is above the consensus limit.

Every proposed value moves at most a fixed fraction from the current one, the way AAPS's own autotune limits changes, so
a proposal is a direction to test, not a final setting. Proposals are for discussing with a diabetes care team and for
changing one setting at a time; nothing here changes AAPS.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import HuberRegressor

from aapsml.lib.data.basal import ProfileSwitch, Schedule, glucose_in_mmol, local_times, profile_switches
from aapsml.lib.data.nightscout import Document
from aapsml.lib.data.tables import Tables, read_raw, read_tables
from aapsml.lib.forecasting.carbs import episodes
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import match_asof, to_ns, values_at
from aapsml.lib.shared.units import LOW


class ProposalSettings(BaseModel):
    """What counts as fasting or a clean meal, how much evidence is enough, and how far a proposal may move."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fasting_hours_after_carbs: float = Field(gt=0)
    fasting_hours_after_bolus: float = Field(gt=0)
    min_fasting_hours_per_block: float = Field(gt=0)
    meal_window_hours: float = Field(gt=0)
    meal_min_grams: float = Field(gt=0)
    min_meals_per_block: int = Field(gt=0)
    isf_min_bg: float = Field(gt=0)
    max_change_fraction: float = Field(gt=0, lt=1)
    max_time_below_range: float = Field(gt=0, lt=1)
    target_raise_mmol: float = Field(gt=0)
    meal_return_mmol: float = Field(gt=0)
    basal_step: float = Field(gt=0)
    isf_step: float = Field(gt=0)
    carb_ratio_step: float = Field(gt=0)


SETTINGS = config_for(__name__, ProposalSettings)
COLUMNS = ["setting", "block", "current", "evidence", "enough", "estimate", "proposed", "change", "basis"]


@dataclass(frozen=True)
class SettingsReview:
    """The proposals, the evidence behind them, and plain-language observations."""

    proposals: pd.DataFrame
    autosens_by_hour: pd.Series
    fasting_basal_by_hour: pd.DataFrame
    observations: list[str]


def capped(current: float, estimate: float, step: float) -> float:
    """The estimate, moved at most the allowed fraction from the current value, on a value the pump can deliver.

    The result is a multiple of `step`, rounded towards the current value so rounding never takes it past the cap. A
    current value off that grid (0.54 U/h on a pump with 0.05 U/h steps) is itself delivered rounded, so proposals land
    on the grid rather than at the current value plus whole steps.
    """
    limit = SETTINGS.max_change_fraction
    bounded = float(np.clip(estimate, current * (1 - limit), current * (1 + limit)))
    if np.isclose(bounded, current):
        return current
    if bounded > current:
        return round(max(current, float(np.floor(bounded / step + 1e-9)) * step), 6)
    return round(min(current, float(np.ceil(bounded / step - 1e-9)) * step), 6)


def block_labels(schedule: Schedule) -> list[str]:
    """Readable start-end times for each block of a daily schedule."""
    starts = [start for start, _ in schedule] + [1440]
    return [f"{a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}" for a, b in itertools.pairwise(starts)]


def block_of(schedule: Schedule, minute_of_day: np.ndarray) -> np.ndarray:
    """Index of the schedule block each local minute of the day falls in."""
    starts = np.array([start for start, _ in schedule])
    index: np.ndarray = np.searchsorted(starts, minute_of_day, side="right") - 1
    return index


def time_since_last(times: pd.Series, events: pd.Series) -> np.ndarray:
    """Hours since the latest event at or before each time; infinite when there was none."""
    event_ns = np.sort(to_ns(events))
    time_ns = to_ns(times)
    if not len(event_ns):
        return np.full(len(time_ns), np.inf)
    last = np.searchsorted(event_ns, time_ns, side="right") - 1
    hours = (time_ns - event_ns[np.maximum(last, 0)]) / 3.6e12
    return np.where(last >= 0, hours, np.inf)


def fasting_mask(times: pd.Series, tables: Tables) -> np.ndarray:
    """Times with no carbs entered recently, no recent bolus, and no carbs on board in AAPS's view."""
    carb_times = tables.treatments.loc[tables.treatments["carbs"] > 0, "time"]
    bolus_times = tables.treatments.loc[tables.treatments["insulin"] > 0, "time"]
    cob = match_asof(times, tables.loops, "t0", ["cob"], "backward", pd.Timedelta(minutes=10))["cob"].fillna(0)
    fasting: np.ndarray = (
        (time_since_last(times, carb_times) >= SETTINGS.fasting_hours_after_carbs)
        & (time_since_last(times, bolus_times) >= SETTINGS.fasting_hours_after_bolus)
        & (cob.to_numpy() == 0)
    )
    return fasting


def basal_proposals(
    tables: Tables,
    profile: ProfileSwitch,
    switches: list[ProfileSwitch],
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    """Per basal block: delivered against scheduled basal in fasting minutes, and the capped proposal."""
    basal = tables.basal.dropna(subset=["scheduled"])
    fasting = basal[fasting_mask(basal["time"], tables)].copy()
    fasting["hour"] = local_times(fasting["time"], switches).dt.hour.to_numpy()
    fasting["block"] = block_of(profile.basal, fasting["local_minute"].to_numpy())
    by_hour = fasting.groupby("hour")[["delivered", "scheduled"]].mean()
    rows = []
    for index, label in enumerate(block_labels(profile.basal)):
        in_block = fasting[fasting["block"] == index]
        hours = len(in_block) / 60
        current = profile.basal[index][1]
        ratio = in_block["delivered"].mean() / in_block["scheduled"].mean() if hours else np.nan
        enough = hours >= SETTINGS.min_fasting_hours_per_block
        proposed = capped(current, current * ratio, SETTINGS.basal_step) if enough else current
        rows.append(
            {
                "setting": "basal (U/h)",
                "block": label,
                "current": current,
                "evidence": f"{hours:.0f} h fasting",
                "enough": enough,
                "estimate": current * ratio if hours else np.nan,
                "proposed": proposed,
                "change": proposed / current - 1,
                "basis": f"AAPS delivered {ratio:.2f}x the schedule while fasting"
                if enough
                else "not enough fasting time",
            },
        )
    return rows, by_hour


def isf_estimate(tables: Tables) -> tuple[float, int]:
    """Effective ISF (mmol/L per U) from carb-free 5-minute glucose changes against AAPS's insulin activity."""
    loops = tables.loops.dropna(subset=["activity", "bg"])
    loops = loops[fasting_mask(loops["t0"], tables) & (loops["bg"] >= SETTINGS.isf_min_bg)]
    change = values_at(loops["t0"] + pd.Timedelta(minutes=5), tables.cgm, pd.Timedelta(minutes=2.5)) - values_at(
        loops["t0"],
        tables.cgm,
        pd.Timedelta(minutes=2.5),
    )
    usable = np.isfinite(change)
    x = loops["activity"].to_numpy(dtype=float)[usable].reshape(-1, 1)
    model = HuberRegressor().fit(x, change[usable])
    # oref expects a 5-minute change of -activity x ISF x 5 (activity in U per minute), so ISF = -slope / 5.
    return float(-model.coef_[0] / 5), int(usable.sum())


def isf_proposal(tables: Tables, profile: ProfileSwitch, autosens_median: float) -> dict[str, object]:
    """The ISF proposal from the regression, cross-checked against autosens."""
    current = glucose_in_mmol(float(np.median([value for _, value in profile.isf])), profile)
    estimate, n = isf_estimate(tables)
    from_autosens = current / autosens_median
    # In closed-loop data AAPS doses because glucose is high, and high glucose often falls on its own afterwards, so
    # the regression can credit natural falls to insulin. When it and autosens disagree in direction, neither is used.
    agree = np.sign(estimate - current) == np.sign(from_autosens - current)
    proposed = capped(current, (estimate + from_autosens) / 2, SETTINGS.isf_step) if agree else current
    return {
        "setting": "ISF (mmol/L per U)",
        "block": "all day",
        "current": current,
        "evidence": f"{n:,} carb-free 5-min steps",
        "enough": True,
        "estimate": estimate,
        "proposed": proposed,
        "change": proposed / current - 1,
        "basis": (
            f"regression and autosens ({from_autosens:.2f}) agree"
            if agree
            else f"no change: regression says {estimate:.2f}, autosens says {from_autosens:.2f}"
        ),
    }


def meal_insulin(tables: Tables, meals: pd.DataFrame, isf: float, fasting_rate: np.ndarray) -> pd.DataFrame:
    """For each clean meal: grams, and the insulin it actually took over the meal window.

    Extra basal is counted against what AAPS delivers while fasting at that hour, not against the schedule: with a
    schedule that is too low all day, the difference to the schedule is not caused by the meal.
    """
    window = pd.Timedelta(hours=SETTINGS.meal_window_hours)
    start, end = meals["start"].reset_index(drop=True), (meals["start"] + window).reset_index(drop=True)
    bolus = tables.treatments[tables.treatments["insulin"] > 0]
    net_basal = (tables.basal["delivered"] - fasting_rate) / 60
    iob = tables.loops[["t0", "iob"]]
    rows = []
    for meal_start, meal_end, grams, row in zip(start, end, meals["total_g"], meals.itertuples(), strict=True):
        given = bolus.loc[
            (bolus["time"] >= meal_start - pd.Timedelta(minutes=20)) & (bolus["time"] <= meal_end),
            "insulin",
        ].sum()
        extra_basal = net_basal[(tables.basal["time"] >= meal_start) & (tables.basal["time"] < meal_end)].sum()
        iob_at = match_asof(
            pd.Series([meal_start, meal_end]),
            iob,
            "t0",
            ["iob"],
            "backward",
            pd.Timedelta(minutes=10),
        )["iob"]
        glucose = values_at(pd.Series([meal_start, meal_end]), tables.cgm, pd.Timedelta(minutes=5))
        # Insulin still on board at the end has not acted yet; glucose left over still needed insulin.
        effective = given + extra_basal - (iob_at.iloc[1] - iob_at.iloc[0]) + (glucose[1] - glucose[0]) / isf
        rows.append(
            {"start": row.start, "grams": grams, "effective_units": effective, "change": glucose[1] - glucose[0]},
        )
    return pd.DataFrame(rows, columns=["start", "grams", "effective_units", "change"])


def clean_meals(treatments: pd.DataFrame) -> pd.DataFrame:
    """Single bolused carb entries of meal size with no other carb entry in the following meal window."""
    found = episodes(treatments)
    next_start = found["start"].shift(-1)
    return found[
        (found["category"] == "single, bolused")
        & (found["total_g"] >= SETTINGS.meal_min_grams)
        & ((next_start - found["start"]) > pd.Timedelta(hours=SETTINGS.meal_window_hours)).fillna(True)
    ]


def fasting_rate_per_minute(
    basal: pd.DataFrame,
    switches: list[ProfileSwitch],
    fasting_by_hour: pd.DataFrame,
) -> np.ndarray:
    """For each minute of the basal table, the rate AAPS delivers while fasting at that local hour."""
    basal_hour = local_times(basal["time"], switches).dt.hour.to_numpy()
    by_hour = fasting_by_hour["delivered"].reindex(range(24)).fillna(fasting_by_hour["delivered"].mean())
    rate: np.ndarray = by_hour.to_numpy()[basal_hour]
    return rate


def carb_ratio_proposals(
    tables: Tables,
    profile: ProfileSwitch,
    switches: list[ProfileSwitch],
    isf: float,
    fasting_by_hour: pd.DataFrame,
) -> list[dict[str, object]]:
    """Per carb-ratio block: grams per effectively needed unit for clean meals, and the capped proposal."""
    fasting_rate = fasting_rate_per_minute(tables.basal, switches, fasting_by_hour)
    meals = meal_insulin(tables, clean_meals(tables.treatments), isf, fasting_rate).dropna()
    meals = meals[meals["effective_units"] > 0]
    local = local_times(meals["start"], switches)
    meals["block"] = block_of(profile.carb_ratio, (local.dt.hour * 60 + local.dt.minute).to_numpy())
    rows = []
    for index, label in enumerate(block_labels(profile.carb_ratio)):
        in_block = meals[meals["block"] == index]
        current = profile.carb_ratio[index][1]
        estimate = float((in_block["grams"] / in_block["effective_units"]).median()) if len(in_block) else np.nan
        enough = len(in_block) >= SETTINGS.min_meals_per_block
        ended_low = int((in_block["change"] < -SETTINGS.meal_return_mmol).sum())
        ended_high = int((in_block["change"] > SETTINGS.meal_return_mmol).sum())
        # A stronger ratio puts more insulin up front. If more meals already ended low than high, that would add to the
        # lows, so the ratio is held until the lows are dealt with (and the mirror case for a weaker ratio).
        against_outcomes = (estimate < current and ended_low > ended_high) or (
            estimate > current and ended_high > ended_low
        )
        proposed = capped(current, estimate, SETTINGS.carb_ratio_step) if enough and not against_outcomes else current
        if not enough:
            basis = "not enough clean meals"
        elif against_outcomes:
            basis = f"no change: {ended_low} meals ended low and {ended_high} high, against the estimate"
        else:
            basis = f"median effective grams per unit; {ended_low} meals ended low, {ended_high} high"
        rows.append(
            {
                "setting": "carb ratio (g per U)",
                "block": label,
                "current": current,
                "evidence": f"{len(in_block)} meals",
                "enough": enough,
                "estimate": estimate,
                "proposed": proposed,
                "change": proposed / current - 1,
                "basis": basis,
            },
        )
    return rows


def target_proposals(tables: Tables, profile: ProfileSwitch, switches: list[ProfileSwitch]) -> list[dict[str, object]]:
    """A raised low target when time below range is above the consensus limit, naming the worst hours."""
    below = tables.cgm["bg"] < LOW
    if below.mean() <= SETTINGS.max_time_below_range:
        return []
    by_hour = (
        below.groupby(local_times(tables.cgm["time"], switches).dt.hour.to_numpy()).mean().sort_values(ascending=False)
    )
    worst = ", ".join(f"{int(h):02d}:00 ({share:.0%})" for h, share in by_hour.head(3).items() if isinstance(h, int))
    current = glucose_in_mmol(float(np.median([value for _, value in profile.target_low])), profile)
    return [
        {
            "setting": "target low (mmol/L)",
            "block": "all day",
            "current": current,
            "evidence": f"{below.mean():.1%} of readings below {LOW}",
            "enough": True,
            "estimate": np.nan,
            "proposed": current + SETTINGS.target_raise_mmol,
            "change": SETTINGS.target_raise_mmol / current,
            "basis": f"above the {SETTINGS.max_time_below_range:.0%} limit; worst hours {worst}",
        },
    ]


def extra_insulin_before_lows(tables: Tables) -> tuple[float, float]:
    """Net basal (units above the schedule) in the two hours before each low starts, and in a typical two hours."""
    below = tables.cgm["bg"] < LOW
    starts = tables.cgm.loc[below & ~below.shift(fill_value=False), "time"]
    per_minute = ((tables.basal["delivered"] - tables.basal["scheduled"]) / 60).to_numpy()
    cumulative = np.concatenate([[0.0], np.cumsum(np.nan_to_num(per_minute))])
    minutes = to_ns(tables.basal["time"])
    last = np.searchsorted(minutes, to_ns(starts), side="right")
    first = np.searchsorted(minutes, to_ns(starts - pd.Timedelta(hours=2)), side="right")
    before_lows = float((cumulative[last] - cumulative[first]).mean())
    typical = float(np.nansum(per_minute) / (len(per_minute) / 120))
    return before_lows, typical


def observations(tables: Tables, autosens: pd.Series, smb_blocked: bool) -> list[str]:
    """Plain-language findings that are not a single number to change."""
    found = []
    before_lows, typical = extra_insulin_before_lows(tables)
    if before_lows > 1.5 * typical:
        found.append(
            f"Lows tend to follow AAPS's own extra insulin: in the two hours before a low starts, AAPS delivered on "
            f"average {before_lows:.1f} U above the schedule, against {typical:.1f} U in a typical two hours. With a "
            "schedule this far below the need, AAPS has to correct hard with temp basals and sometimes overshoots; a "
            "schedule closer to the need, and SMBs, let it correct in smaller steps.",
        )
    median = float(autosens.median())
    if median > 1 + SETTINGS.max_change_fraction / 2:
        found.append(
            f"Autosens has done the profile's job: its median ratio is {median:.2f}, so most of the time AAPS ran "
            f"with {median - 1:.0%} more insulin than the profile specifies. A profile that matches the need lets "
            "autosens correct day-to-day changes instead of a standing mismatch.",
        )
    if smb_blocked:
        found.append(
            "SMBs never ran: every loop used the SMB algorithm but logged 'SMB disabled (!microBolusAllowed)'. "
            "With fast rises being where AAPS loses the most, enabling SMB (with UAM) is worth reviewing in the AAPS "
            "objectives and preferences.",
        )
    series = (episodes(tables.treatments)["category"] == "series (3+)").sum()
    if series:
        found.append(
            f"{series} carb entries came as series of 3 or more over hours, which is how fat and protein were covered. "
            "AAPS's own fat-protein (eCarbs) feature spreads such carbs over time on purpose and tells the algorithm "
            "they are slow, which its carb model otherwise cannot know.",
        )
    return found


def review_settings(tables: Tables, switches: list[ProfileSwitch], smb_blocked: bool) -> SettingsReview:
    """Every proposal and observation for the profile active at the end of the data."""
    profile = switches[-1]
    autosens = tables.loops["sensitivity_ratio"].dropna()
    autosens_by_hour = autosens.groupby(
        local_times(tables.loops.loc[autosens.index, "t0"], switches).dt.hour.to_numpy(),
    ).median()
    basal_rows, fasting_by_hour = basal_proposals(tables, profile, switches)
    isf_row = isf_proposal(tables, profile, float(autosens.median()))
    isf = cast(float, isf_row["proposed"])  # proposal rows hold mixed types, typed as object
    carb_rows = carb_ratio_proposals(tables, profile, switches, isf, fasting_by_hour)
    rows = [*basal_rows, isf_row, *carb_rows]
    rows += target_proposals(tables, profile, switches)
    proposals = pd.DataFrame(rows, columns=COLUMNS)
    return SettingsReview(proposals, autosens_by_hour, fasting_by_hour, observations(tables, autosens, smb_blocked))


def smb_was_blocked(devicestatus: list[Document]) -> bool:
    """Whether AAPS logged, in its recent loop runs, that SMBs were not allowed."""
    for status in devicestatus[-500:]:
        suggested: Document = (status.get("openaps") or {}).get("suggested") or {}
        if any("!microBolusAllowed" in str(line) for line in suggested.get("consoleError", [])):
            return True
    return False


def markdown_table(table: pd.DataFrame) -> str:
    """A DataFrame as a Markdown table."""
    header = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "|".join("---" for _ in table.columns) + "|"
    rows = [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in table.itertuples(index=False)
    ]
    return "\n".join([header, rule, *rows])


def format_review(review: SettingsReview) -> str:
    """The review as Markdown: proposals, evidence and how to use them."""
    table = review.proposals.assign(
        current=review.proposals["current"].round(2),
        estimate=review.proposals["estimate"].round(2),
        proposed=review.proposals["proposed"].round(2),
        change=(review.proposals["change"] * 100).round(0).astype(int).astype(str) + "%",
    )
    lines = [
        "# AAPS settings proposals",
        "",
        "Generated from the data by `aapsml settings`. Each proposal moves at most "
        f"{SETTINGS.max_change_fraction:.0%} from the current value. Discuss changes with a diabetes care team, change "
        "one setting at a time, and give each change several days before judging it.",
        "",
        "## Proposals",
        "",
        markdown_table(table),
        "",
        "## Observations",
        "",
        *[f"- {o}" for o in review.observations],
        "",
    ]
    return "\n".join(lines)


def run_settings_review(raw_dir: Path, processed_dir: Path, reports_dir: Path) -> SettingsReview:
    """Read the data, build the proposals and save them as CSV and Markdown."""
    switches = profile_switches(read_raw(raw_dir, "treatments"))
    review = review_settings(read_tables(processed_dir), switches, smb_was_blocked(read_raw(raw_dir, "devicestatus")))
    reports_dir.mkdir(parents=True, exist_ok=True)
    review.proposals.to_csv(reports_dir / "settings_proposals.csv", index=False)
    (reports_dir / "settings_proposals.md").write_text(format_review(review), encoding="utf-8")
    evidence = review.fasting_basal_by_hour.rename(columns=lambda c: f"fasting_{c}").assign(
        autosens=review.autosens_by_hour,
    )
    evidence.rename_axis("hour").to_csv(reports_dir / "settings_evidence_by_hour.csv")
    return review
