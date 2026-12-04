"""One recommendation per AAPS setting, from published guidance applied to the cases in the data.

Each recommendation names the rule it applies and its sources (from `config/settings/guidance.yaml`), the current and
recommended value, how sure it is, and the cases that decided it. The order follows the AAPS docs (targets, then basal,
ISF and carb ratio) and Walsh's dose guide (stop lows before chasing highs), so the first change to try is listed first.

These are recommendations to discuss with a diabetes care team and to try one at a time. Nothing here changes AAPS.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.basal import ProfileSwitch, Schedule, glucose_in_mmol
from aapsml.lib.data.nightscout import Document
from aapsml.lib.data.tables import Tables
from aapsml.lib.forecasting.carbs import episodes
from aapsml.lib.settings.examples import Evidence
from aapsml.lib.settings.proposals import SettingsReview, block_labels
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.units import HIGH, LOW

Status = Literal["change", "keep", "later", "wait"]  # wait: not enough data since the last settings change
CaseKind = Literal["fasting", "meals", "corrections", "lows"]
Row = dict[Hashable, Any]  # one table row by column name


class Source(BaseModel):
    """A published source a rule comes from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    publisher: str
    url: str


class Rules(BaseModel):
    """The numbers the guidance gives."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    time_below_range_max: float = Field(gt=0, lt=1)
    very_low_max: float = Field(gt=0, lt=1)
    time_in_range_min: float = Field(gt=0, lt=1)
    isf_rule_mmol: float = Field(gt=0)
    carb_ratio_rule: float = Field(gt=0)
    basal_share: tuple[float, float]
    max_basal_multiplier: float = Field(gt=0)
    max_iob_basal_multiplier: float = Field(gt=0)
    autosens_default: tuple[float, float]
    min_cases_for_confidence: int = Field(gt=0)
    min_days_for_metrics: float = Field(gt=0)


class SettingGuidance(BaseModel):
    """What the guidance says about one setting, and where it is changed in AAPS."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    tab: str
    aaps_path: str
    step: str
    rule: str
    sources: list[str]


class GuidanceSettings(BaseModel):
    """Sources, rules and per-setting guidance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: dict[str, Source]
    rules: Rules
    settings: dict[str, SettingGuidance]


SETTINGS = config_for(__name__, GuidanceSettings)
RULES = SETTINGS.rules


@dataclass(frozen=True)
class LoopFacts:
    """Numbers about the whole loop that several recommendations use."""

    days: float
    tdd: float
    basal_share: float
    scheduled_share: float
    time_in_range: float
    time_below: float
    time_very_low: float
    autosens_median: float
    autosens_at_cap: float
    autosens_limits: tuple[float, float]
    autosens_at_lows: float
    max_safe_basal: float
    max_iob: float
    at_max_basal: float
    iob_over_max: float
    smb_blocked: bool
    mean_meal_bolus: float
    aaps_version: str


@dataclass(frozen=True)
class Case:
    """One case from the data shown with a recommendation."""

    kind: CaseKind
    index: int
    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    caption: str


@dataclass(frozen=True)
class Block:
    """One time block of a setting that changes through the day."""

    start: str
    end: str
    current: float
    proposed: float
    basis: str


@dataclass(frozen=True)
class Recommendation:
    """What to set one AAPS setting to, why, and the cases that show it."""

    key: str
    current: str
    recommended: str
    status: Status
    confidence: Literal["high", "medium", "low"]
    summary: str
    reasons: list[str]
    cases: list[Case] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    unit: str = ""

    @property
    def guidance(self) -> SettingGuidance:
        """The published guidance this recommendation applies."""
        return SETTINGS.settings[self.key]

    @property
    def sources(self) -> list[Source]:
        """The sources behind the guidance."""
        return [SETTINGS.sources[name] for name in self.guidance.sources]


def time_blocks(rows: pd.DataFrame) -> list[Block]:
    """The proposal rows of a time-block setting as blocks."""
    columns = zip(rows["block"], rows["current"], rows["proposed"], rows["basis"], strict=True)
    return [Block(str(b)[:5], str(b)[6:], float(c), float(p), str(why)) for b, c, p, why in columns]


def block_summary(blocks: list[Block], unit: str) -> tuple[str, str]:
    """Short readable forms of the current and recommended schedule."""
    low, high = min(b.current for b in blocks), max(b.current for b in blocks)
    current = f"{low:g} to {high:g} {unit} in {len(blocks)} blocks" if low != high else f"{low:g} {unit} all day"
    changes = sorted(round(b.proposed / b.current - 1, 2) for b in blocks)
    changed = [b for b in blocks if b.proposed != b.current]
    if not changed:
        return current, "no change"
    if len(changed) == len(blocks):
        spread = f"{changes[0]:+.0%}" if changes[0] == changes[-1] else f"{changes[0]:+.0%} to {changes[-1]:+.0%}"
        return current, f"{spread} in every block"
    moved = ", ".join(f"{b.start} to {b.end}: {b.current:g} to {b.proposed:g}" for b in changed)
    return current, f"{moved}; the rest unchanged"


def block_status(rows: pd.DataFrame) -> Status:
    """Change when any block has a proposal, wait when a block still lacks evidence, keep otherwise."""
    if (rows["proposed"] != rows["current"]).any():
        return "change"
    return "keep" if rows["enough"].all() else "wait"


def confidence(cases: int, agree: bool = True) -> Literal["high", "medium", "low"]:
    """High with plenty of cases that agree, low with few cases, medium otherwise."""
    if cases < RULES.min_cases_for_confidence:
        return "low"
    return "high" if agree else "medium"


def pick(table: pd.DataFrame, by: str, labels: tuple[str, str, str]) -> list[tuple[int, str]]:
    """Index and label of the case at the top, middle and bottom of the table sorted by `by`."""
    ranked = table.dropna(subset=[by]).sort_values(by, ascending=False)
    if ranked.empty:
        return []
    chosen = {0: labels[0], len(ranked) // 2: labels[1], len(ranked) - 1: labels[2]}  # fewer than 3 cases share slots
    return [(int(ranked.index[position]), label) for position, label in sorted(chosen.items())]


def cases_from(
    kind: CaseKind,
    table: pd.DataFrame,
    picks: list[tuple[int, str]],
    window: tuple[str, str | float],
    caption: Callable[[Row], str],
) -> list[Case]:
    """The picked rows as cases. `window` names the start column and either the end column or hours after the start."""
    start_column, end = window
    rows: dict[Hashable, Row] = table.to_dict("index")
    found = []
    for index, label in picks:
        row = rows[index]
        start = pd.Timestamp(row[start_column])
        stop = start + pd.Timedelta(hours=end) if isinstance(end, float) else pd.Timestamp(row[end])
        found.append(Case(kind, index, label, start, stop, caption(row)))
    return found


def when(row: Row, column: str = "local_start") -> str:
    """A case's local time, readable."""
    return f"{row[column]:%a %d %b %H:%M}"


def target_recommendation(
    review: SettingsReview,
    evidence: Evidence,
    facts: LoopFacts,
    profile: ProfileSwitch,
) -> Recommendation:
    """Raise the low target while time below range is above the consensus limit."""
    current = glucose_in_mmol(float(np.median([v for _, v in profile.target_low])), profile)
    rows = review.proposals[review.proposals["setting"] == "target low (mmol/L)"]
    lows = evidence.lows
    night = lows["local_start"].dt.hour.isin([21, 22, 23, 0, 1, 2, 3, 4, 5])
    too_many = facts.time_below > RULES.time_below_range_max
    # Lows count at once; "within the limit" needs the consensus's minimum of days before it can be trusted.
    status: Status = "change" if too_many else "wait" if facts.days < RULES.min_days_for_metrics else "keep"
    proposed = float(rows["proposed"].iloc[0]) if len(rows) else current
    patterns = lows["pattern"].value_counts()
    cases = cases_from(
        "lows",
        lows,
        pick(lows.assign(depth=-lows["nadir"]), "depth", ("deepest", "typical", "mildest")),
        ("start", "end"),
        lambda r: f"{when(r)}: lowest {r['nadir']:.1f} mmol/L for {r['minutes']:.0f} min, {r['pattern']}",
    )
    return Recommendation(
        key="target",
        current=f"{current:.1f} mmol/L",
        recommended=f"{proposed:.1f} mmol/L (or 6.5 from 21:00 to 06:00)" if too_many else f"{current:.1f} mmol/L",
        status=status,
        confidence=confidence(len(lows)),
        summary={
            "change": f"{facts.time_below:.1%} of readings were below 3.9 mmol/L, above the consensus limit of "
            f"{RULES.time_below_range_max:.0%}. A higher target makes AAPS less aggressive, which is the first lever.",
            "wait": f"So far {facts.time_below:.1%} of readings were below 3.9 mmol/L, within the consensus limit, "
            f"but over only {facts.days:.0f} days; the consensus asks for {RULES.min_days_for_metrics:.0f} days "
            "before judging time in range.",
            "keep": "Time below range is within the consensus limit.",
        }[status],
        reasons=[
            f"Time in range {facts.time_in_range:.1%} (target over {RULES.time_in_range_min:.0%}), below 3.9 "
            f"{facts.time_below:.1%} (under {RULES.time_below_range_max:.0%}), below 3.0 {facts.time_very_low:.1%} "
            f"(under {RULES.very_low_max:.0%}).",
            f"{len(lows)} lows in {facts.days:.0f} days; {night.mean():.0%} of them started between 21:00 and 06:00.",
            "Before each low: " + ", ".join(f"{n} {p}" for p, n in patterns.items()) + ".",
        ],
        cases=cases,
    )


def basal_recommendation(review: SettingsReview, evidence: Evidence, facts: LoopFacts) -> Recommendation:
    """Raise each basal block towards what AAPS delivered while fasting, capped per round."""
    rows = review.proposals[review.proposals["setting"] == "basal (U/h)"]
    fasting = evidence.fasting[evidence.fasting["basal_test"]]
    too_low = (fasting["verdict"] == "schedule too low").sum()
    status = block_status(rows)
    typical = f", typically {fasting['ratio'].median():.1f}x" if len(fasting) else ""
    cases = cases_from(
        "fasting",
        fasting,
        pick(fasting, "ratio", ("clearest", "typical", "closest to the schedule")),
        ("start", "end"),
        lambda r: (
            f"{when(r)}: {r['hours']:.1f} h fasting, AAPS delivered {r['ratio']:.1f}x the schedule, "
            f"glucose drifted {r['drift']:+.1f} mmol/L"
        ),
    )
    blocks = time_blocks(rows)
    current, recommended = block_summary(blocks, "U/h")
    return Recommendation(
        key="basal",
        current=current,
        recommended=recommended,
        status=status,
        confidence=confidence(len(fasting), agree=too_low / max(len(fasting), 1) > 0.75),
        summary=(
            f"In {too_low} of {len(fasting)} fasting stretches of 6 hours or more where glucose started in range, "
            "stayed within 1.7 mmol/L and never went low, AAPS had to deliver more than the schedule to hold it "
            f"there{typical}. Each block with enough "
            "fasting time moves towards what AAPS delivered, at most 20% and in the pump's 0.05 U/h steps; blocks "
            "without enough fasting time since the last settings change wait for more data."
        ),
        reasons=[
            f"Scheduled basal is {facts.scheduled_share:.0%} of the total daily dose of {facts.tdd:.1f} U; "
            f"delivered basal (with AAPS's temps) is {facts.basal_share:.0%}. The guidance range is "
            f"{RULES.basal_share[0]:.0%} to {RULES.basal_share[1]:.0%}.",
            f"Autosens ran at a median ratio of {facts.autosens_median:.2f}: AAPS treated the profile as "
            f"{facts.autosens_median - 1:.0%} too weak most of the time.",
            "A higher schedule also gives AAPS more to take away with a zero temp when glucose falls.",
        ],
        cases=cases,
        blocks=blocks,
        unit="U/h",
    )


def isf_recommendation(review: SettingsReview, evidence: Evidence, facts: LoopFacts) -> Recommendation:
    """Keep ISF unless the regression, autosens and corrections agree on a direction."""
    row = review.proposals[review.proposals["setting"] == "ISF (mmol/L per U)"].iloc[0]
    corrections = evidence.corrections
    went_low = (corrections["verdict"] == "went low: correction too strong").sum()
    rule_of_thumb = RULES.isf_rule_mmol / facts.tdd
    cases = cases_from(
        "corrections",
        corrections,
        pick(corrections, "bg_nadir", ("highest landing", "typical", "lowest landing")),
        ("time", 4.0),
        lambda r: (
            f"{when(r, 'local_time')}: {r['units']:.1f} U at {r['bg_start']:.1f} mmol/L, "
            f"lowest {r['bg_nadir']:.1f}, {r['verdict']}"
        ),
    )
    changed = row["proposed"] != row["current"]
    return Recommendation(
        key="isf",
        current=f"{row['current']:.1f} mmol/L per U",
        recommended=f"{row['proposed']:.1f} mmol/L per U"
        if changed
        else f"{row['current']:.1f} mmol/L per U (no change yet)",
        status="change" if changed else "later",
        confidence="low",
        summary=(
            "The evidence points in different directions, so leave ISF until basal and target have settled, then test "
            "it with a few clean corrections."
        ),
        reasons=[
            f"Regression on carb-free glucose changes: {row['estimate']:.2f}. Autosens implies "
            f"{row['current'] / facts.autosens_median:.2f}. The 94 / TDD rule gives {rule_of_thumb:.2f}.",
            f"Only {len(corrections)} clean corrections (a bolus at 8 mmol/L or higher with no carbs 3 h before or "
            f"4 h after); {went_low} went below 3.9. Too few to decide on.",
            "In closed-loop data AAPS doses because glucose is high and high glucose often falls on its own, which "
            "biases the regression towards a weaker ISF.",
        ],
        cases=cases,
    )


def carb_ratio_recommendation(review: SettingsReview, evidence: Evidence) -> Recommendation:
    """Change a block's carb ratio only when the effective need and the meal outcomes agree."""
    rows = review.proposals[review.proposals["setting"] == "carb ratio (g per U)"]
    meals = evidence.meals
    counts = meals["verdict"].value_counts()
    cases = cases_from(
        "meals",
        meals,
        pick(meals, "change", ("ended highest", "typical", "ended lowest")),
        ("start", 4.0),
        lambda r: (
            f"{when(r)}: {r['grams']:.0f} g with {r['bolus_u']:.1f} U, peak {r['bg_peak']:.1f}, "
            f"{r['change']:+.1f} mmol/L after 4 h, {r['verdict']}"
        ),
    )
    status = block_status(rows)
    blocks = time_blocks(rows)
    current, recommended = block_summary(blocks, "g/U")
    return Recommendation(
        key="carb_ratio",
        current=current,
        recommended=recommended,
        status=status,
        confidence=confidence(len(meals), agree=False),
        summary=(
            "Each block compares the grams per unit meals actually took, counting AAPS's extra basal, with the ratio. "
            "A change is only proposed where the meal outcomes do not argue against it, and a block needs "
            "several clean meals since the last settings change before it is judged."
        ),
        reasons=[
            f"{len(meals)} clean meals: " + ", ".join(f"{n} {v}" for v, n in counts.items()) + ".",
            f"Median effective grams per unit {meals['grams_per_unit'].median():.1f}, against "
            f"{meals['entered_grams_per_unit'].median():.1f} from the bolus alone.",
        ]
        if len(meals)
        else ["No clean meals yet since the last settings change."],
        cases=cases,
        blocks=blocks,
        unit="g/U",
    )


def autosens_recommendation(facts: LoopFacts) -> Recommendation:
    """Bring the autosens limits back towards the default once the profile carries the need."""
    low, high = facts.autosens_limits
    default_low, default_high = RULES.autosens_default
    wide = high > default_high or low < default_low
    return Recommendation(
        key="autosens",
        current=f"min {low:g}, max {high:g}",
        recommended=f"max {max(default_high, high - 1.0):g} after the basal change, then towards {default_high:g}"
        if wide
        else "keep",
        status="later" if wide else "keep",
        confidence="medium",
        summary=(
            f"The limits are far outside the default {default_low:g} to {default_high:g}, which lets autosens multiply "
            f"insulin by up to {high:g}. It did so because the profile is weak; narrow them as the profile is fixed."
        ),
        reasons=[
            f"Median autosens ratio {facts.autosens_median:.2f}; at the {high:g} cap in "
            f"{facts.autosens_at_cap:.1%} of loop runs.",
            f"At the start of lows the median ratio was {facts.autosens_at_lows:.2f}, lower than usual, so autosens "
            "is not what drives the lows.",
            "Lowering the max before the profile changes would take insulin away that AAPS currently needs.",
        ],
    )


def smb_recommendation(facts: LoopFacts) -> Recommendation:
    """Enable SMB with UAM once lows are under control."""
    return Recommendation(
        key="smb",
        current="SMB algorithm selected, SMBs blocked (!microBolusAllowed)" if facts.smb_blocked else "SMB enabled",
        recommended="enable SMB with UAM, max minutes of basal for SMB 30" if facts.smb_blocked else "keep",
        status="later" if facts.smb_blocked else "keep",
        confidence="medium",
        summary=(
            "Every loop logged that SMBs were not allowed, so AAPS could only answer rises with temp basals, often at "
            "the max basal. Enable SMB with UAM after the target and basal changes have settled."
        ),
        reasons=[
            f"AAPS ran at or near max basal in {facts.at_max_basal:.1%} of loop runs.",
            "UAM should always be on with SMB (AAPS docs). Start max minutes of basal for SMB at the default 30.",
            "Do this after the target change: SMBs add insulin faster, and lows come first.",
        ],
    )


def max_iob_recommendation(facts: LoopFacts, profile: ProfileSwitch, basal_scale: float) -> Recommendation:
    """Max IOB from the AAPS rule of thumb, applied to the proposed basal."""
    top = max(v for _, v in profile.basal) * basal_scale
    rule = facts.mean_meal_bolus + RULES.max_iob_basal_multiplier * top
    return Recommendation(
        key="max_iob",
        current=f"{facts.max_iob:g} U",
        recommended=f"{facts.max_iob:g} U for now; about {np.ceil(rule):.0f} U when SMB is first enabled",
        status="later",
        confidence="medium",
        summary=(
            f"The rule of thumb gives {rule:.1f} U (average meal bolus {facts.mean_meal_bolus:.1f} U plus 3 x the "
            f"highest proposed basal {top:.2f} U/h). {facts.max_iob:g} U is above it, which matters once SMBs can "
            "use it."
        ),
        reasons=[
            f"IOB was above {facts.max_iob:g} U in {facts.iob_over_max:.1%} of loop runs, mostly from manual boluses.",
        ],
    )


def max_basal_recommendation(facts: LoopFacts, profile: ProfileSwitch, basal_scale: float) -> Recommendation:
    """Max basal from the AAPS rule of thumb, applied to the proposed basal."""
    top = max(v for _, v in profile.basal) * basal_scale
    rule = RULES.max_basal_multiplier * top
    return Recommendation(
        key="max_basal",
        current=f"{facts.max_safe_basal:g} U/h",
        recommended=f"{facts.max_safe_basal:g} U/h until SMB is on, then towards {rule:.1f} U/h",
        status="later",
        confidence="medium",
        summary=(
            f"{facts.max_safe_basal:g} U/h is about {facts.max_safe_basal / top:.0f}x the highest proposed basal, "
            f"against the rule of thumb of {RULES.max_basal_multiplier:g}x ({rule:.1f} U/h). It is high because temp "
            "basals are AAPS's only way to add insulin while SMBs are blocked."
        ),
        reasons=[f"AAPS ran at or near the max basal in {facts.at_max_basal:.1%} of loop runs."],
    )


def ecarbs_recommendation(tables: Tables, facts: LoopFacts) -> Recommendation:
    """Use extended carbs for fat and protein instead of a series of carb entries, once SMBs can cover them.

    AAPS pairs extended carbs with SMBs ("Enable SMB with COB"). Without SMBs the loop can only answer slow carbs with
    temp basals up to max basal, which is too little for a large extended entry, so this waits for the SMB change.
    """
    series = int((episodes(tables.treatments)["category"] == "series (3+)").sum())
    status: Status = "keep" if not series else "later" if facts.smb_blocked else "change"
    return Recommendation(
        key="ecarbs",
        current=f"{series} series of 3 or more carb entries over hours",
        recommended=(
            "after SMB with COB is on: enter the slow part as extended carbs over 4 to 6 hours"
            if facts.smb_blocked
            else "enter the slow part as extended carbs over 4 to 6 hours"
        ),
        status=status,
        confidence="medium",
        summary=(
            "Fat and protein were covered with several carb entries over hours. Extended carbs tell AAPS the carbs are "
            "slow, which its carb model cannot know from separate entries. They need SMBs to be covered: without them "
            "the loop can only raise the temp basal up to max basal, which is too slow for a large extended entry."
        ),
        reasons=[
            "After series of entries, oref's forecast ran about 2 mmol/L too low for hours (see the forecasting "
            "results).",
            "The AAPS documentation recommends extended carbs together with SMBs and 'Enable SMB with COB'.",
        ],
    )


def recommendations(
    review: SettingsReview,
    evidence: Evidence,
    facts: LoopFacts,
    profile: ProfileSwitch,
    tables: Tables,
) -> list[Recommendation]:
    """Every recommendation, in the order to try them."""
    basal = review.proposals[review.proposals["setting"] == "basal (U/h)"]
    basal_scale = float((basal["proposed"] / basal["current"]).max())
    return [
        target_recommendation(review, evidence, facts, profile),
        basal_recommendation(review, evidence, facts),
        isf_recommendation(review, evidence, facts),
        carb_ratio_recommendation(review, evidence),
        autosens_recommendation(facts),
        smb_recommendation(facts),
        max_iob_recommendation(facts, profile, basal_scale),
        max_basal_recommendation(facts, profile, basal_scale),
        ecarbs_recommendation(tables, facts),
    ]


def schedule_blocks(schedule: Schedule) -> list[Block]:
    """A profile schedule as blocks that keep their current value."""
    labels = block_labels(schedule)
    return [Block(label[:5], label[6:], value, value, "") for label, (_, value) in zip(labels, schedule, strict=True)]


def current_values(key: str, profile: ProfileSwitch) -> tuple[str | None, list[Block]]:
    """A profile setting's value now, readable, and its blocks; None for settings outside the profile."""
    median = {name: float(np.median([v for _, v in getattr(profile, name)])) for name in ("target_low", "isf")}
    if key == "target":
        return f"{glucose_in_mmol(median['target_low'], profile):.1f} mmol/L", []
    if key == "isf":
        return f"{glucose_in_mmol(median['isf'], profile):.1f} mmol/L per U", []
    if key in ("basal", "carb_ratio"):
        blocks = schedule_blocks(profile.basal if key == "basal" else profile.carb_ratio)
        return block_summary(blocks, "U/h" if key == "basal" else "g/U")[0], blocks
    return None, []


def waiting(recommendation: Recommendation, profile: ProfileSwitch, changed: str, ready: str) -> Recommendation:
    """A recommendation held back because the settings changed too recently to judge.

    Recommending from the data before the change would repeat the advice that led to it, or judge a setup that no longer
    runs, so the page shows the current values and when it can judge them.
    """
    current, blocks = current_values(recommendation.key, profile)
    return dataclasses.replace(
        recommendation,
        current=current or recommendation.current,
        recommended="not enough data yet",
        status="wait",
        confidence="low",
        summary=(
            f"The settings changed on {changed}, too recently to tell whether this one should change. There is not "
            f"yet enough data under the new settings: recommendations return after {ready}."
        ),
        reasons=[],
        cases=[],
        blocks=blocks,
    )


def latest_configuration(devicestatus: list[Document]) -> Document:
    """The newest AAPS configuration snapshot uploaded with a loop run (algorithm, limits, version)."""
    for status in reversed(devicestatus):
        configuration = status.get("configuration")
        if isinstance(configuration, dict) and "sensitivityConfiguration" in configuration:
            return configuration
    return {}


def latest_number(devicestatus: list[Document], pattern: str) -> float:
    """The newest number matching a regex in a loop run's text: its reason, console log and errors, one per line."""
    regex = re.compile(pattern)
    for status in reversed(devicestatus[-2000:]):
        suggested: Document = (status.get("openaps") or {}).get("suggested") or {}
        lines = [
            suggested.get("reason") or "",
            *(suggested.get("consoleLog") or []),
            *(suggested.get("consoleError") or []),
        ]
        found = regex.search("\n".join(str(line) for line in lines))
        if found:
            return float(found.group(1))
    return float("nan")


def first_known(*values: float) -> float:
    """The first value that is not NaN, or NaN."""
    return next((v for v in values if not np.isnan(v)), float("nan"))


def loop_facts(tables: Tables, devicestatus: list[Document], lows: pd.DataFrame, smb_blocked: bool) -> LoopFacts:
    """The loop-wide numbers, from the tables and AAPS's own configuration snapshots."""
    days = (tables.cgm["time"].max() - tables.cgm["time"].min()).total_seconds() / 86400
    basal_u = float((tables.basal["delivered"] / 60).sum())
    scheduled_u = float((tables.basal["scheduled"] / 60).sum())
    bolus_u = float(tables.treatments["insulin"].sum())
    bg = tables.cgm["bg"]
    ratio = tables.loops["sensitivity_ratio"].dropna()
    configuration = latest_configuration(devicestatus)
    sensitivity = configuration.get("sensitivityConfiguration", {})
    limits = (float(sensitivity.get("autosens_min", np.nan)), float(sensitivity.get("autosens_max", np.nan)))
    # The fork's PREFS line records the limits on every loop run; oref's own text only names them when it hits them.
    max_safe_basal = first_known(
        latest_number(devicestatus, r"PREFS v1 [^\n]*max_basal_setting=([0-9.]+)"),
        latest_number(devicestatus, r"maxSafeBasal: ([0-9.]+)"),
    )
    max_iob = first_known(
        latest_number(devicestatus, r"PREFS v1 [^\n]*max_iob_setting=([0-9.]+)"),
        latest_number(devicestatus, r"max_iob ([0-9.]+)"),
    )
    at_low = pd.merge_asof(
        lows[["start"]].sort_values("start"),
        tables.loops[["t0", "sensitivity_ratio"]].sort_values("t0"),
        left_on="start",
        right_on="t0",
    )["sensitivity_ratio"]
    meal_boluses = tables.treatments.loc[tables.treatments["event_type"] == "Meal Bolus", "insulin"]
    return LoopFacts(
        days=days,
        tdd=(basal_u + bolus_u) / days,
        basal_share=basal_u / (basal_u + bolus_u),
        scheduled_share=scheduled_u / (basal_u + bolus_u),
        time_in_range=float(((bg >= LOW) & (bg <= HIGH)).mean()),
        time_below=float((bg < LOW).mean()),
        time_very_low=float((bg < 3.0).mean()),
        autosens_median=float(ratio.median()),
        autosens_at_cap=float((ratio >= limits[1] - 1e-9).mean()),
        autosens_limits=limits,
        autosens_at_lows=float(at_low.median()),
        max_safe_basal=max_safe_basal,
        max_iob=max_iob,
        at_max_basal=float((tables.loops["enacted_rate"] >= 0.95 * max_safe_basal).mean()),
        iob_over_max=float((tables.loops["iob"] > max_iob).mean()),
        smb_blocked=smb_blocked,
        mean_meal_bolus=float(meal_boluses[meal_boluses > 0].mean()),
        aaps_version=str(configuration.get("version", "unknown")),
    )
