"""Shadow-mode insulin decisions from the learned forecast, with fallback to oref, compared with what AAPS did.

NOTHING HERE CONTROLS A PUMP. There is no pump interface in this project. The shadow controller works out, for every
past loop run in the test period, the temp basal it would have set, and compares it with the temp basal AAPS set.

The learned controller uses oref's own rules on the learned forecast instead of oref's curves:
- zero temp if the low-percentile forecast within the guard window falls below oref's safety threshold,
  target - 0.5 x (target - 2.2 mmol/L);
- otherwise insulin required = (forecast at the longest horizon - target) / effective ISF, given as a temp basal over
  the decision interval on top of the scheduled basal, within the maximum basal; no basal above the schedule once IOB
  is at the maximum.

A fallback layer hands each decision back to oref, and says why, when:
- the controller is switched to "oref" in the config (the kill switch);
- the latest reading is too old or the CGM history has gaps;
- a forecast is outside physiological limits;
- the model's own 30-minute forecasts over the recent hours were too inaccurate.

The forecasts are learned from closed-loop data, so they predict glucose given that AAPS keeps dosing as it did. They
say nothing about what glucose would do under different doses, so this comparison shows where and how the decisions
would differ, not that they would be safer. That would need a simulator or a supervised trial.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingRegressor

from aapsml.lib.data.basal import ProfileSwitch, isf_at, profile_switches
from aapsml.lib.data.tables import Tables, read_raw, read_tables
from aapsml.lib.forecasting.features import LAG_COLUMNS, TOLERANCE, features_from_tables
from aapsml.lib.forecasting.lows import model_inputs
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from aapsml.lib.forecasting.models import chronological_split, make_gbm
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import NS_PER_MINUTE, match_asof, to_ns, values_at
from aapsml.lib.shared.units import HIGH, LOW


class ShadowSettings(BaseModel):
    """Which controller decides, its limits, and when it falls back to oref. Match the limits to AAPS's own settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    controller: Literal["learned", "oref"]
    decision_interval_min: int = Field(gt=0)
    max_basal_u_per_h: float = Field(gt=0)
    max_iob_u: float = Field(gt=0)
    safety_floor_mmol: float = Field(gt=0)
    guard_quantile: float = Field(gt=0, lt=0.5)
    guard_horizons: list[int]
    max_reading_age_min: float = Field(gt=0)
    plausible_mmol: tuple[float, float]
    recent_hours: float = Field(gt=0)
    max_recent_mae: float = Field(gt=0)
    min_recent_forecasts: int = Field(gt=0)
    agree_within_u_per_h: float = Field(gt=0)
    max_smb_basal_minutes: float = Field(gt=0)
    smb_fraction: float = Field(gt=0, le=1)
    smb_increment: float = Field(gt=0)
    smb_guard_margin_mmol: float = Field(ge=0)


SETTINGS = config_for(__name__, ShadowSettings)


@dataclass(frozen=True)
class ShadowRun:
    """Every shadow decision, and the comparison with AAPS."""

    decisions: pd.DataFrame
    summary: pd.DataFrame


def safety_threshold(target: np.ndarray) -> np.ndarray:
    """Oref's low guard: halfway between the target and the floor."""
    floor = SETTINGS.safety_floor_mmol
    threshold: np.ndarray = target - 0.5 * (target - floor)
    return threshold


def learned_rates(forecasts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The learned controller's temp basal (U/h) and whether it chose a zero temp for safety."""
    target = forecasts["target_bg"].to_numpy(dtype=float)
    guard_low = forecasts[[f"low_{h}" for h in SETTINGS.guard_horizons]].min(axis=1).to_numpy()
    suspend = guard_low < safety_threshold(target)
    eventual = forecasts[f"forecast_{max(MODELS.horizons)}"].to_numpy()
    insulin_required = (eventual - target) / forecasts["effective_isf"].to_numpy()
    rate = forecasts["scheduled"].to_numpy() + insulin_required * 60 / SETTINGS.decision_interval_min
    rate = np.clip(rate, 0, SETTINGS.max_basal_u_per_h)
    at_max_iob = forecasts["iob"].to_numpy() >= SETTINGS.max_iob_u
    rate = np.where(at_max_iob, np.minimum(rate, forecasts["scheduled"].to_numpy()), rate)
    return np.where(suspend, 0.0, rate), suspend


def learned_smbs(forecasts: pd.DataFrame) -> np.ndarray:
    """The SMB (U) the learned controller would give, sized by oref's own SMB rules and guarded more strictly.

    A fraction of the insulin the learned forecast says is needed, at most the configured minutes of scheduled basal
    and never past max IOB, rounded down to the pump's bolus step. An SMB adds insulin faster than a temp basal can
    take it back, so it is only given when the cautious (low-percentile) forecasts at every guard horizon stay at
    least the configured margin above target. On the 2026 data a margin of 0.5 mmol/L left no SMB in the hour before
    a low, where a guard at the low threshold alone gave one in 22% of those moments.
    """
    target = forecasts["target_bg"].to_numpy(dtype=float)
    eventual = forecasts[f"forecast_{max(MODELS.horizons)}"].to_numpy()
    insulin_required = (eventual - target) / forecasts["effective_isf"].to_numpy()
    largest = forecasts["scheduled"].to_numpy() * SETTINGS.max_smb_basal_minutes / 60
    headroom = np.maximum(SETTINGS.max_iob_u - forecasts["iob"].to_numpy(), 0.0)
    wanted = np.minimum(np.minimum(insulin_required * SETTINGS.smb_fraction, largest), headroom)
    steps = np.floor(np.maximum(wanted, 0.0) / SETTINGS.smb_increment + 1e-9)
    cautious = forecasts[[f"low_{h}" for h in SETTINGS.guard_horizons]].min(axis=1).to_numpy()
    allowed = cautious >= target + SETTINGS.smb_guard_margin_mmol
    return np.where(allowed, steps * SETTINGS.smb_increment, 0.0)


def fallback_reasons(forecasts: pd.DataFrame) -> np.ndarray:
    """Why each decision falls back to oref, or an empty string when the learned controller may decide."""
    low, high = SETTINGS.plausible_mmol
    point = forecasts[[c for c in forecasts.columns if c.startswith("forecast_")]]
    checks = [
        (np.full(len(forecasts), SETTINGS.controller == "oref"), "controller switched to oref"),
        (forecasts["lag0_age_min"].to_numpy() > SETTINGS.max_reading_age_min, "latest reading too old"),
        (forecasts[LAG_COLUMNS].isna().any(axis=1).to_numpy(), "gaps in CGM history"),
        (((point < low) | (point > high)).any(axis=1).to_numpy(), "forecast outside physiological limits"),
        ((forecasts["recent_mae"] > SETTINGS.max_recent_mae).to_numpy(), "recent forecasts too inaccurate"),
        (forecasts["recent_n"].to_numpy() < SETTINGS.min_recent_forecasts, "too few recent forecasts to judge"),
    ]
    reasons = np.full(len(forecasts), "", dtype=object)
    for failed, reason in reversed(checks):  # the first failing check in the list is the one reported
        reasons = np.where(failed, reason, reasons)
    return reasons


def recent_accuracy(t0: pd.Series, forecast_30: np.ndarray, cgm: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per decision: MAE and count of the model's own 30-minute forecasts whose outcome was known recently."""
    made_at = to_ns(t0)
    outcome = values_at(t0 + pd.Timedelta(minutes=30), cgm, TOLERANCE)
    error = np.abs(forecast_30 - outcome)
    known_at = made_at + 30 * NS_PER_MINUTE
    order = np.argsort(known_at)
    known_sorted, error_sorted = known_at[order], np.nan_to_num(error[order])
    present = np.concatenate([[0], np.cumsum(np.isfinite(error[order]))])
    total = np.concatenate([[0.0], np.cumsum(error_sorted)])
    last = np.searchsorted(known_sorted, made_at, side="right")
    first = np.searchsorted(known_sorted, made_at - int(SETTINGS.recent_hours * 60) * NS_PER_MINUTE, side="right")
    n = present[last] - present[first]
    return np.where(n > 0, (total[last] - total[first]) / np.maximum(n, 1), np.nan), n


def fit_models(train: pd.DataFrame, inputs: list[str]) -> dict[str, HistGradientBoostingRegressor]:
    """The controller's models, each predicting the change from the latest reading.

    A point forecast per horizon (`forecast_<h>`) and a low-percentile forecast per guard horizon (`low_<h>`).
    """
    models = {}
    for horizon in MODELS.horizons:
        fit = train.dropna(subset=[f"target_{horizon}"])
        change = fit[f"target_{horizon}"] - fit["lag_0"]
        models[f"forecast_{horizon}"] = make_gbm().fit(fit[inputs], change)
        if horizon in SETTINGS.guard_horizons:
            low = make_gbm(loss="quantile", quantile=SETTINGS.guard_quantile)
            models[f"low_{horizon}"] = low.fit(fit[inputs], change)
    return models


def forecast_rows(
    rows: pd.DataFrame,
    inputs: list[str],
    models: dict[str, HistGradientBoostingRegressor],
) -> pd.DataFrame:
    """The state the controller reads at each row (LAG_COLUMNS holds lag_0) and every model's glucose forecast."""
    out = rows[["t0", "lag0_age_min", "iob", "target_bg", "sensitivity_ratio", *LAG_COLUMNS]].copy()
    for name, model in models.items():
        out[name] = rows["lag_0"] + model.predict(rows[inputs])
    return out.reset_index(drop=True)


def forecast_test_period(features: pd.DataFrame) -> pd.DataFrame:
    """Point forecasts at every horizon and low-percentile forecasts at the guard horizons, for the test period."""
    inputs = model_inputs(features)
    train, test = chronological_split(features, MODELS.test_fraction, max(MODELS.horizons))
    return forecast_rows(test, inputs, fit_models(train, inputs))


def add_context(forecasts: pd.DataFrame, tables: Tables, switches: list[ProfileSwitch]) -> pd.DataFrame:
    """Scheduled basal, effective ISF, oref's own decision, recent accuracy and what glucose did next."""
    out = forecasts.copy()
    out["scheduled"] = match_asof(
        out["t0"].dt.floor("min"),
        tables.basal,
        "time",
        ["scheduled"],
        "backward",
        pd.Timedelta(minutes=1),
    )["scheduled"].to_numpy()
    out["effective_isf"] = isf_at(out["t0"], switches) / out["sensitivity_ratio"].fillna(1).to_numpy()
    decision = match_asof(out["t0"], tables.loops, "t0", ["suggested_rate"], "backward", pd.Timedelta(seconds=1))
    # oref keeps the running temp basal when it suggests no change; that is the scheduled basal for this comparison.
    out["oref_rate"] = decision["suggested_rate"].fillna(out["scheduled"]).to_numpy()
    out["recent_mae"], out["recent_n"] = recent_accuracy(out["t0"], out["forecast_30"].to_numpy(), tables.cgm)
    future = np.column_stack(
        [values_at(out["t0"] + pd.Timedelta(minutes=m), tables.cgm, TOLERANCE) for m in range(5, 121, 5)],
    )
    out["min_next_60"] = np.nanmin(np.where(np.isfinite(future[:, :12]), future[:, :12], np.inf), axis=1)
    out["max_next_120"] = np.nanmax(np.where(np.isfinite(future), future, -np.inf), axis=1)
    return out


def decide(context: pd.DataFrame) -> pd.DataFrame:
    """The learned decision, the fallback reason, and the decision that would be used."""
    learned, suspended = learned_rates(context)
    reasons = fallback_reasons(context)
    use_learned = reasons == ""
    return context.assign(
        learned_rate=learned,
        learned_smb=learned_smbs(context),
        learned_suspends=suspended,
        fallback_reason=np.where(use_learned, "", reasons),
        controller_used=np.where(use_learned, "learned", "oref"),
        chosen_rate=np.where(use_learned, learned, context["oref_rate"].to_numpy()),
    )


def compare_with_aaps(decisions: pd.DataFrame) -> pd.DataFrame:
    """How often the learned controller decides, how close it is to oref, and how each reacts before lows and highs."""
    learned = decisions[decisions["controller_used"] == "learned"]
    before_low = decisions[(decisions["min_next_60"] < LOW) & (decisions["lag_0"] >= LOW)]
    before_high = decisions[(decisions["max_next_120"] > HIGH) & (decisions["lag_0"] <= HIGH)]

    def below_schedule(rows: pd.DataFrame, rate: str) -> float:
        return float((rows[rate] < rows["scheduled"] - 0.05).mean())

    def above_schedule(rows: pd.DataFrame, rate: str) -> float:
        return float((rows[rate] > rows["scheduled"] + 0.05).mean())

    rows = [
        ("decisions", "all loop runs in the test period", len(decisions)),
        ("learned controller decides", "share of decisions", (decisions["controller_used"] == "learned").mean()),
        *[
            (f"fallback: {r}", "share of decisions", (decisions["fallback_reason"] == r).mean())
            for r in sorted(decisions["fallback_reason"].unique())
            if r
        ],
        (
            "agrees with oref",
            f"within {SETTINGS.agree_within_u_per_h} U/h, when learned decides",
            (abs(learned["learned_rate"] - learned["oref_rate"]) <= SETTINGS.agree_within_u_per_h).mean(),
        ),
        ("mean temp basal, oref", "U/h", decisions["oref_rate"].mean()),
        ("mean temp basal, learned", "U/h, when learned decides", learned["learned_rate"].mean()),
        ("learned would give an SMB", "share of decisions, when learned decides", (learned["learned_smb"] > 0).mean()),
        (
            "mean learned SMB",
            "U, when it would give one",
            learned.loc[learned["learned_smb"] > 0, "learned_smb"].mean(),
        ),
        ("before a low within 60 min", "moments not yet low", len(before_low)),
        ("  oref below schedule", "share of those moments", below_schedule(before_low, "oref_rate")),
        ("  learned below schedule", "share of those moments", below_schedule(before_low, "learned_rate")),
        ("  learned would give an SMB", "share of those moments", (before_low["learned_smb"] > 0).mean()),
        ("before a high within 120 min", "moments not yet high", len(before_high)),
        ("  oref above schedule", "share of those moments", above_schedule(before_high, "oref_rate")),
        ("  learned above schedule", "share of those moments", above_schedule(before_high, "learned_rate")),
        ("  learned would give an SMB", "share of those moments", (before_high["learned_smb"] > 0).mean()),
    ]
    return pd.DataFrame(rows, columns=["measure", "unit", "value"]).round(3)


def shadow_run(tables: Tables, switches: list[ProfileSwitch]) -> ShadowRun:
    """Forecast the test period, decide every loop run in shadow and compare with AAPS."""
    forecasts = forecast_test_period(features_from_tables(tables, MODELS.horizons))
    decisions = decide(add_context(forecasts, tables, switches))
    return ShadowRun(decisions, compare_with_aaps(decisions))


def run_shadow(raw_dir: Path, processed_dir: Path, reports_dir: Path) -> ShadowRun:
    """Read the data, run the shadow controller over the test period and save the comparison."""
    run = shadow_run(read_tables(processed_dir), profile_switches(read_raw(raw_dir, "treatments")))
    reports_dir.mkdir(parents=True, exist_ok=True)
    run.summary.to_csv(reports_dir / "shadow_summary.csv", index=False)
    run.decisions.to_parquet(reports_dir / "shadow_decisions.parquet", index=False)
    return run
