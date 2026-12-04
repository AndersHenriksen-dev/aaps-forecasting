"""Rerun every analysis on the current data, refresh the figures and log the headline metrics over time.

Each run appends one row to `<reports>/history.csv`, so the effect of more data on the results stays visible.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from aapsml.lib.data.tables import read_tables
from aapsml.lib.dosing.shadow import run_shadow
from aapsml.lib.forecasting.baseline import run_baseline
from aapsml.lib.forecasting.carbs import run_carb_analysis
from aapsml.lib.forecasting.importance import run_importance
from aapsml.lib.forecasting.lows import run_lows
from aapsml.lib.forecasting.models import run_model_comparison
from aapsml.lib.forecasting.walkforward import run_walkforward
from aapsml.lib.reporting.figures import render_figures
from aapsml.lib.settings.proposals import run_settings_review
from aapsml.lib.shared.paths import Paths


def headline_metrics(
    summary: pd.DataFrame,
    sequence_scores: pd.DataFrame | None,
    shadow_summary: pd.DataFrame,
    cgm: pd.DataFrame,
    run_time: datetime,
) -> dict[str, object]:
    """One history row: when, on which data, and the walk-forward, sequence and shadow results that matter most."""
    s = summary.set_index(["task", "method"])["mean"]
    row: dict[str, object] = {
        "run": f"{run_time:%Y-%m-%d %H:%M}",
        "data_from": f"{cgm['time'].min():%Y-%m-%d}",
        "data_to": f"{cgm['time'].max():%Y-%m-%d}",
        "wf_folds": int(
            summary.loc[(summary["task"] == "forecast 60 min") & (summary["method"] == "gbm_full"), "folds"].iloc[0],
        ),
    }
    for horizon in (30, 60, 120):
        row[f"wf_MAE{horizon}_gbm"] = s[(f"forecast {horizon} min", "gbm_full")]
        row[f"wf_MAE{horizon}_AAPS"] = s[(f"forecast {horizon} min", "AAPS:selected")]
    for window in (30, 60):
        task = f"low within {window} min (not low now)"
        row[f"wf_PRAUC_onset{window}_clf"] = s[(task, "onset classifier")]
        row[f"wf_PRAUC_onset{window}_AAPS"] = s[(task, "AAPS selected curve")]
    shadow = shadow_summary.set_index("measure")["value"]
    row["shadow_learned_share"] = shadow["learned controller decides"]
    row["shadow_agrees_with_oref"] = shadow["agrees with oref"]
    if sequence_scores is not None:
        row["split_MAE60_gru"] = sequence_scores.loc[(60, "gru"), "MAE"]
        row["split_MAE60_tcn"] = sequence_scores.loc[(60, "tcn"), "MAE"]
    return row


def append_history(history_path: Path, row: dict[str, object]) -> None:
    """Add a row to the history file, creating it on the first run."""
    new = pd.DataFrame([row])
    history = pd.concat([pd.read_csv(history_path), new], ignore_index=True) if history_path.exists() else new
    history.round(3).to_csv(history_path, index=False)


def retrain(paths: Paths, with_sequence: bool, run_time: datetime) -> dict[str, object]:
    """Rerun every analysis, the settings review and the shadow controller, refresh figures and log headline metrics."""
    run_model_comparison(paths.processed, paths.reports)
    run_baseline(paths.processed, paths.reports)
    run_lows(paths.processed, paths.reports)
    walkforward = run_walkforward(paths.processed, paths.reports)
    run_carb_analysis(paths.processed, paths.reports)
    run_importance(paths.processed, paths.reports)
    sequence = None
    if with_sequence:
        from aapsml.lib.forecasting.sequence import run_sequence_comparison  # needs the optional torch

        sequence = run_sequence_comparison(paths.processed, paths.reports).scores
    run_settings_review(paths.raw, paths.processed, paths.reports)
    shadow = run_shadow(paths.raw, paths.processed, paths.reports)
    render_figures(paths.raw, paths.processed, paths.reports, paths.figures)
    tables = read_tables(paths.processed)
    row = headline_metrics(walkforward.summary.reset_index(), sequence, shadow.summary, tables.cgm, run_time)
    append_history(paths.reports / "history.csv", row)
    return row
