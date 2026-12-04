"""Render every figure in both themes from the saved tables and reports.

Light figures go to the figures folder (for the README), dark ones to its "dark" subfolder (for dark sites).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from aapsml.lib.data.basal import ProfileSwitch, profile_switches
from aapsml.lib.data.tables import Tables, read_raw, read_tables
from aapsml.lib.reporting import data_figures, model_figures, result_figures
from aapsml.lib.reporting.style import SETTINGS as STYLE
from aapsml.lib.reporting.style import Theme, ThemeName, rc_params


@dataclass(frozen=True)
class FigureInputs:
    """Everything the figures are drawn from."""

    tables: Tables
    switches: list[ProfileSwitch]
    walkforward_forecasts: pd.DataFrame
    walkforward_summary: pd.DataFrame
    walkforward_folds: pd.DataFrame
    carb_errors_by_time: pd.DataFrame
    low_probabilities: pd.DataFrame
    importance: pd.DataFrame
    settings_evidence: pd.DataFrame
    settings_proposals: pd.DataFrame
    shadow_summary: pd.DataFrame
    shadow_decisions: pd.DataFrame


def figure_makers(inputs: FigureInputs, dark: bool) -> dict[str, Callable[[Theme], Figure]]:
    """Each figure's file name and how to draw it in a given theme."""
    i = inputs
    return {
        "01_day_in_the_data": lambda t: result_figures.day_in_the_data(i.tables, i.switches, t),
        "02_error_by_horizon": lambda t: result_figures.error_by_horizon(i.walkforward_summary, t),
        "03_weekly_walkforward": lambda t: result_figures.weekly_walkforward(i.walkforward_folds, t),
        "04_forecast_vs_actual": lambda t: result_figures.forecast_vs_actual(i.walkforward_forecasts, t, dark),
        "05_bias_after_carbs": lambda t: result_figures.bias_after_carbs(i.carb_errors_by_time, t),
        "06_low_warnings": lambda t: result_figures.low_warnings(i.low_probabilities, t),
        "07_biggest_disagreements": lambda t: result_figures.biggest_disagreements(
            i.walkforward_forecasts,
            i.tables,
            i.switches,
            t,
        ),
        "08_glucose_profile": lambda t: data_figures.glucose_profile(i.tables.cgm, i.switches, t),
        "09_time_in_range": lambda t: data_figures.time_in_range(i.tables.cgm, i.switches, t),
        "10_glucose_heatmap": lambda t: data_figures.glucose_heatmap(i.tables.cgm, i.switches, t),
        "11_rate_of_change": lambda t: data_figures.rate_of_change(i.tables.cgm, t),
        "12_insulin_delivery": lambda t: data_figures.insulin_delivery(i.tables, i.switches, t),
        "13_carb_entries": lambda t: data_figures.carb_entries(i.tables.treatments, i.switches, t),
        "14_feature_importance": lambda t: model_figures.feature_importance(i.importance, t),
        "15_error_by_level_and_hour": lambda t: model_figures.error_by_level_and_hour(
            i.walkforward_forecasts,
            i.switches,
            t,
        ),
        "16_low_classifier_calibration": lambda t: model_figures.classifier_calibration(i.low_probabilities, t),
        "17_profile_against_need": lambda t: data_figures.profile_against_need(
            i.settings_evidence,
            i.settings_proposals,
            t,
        ),
        "18_shadow_dosing": lambda t: model_figures.shadow_dosing(i.shadow_summary, i.shadow_decisions, t),
    }


def render_theme(inputs: FigureInputs, theme_name: ThemeName, out_dir: Path) -> list[Path]:
    """Draw and save every figure in one theme."""
    theme = STYLE.themes[theme_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    with plt.rc_context():
        plt.rcParams.update(rc_params(theme))
        for name, make in figure_makers(inputs, dark=theme_name == "dark").items():
            fig = make(theme)
            path = out_dir / f"{name}.png"
            fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            saved.append(path)
    return saved


def read_figure_inputs(raw_dir: Path, processed_dir: Path, reports_dir: Path) -> FigureInputs:
    """Load the tables and every report the figures use."""
    return FigureInputs(
        tables=read_tables(processed_dir),
        switches=profile_switches(read_raw(raw_dir, "treatments")),
        walkforward_forecasts=pd.read_parquet(reports_dir / "walkforward_predictions.parquet"),
        walkforward_summary=pd.read_csv(reports_dir / "walkforward_summary.csv"),
        walkforward_folds=pd.read_csv(reports_dir / "walkforward_folds.csv"),
        carb_errors_by_time=pd.read_csv(reports_dir / "carb_errors_by_time_60min.csv").set_index(
            ["category", "since_start"],
        ),
        low_probabilities=pd.read_parquet(reports_dir / "lows_scores.parquet"),
        importance=pd.read_csv(reports_dir / "feature_importance.csv"),
        settings_evidence=pd.read_csv(reports_dir / "settings_evidence_by_hour.csv", index_col="hour"),
        settings_proposals=pd.read_csv(reports_dir / "settings_proposals.csv"),
        shadow_summary=pd.read_csv(reports_dir / "shadow_summary.csv"),
        shadow_decisions=pd.read_parquet(reports_dir / "shadow_decisions.parquet"),
    )


def render_figures(raw_dir: Path, processed_dir: Path, reports_dir: Path, figures_dir: Path) -> list[Path]:
    """Render every figure in the light theme to the figures folder and the dark theme to its dark subfolder."""
    inputs = read_figure_inputs(raw_dir, processed_dir, reports_dir)
    return render_theme(inputs, "light", figures_dir) + render_theme(inputs, "dark", figures_dir / "dark")
