"""AAPS's own forecast: which of oref's curves counts as its prediction.

oref publishes up to four curves (IOB, COB, UAM, ZT) but no single forecast. The convention here: at each horizon, the
COB curve when carbs are on board and the curve reaches that far, else the UAM curve, else the IOB curve. Every
comparison with AAPS uses this one definition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def selected_forecast(predictions: pd.DataFrame, loops: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Oref's selected forecast at each horizon: columns t0, horizon_min, selected, IOB (all curves' points kept)."""
    points = predictions[predictions["horizon_min"].isin(horizons)]
    wide = points.pivot_table(index=["t0", "horizon_min"], columns="curve", values="pred").reset_index()
    for curve in ("IOB", "COB", "UAM"):
        if curve not in wide:
            wide[curve] = np.nan
    wide = wide.merge(loops[["t0", "cob"]], on="t0", how="left")
    carbs_on_board = (wide["cob"].fillna(0) > 0) & wide["COB"].notna()
    wide["selected"] = np.where(carbs_on_board, wide["COB"], np.where(wide["UAM"].notna(), wide["UAM"], wide["IOB"]))
    return wide[["t0", "horizon_min", "selected", "IOB"]]


def selected_forecast_wide(predictions: pd.DataFrame, loops: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """One row per loop run: aaps_selected_<h> and aaps_iob_<h> for each horizon."""
    long = selected_forecast(predictions, loops, horizons)
    selected = long.pivot(index="t0", columns="horizon_min", values="selected").add_prefix("aaps_selected_")
    iob = long.pivot(index="t0", columns="horizon_min", values="IOB").add_prefix("aaps_iob_")
    return pd.concat([selected, iob], axis=1).reset_index()


def selected_minimum(predictions: pd.DataFrame, loops: pd.DataFrame, window_min: int, step_min: int) -> pd.DataFrame:
    """Per loop run: the lowest point of the selected forecast, and of any curve, within (t0, t0 + window]."""
    horizons = list(range(step_min, window_min + 1, step_min))
    selected = selected_forecast(predictions, loops, horizons).groupby("t0")["selected"].min()
    in_window = predictions[(predictions["horizon_min"] > 0) & (predictions["horizon_min"] <= window_min)]
    any_curve = in_window.groupby("t0")["pred"].min()
    return pd.DataFrame({"selected_min": selected, "any_curve_min": any_curve}).rename_axis("t0").reset_index()
