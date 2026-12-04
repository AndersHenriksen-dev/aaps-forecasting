"""The figures that explain the learned models: what they rely on, where they win, and how calibrated they are.

Each function takes results and a theme and returns a figure; aapsml.lib.reporting.figures saves them.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from aapsml.lib.data.basal import ProfileSwitch, local_times
from aapsml.lib.forecasting.importance import SETTINGS as IMPORTANCE
from aapsml.lib.reporting.style import Theme, headline, legend_below_headline, signed
from aapsml.lib.shared.units import HIGH, LOW

LEVEL_EDGES = [0, LOW, 5, 6, 7, 8, HIGH, 13.9, 99]
LEVEL_LABELS = ["< 3.9", "3.9–5", "5–6", "6–7", "7–8", "8–10", "10–13.9", "> 13.9"]
CALIBRATION_BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0001]


def feature_importance(importance: pd.DataFrame, theme: Theme) -> Figure:
    """Rise in 60-minute error when each group of inputs is shuffled."""
    top, second = importance.sort_values("rise", ascending=False)["group"].iloc[:2]
    names = {"CGM history": "glucose history", "AAPS IOB/COB/autosens": "AAPS's insulin and carbs on board"}
    fig, ax = plt.subplots(figsize=(10, 5.2))
    headline(
        fig,
        theme,
        f"The model leans on {names.get(top, top)} first, {names.get(second, second)} second",
        f"How much the {IMPORTANCE.horizon}-minute error rises when one group of inputs is shuffled "
        f"(test weeks; baseline MAE {importance['baseline_mae'].iloc[0]:.2f} mmol/L)",
        1.0,
    )
    ax.barh(
        importance["group"],
        importance["rise"],
        color=theme.model,
        height=0.6,
        xerr=importance["sd"],
        error_kw={"ecolor": theme.ink2, "lw": 1, "capsize": 0},
    )
    for y, (rise, spread) in enumerate(zip(importance["rise"], importance["sd"], strict=True)):
        ax.text(
            max(rise, 0) + spread + 0.008,
            y,
            signed(rise, 2) if abs(rise) >= 0.005 else "0.00",
            va="center",
            fontsize=9.5,
            color=theme.ink,
        )
    ax.set_xlabel("Rise in mean absolute error (mmol/L)")
    ax.grid(axis="y", visible=False)
    return fig


def error_by_level_and_hour(forecasts: pd.DataFrame, switches: list[ProfileSwitch], theme: Theme) -> Figure:
    """60-minute error by the glucose level at the forecast moment, and by local hour."""
    at_60 = forecasts[forecasts["horizon_min"] == 60].copy()
    at_60["level"] = pd.cut(
        at_60["persistence"],
        LEVEL_EDGES,
        right=False,
        labels=LEVEL_LABELS,
    )  # persistence = current reading
    at_60["hour"] = local_times(at_60["t0"], switches).dt.hour.to_numpy()
    fig, (ax_level, ax_hour) = plt.subplots(1, 2, figsize=(12, 5), sharey=True, gridspec_kw={"wspace": 0.08})
    headline(
        fig,
        theme,
        "The model is ahead at every glucose level and every hour, most of all near lows",
        "60-minute forecast error by the glucose level when the forecast was made (left) and by time of day (right), "
        "walk-forward weeks",
        1.15,
    )
    for key, colour in (("AAPS:selected", theme.aaps), ("gbm_full", theme.model)):
        error = (at_60[key] - at_60["actual"]).abs()
        by_level = error.groupby(at_60["level"], observed=False).mean()
        by_hour = error.groupby(at_60["hour"]).mean()
        ax_level.plot(
            range(len(LEVEL_LABELS)),
            by_level.to_numpy(),
            color=colour,
            marker="o",
            ms=7,
            mec=theme.surface,
            mew=2,
        )
        ax_hour.plot(by_hour.index, by_hour.to_numpy(), color=colour, marker="o", ms=5, mec=theme.surface, mew=1.5)
    shares = at_60["level"].value_counts().reindex(LEVEL_LABELS) / len(at_60)
    ax_level.set_xticks(
        range(len(LEVEL_LABELS)),
        [f"{label}\n{share:.0%}" for label, share in shares.items()],
        fontsize=9,
    )
    ax_level.set_xlabel("Glucose when the forecast was made (mmol/L), with the share of forecasts")
    ax_level.set_ylabel("Mean absolute error at 60 min (mmol/L)")
    ax_level.set_ylim(0, None)
    ax_hour.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)], fontsize=9)
    ax_hour.set_xlabel("Time of day")
    legend_below_headline(
        fig,
        [
            Line2D([], [], color=theme.aaps, marker="o", label="AAPS (oref)"),
            Line2D([], [], color=theme.model, marker="o", label="Learned model"),
        ],
        2,
    )
    return fig


def classifier_calibration(probabilities: pd.DataFrame, theme: Theme) -> Figure:
    """Predicted probability of a low against how often one followed."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), sharey=True, gridspec_kw={"wspace": 0.08})
    headline(
        fig,
        theme,
        "The low-glucose probabilities are roughly right, and overconfident above 50%",
        "Calibration of the low-glucose classifier: predicted probability of a low vs how often one followed "
        "(held-out weeks)",
        1.15,
    )
    for ax, window in zip(axes, (30, 60), strict=True):
        rows = probabilities[probabilities["window_min"] == window]
        binned = rows.groupby(pd.cut(rows["p_gbm"], CALIBRATION_BINS, right=False), observed=True).agg(
            predicted=("p_gbm", "mean"),
            observed=("low", "mean"),
            n=("low", "size"),
        )
        ax.plot([0, 1], [0, 1], color=theme.ink2, lw=1)
        ax.text(0.83, 0.88, "perfect", rotation=45, color=theme.ink2, fontsize=9, ha="center")
        ax.plot(binned["predicted"], binned["observed"], color=theme.model, lw=2)
        ax.scatter(
            binned["predicted"],
            binned["observed"],
            s=np.clip(binned["n"] / 8, 15, 300),
            color=theme.model,
            ec=theme.surface,
            lw=1.5,
            zorder=3,
        )
        ax.set_title(f"Low within {window} minutes")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Predicted probability of a low")
    axes[0].set_ylabel("Share of forecasts followed by a low")
    axes[1].text(0.98, 0.04, "dot size = number of forecasts", ha="right", fontsize=8.5, color=theme.muted)
    return fig


def shadow_dosing(summary: pd.DataFrame, decisions: pd.DataFrame, theme: Theme) -> Figure:
    """How the shadow controller's temp basals differ from oref's, overall and before lows and highs."""
    value = summary.set_index("measure")["value"]
    learned = decisions[decisions["controller_used"] == "learned"]
    difference = (learned["learned_rate"] - learned["oref_rate"]).clip(-3, 3)
    fig, (ax_moments, ax_diff) = plt.subplots(
        1,
        2,
        figsize=(12, 5.2),
        gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.25},
    )
    headline(
        fig,
        theme,
        f"In shadow, the learned model would have raised basal ahead of highs {value['  learned above schedule']:.0%} "
        f"of the time, against oref's {value['  oref above schedule']:.0%}",
        f"Every loop run in the test period, decided again by the learned model; nothing was sent to the pump. "
        f"The model decided {value['learned controller decides']:.0%} of them and fell back to oref for the rest",
        1.15,
    )
    groups = ["lowers basal\nbefore a low", "raises basal\nbefore a high"]
    oref = [value["  oref below schedule"], value["  oref above schedule"]]
    model = [value["  learned below schedule"], value["  learned above schedule"]]
    x = np.arange(len(groups))
    for offset, shares, colour in ((-0.18, oref, theme.aaps), (0.18, model, theme.model)):
        ax_moments.bar(x + offset, shares, width=0.34, color=colour, edgecolor=theme.surface, linewidth=2)
        for xi, share in zip(x + offset, shares, strict=True):
            ax_moments.text(xi, share + 0.015, f"{share:.0%}", ha="center", fontsize=9.5, color=theme.ink)
    ax_moments.set_axisbelow(True)
    ax_diff.set_axisbelow(True)
    ax_moments.set_xticks(x, groups)
    ax_moments.set_ylim(0, 1)
    ax_moments.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax_moments.set_ylabel("Share of moments")
    ax_moments.grid(axis="x", visible=False)
    ax_diff.hist(difference, bins=np.arange(-3, 3.01, 0.25), color=theme.model, edgecolor=theme.surface, linewidth=1)
    ax_diff.axvline(0, color=theme.ink2, lw=1)
    ax_diff.set_xlabel("Learned minus oref temp basal (U/h; outer bars hold everything beyond ±3)")
    ax_diff.set_ylabel("Loop runs")
    ax_diff.grid(axis="x", visible=False)
    legend_below_headline(
        fig,
        [
            Line2D([], [], color=theme.aaps, lw=8, label="AAPS (oref)"),
            Line2D([], [], color=theme.model, lw=8, label="learned model, in shadow"),
        ],
        columns=2,
    )
    return fig
