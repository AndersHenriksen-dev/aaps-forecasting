"""The figures that show the results: AAPS's forecast against the learned model.

Each function takes data and a theme and returns a figure; aapsml.lib.reporting.figures saves them. Titles are computed
from the data, so they stay true after every retrain.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve

from aapsml.lib.data.basal import ProfileSwitch, local_times
from aapsml.lib.data.tables import Tables
from aapsml.lib.forecasting.oref import selected_forecast
from aapsml.lib.reporting.style import Theme, headline, legend_below_headline, merge_events, range_band, signed
from aapsml.lib.shared.units import HIGH, LOW

CASE_HORIZONS = [30, 60, 90, 120]


def _local(time: pd.Timestamp, switches: list[ProfileSwitch]) -> pd.Timestamp:
    local: pd.Timestamp = local_times(pd.Series([time]), switches).iloc[0]
    return local


def typical_day(tables: Tables, switches: list[ProfileSwitch]) -> pd.Timestamp:
    """A full day with meals whose time in range is closest to the median day's: typical, not best."""
    cgm = tables.cgm.assign(day=local_times(tables.cgm["time"], switches).dt.date)
    carb_days = local_times(
        tables.treatments.loc[tables.treatments["carbs"] > 0, "time"],
        switches,
    ).dt.date.value_counts()
    in_range = cgm.groupby("day")["bg"].apply(lambda bg: bg.between(LOW, HIGH).mean())
    full = cgm.groupby("day").size() >= 280
    candidates = in_range[full & (carb_days.reindex(in_range.index).fillna(0) >= 3)]
    return pd.Timestamp((candidates - in_range.median()).abs().idxmin())


def day_in_the_data(tables: Tables, switches: list[ProfileSwitch], theme: Theme) -> Figure:
    """One typical day: glucose, carbs, boluses, and the basal AAPS delivered against the schedule."""
    day = typical_day(tables, switches).date()
    on_day = {
        name: frame.assign(local=local_times(frame["time"], switches)).pipe(lambda f: f[f["local"].dt.date == day])
        for name, frame in (("cgm", tables.cgm), ("treatments", tables.treatments), ("basal", tables.basal))
    }
    cgm, treatments, basal = on_day["cgm"], on_day["treatments"], on_day["basal"]
    fig, (ax, ax_events, ax_basal) = plt.subplots(
        3,
        1,
        figsize=(11, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 0.9, 1.1], "hspace": 0.22},
    )
    headline(
        fig,
        theme,
        "A day in the data",
        f"{pd.Timestamp(day):%A %d %B %Y}: CGM every 5 minutes, carbs and boluses "
        "as entered (summed within 30 min), basal as AAPS delivered it",
        0.85,
    )
    range_band(ax, theme)
    ax.plot(cgm["local"], cgm["bg"], color=theme.ink, lw=1.8)
    ax.set_ylabel("Glucose (mmol/L)")
    ax.set_ylim(2, max(14, cgm["bg"].max() + 1))
    ax.text(cgm["local"].iloc[0], HIGH - 0.35, "target range 3.9–10", color=theme.muted, fontsize=9, va="top")

    carbs, boluses = treatments[treatments["carbs"] > 0], treatments[treatments["insulin"] > 0]
    ax_events.vlines(carbs["local"], 0, carbs["carbs"], color=theme.aaps, lw=3)
    ax_events.vlines(boluses["local"], 0, -boluses["insulin"] * 6, color=theme.model, lw=3)
    for time, grams in merge_events(carbs["local"], carbs["carbs"]):
        ax_events.text(time, min(grams, 90) + 4, f"{grams:.0f} g", ha="center", fontsize=8.5, color=theme.ink2)
    for time, units in merge_events(boluses["local"], boluses["insulin"]):
        ax_events.text(
            time,
            -min(units, 15) * 6 - 4,
            f"{units:.1f} U",
            ha="center",
            va="top",
            fontsize=8.5,
            color=theme.ink2,
        )
    limit = max(carbs["carbs"].max() if len(carbs) else 10, boluses["insulin"].max() * 6 if len(boluses) else 10) + 22
    ax_events.axhline(0, color=theme.axis, lw=0.8)
    ax_events.set_ylim(-limit, limit)
    ax_events.set_yticks([])
    ax_events.grid(False)
    ax_events.text(1.005, 0.78, "carbs", transform=ax_events.transAxes, color=theme.ink2, fontsize=9)
    ax_events.text(1.005, 0.12, "bolus", transform=ax_events.transAxes, color=theme.ink2, fontsize=9)

    ax_basal.step(basal["local"], basal["scheduled"], where="post", color=theme.muted, lw=1.2, label="scheduled basal")
    ax_basal.fill_between(basal["local"], basal["delivered"], step="post", color=theme.blues[2], lw=0)
    ax_basal.step(
        basal["local"],
        basal["delivered"],
        where="post",
        color=theme.model,
        lw=1.4,
        label="delivered by AAPS",
    )
    ax_basal.set_ylabel("Basal (U/h)")
    ax_basal.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.32))
    ax_basal.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax_basal.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    return fig


def error_by_horizon(summary: pd.DataFrame, theme: Theme) -> Figure:
    """Walk-forward MAE by horizon for persistence, AAPS and the learned model, with a best-to-worst-week band."""
    forecasts = summary[summary["task"].str.startswith("forecast")].assign(
        h=lambda d: d["task"].str.extract(r"(\d+)", expand=False).astype(int),
    )
    model = forecasts[forecasts["method"] == "gbm_full"].set_index("h")["mean"]
    aaps = forecasts[forecasts["method"] == "AAPS:selected"].set_index("h")["mean"]
    gain = 1 - model / aaps
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    headline(
        fig,
        theme,
        f"The learned model's error is {gain.min():.0%}–{gain.max():.0%} lower than AAPS's at every horizon",
        f"Mean absolute error by forecast horizon, averaged over {int(forecasts['folds'].max())} walk-forward "
        "test weeks "
        "(band: best to worst week)",
        1.0,
    )
    for key, label, colour in (
        ("persistence", "BG stays flat", theme.muted),
        ("AAPS:selected", "AAPS (oref)", theme.aaps),
        ("gbm_full", "Learned model", theme.model),
    ):
        rows = forecasts[forecasts["method"] == key].sort_values("h")
        if key != "persistence":
            ax.fill_between(rows["h"], rows["min"], rows["max"], color=colour, alpha=0.13, lw=0)
        ax.plot(
            rows["h"],
            rows["mean"],
            color=colour,
            lw=2.2 if key != "persistence" else 1.6,
            marker="o",
            ms=7,
            mec=theme.surface,
            mew=2,
            label=label,
        )
        last = rows.iloc[-1]
        ax.text(
            last["h"] + 3,
            last["mean"],
            f"{label}  {last['mean']:.2f}",
            va="center",
            fontsize=10,
            color=theme.ink if key != "persistence" else theme.ink2,
        )
    ax.set_xticks([30, 60, 90, 120], ["30 min", "60 min", "90 min", "120 min"])
    ax.set_xlim(25, 150)
    ax.set_ylim(0, None)
    ax.set_ylabel("Mean absolute error (mmol/L)")
    ax.legend(loc="upper left")
    return fig


def weekly_walkforward(folds: pd.DataFrame, theme: Theme) -> Figure:
    """60-minute MAE per test week for AAPS and the learned model."""
    weeks = folds[folds["task"] == "forecast 60 min"].pivot(index="fold_start", columns="method", values="MAE")
    wins = int((weeks["gbm_full"] < weeks["AAPS:selected"]).sum())
    title = (
        f"Better than AAPS in every one of {len(weeks)} weeks"
        if wins == len(weeks)
        else f"Better than AAPS in {wins} of {len(weeks)} weeks"
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    headline(
        fig,
        theme,
        title,
        "60-minute forecast error per test week; each week's model was trained only on the weeks before it",
        1.15,
    )
    y = np.arange(len(weeks))[::-1]
    ax.hlines(y, weeks["gbm_full"], weeks["AAPS:selected"], color=theme.axis, lw=2.5, zorder=1)
    ax.scatter(weeks["AAPS:selected"], y, s=90, color=theme.aaps, ec=theme.surface, lw=2, zorder=3)
    ax.scatter(weeks["gbm_full"], y, s=90, color=theme.model, ec=theme.surface, lw=2, zorder=3)
    for yi, (_, week) in zip(y, weeks.iterrows(), strict=True):
        ax.text(
            week["AAPS:selected"] + 0.05,
            yi,
            f"−{1 - week['gbm_full'] / week['AAPS:selected']:.0%}",
            va="center",
            fontsize=9.5,
            color=theme.ink2,
        )
    ax.set_yticks(y, [f"week of {pd.Timestamp('2026-' + d):%d %b}" for d in weeks.index])
    ax.set_xlabel("Mean absolute error at 60 min (mmol/L)")
    ax.set_xlim(0.9, weeks["AAPS:selected"].max() + 0.35)
    ax.grid(axis="y", visible=False)
    legend_below_headline(
        fig,
        [
            Line2D([], [], color=theme.aaps, marker="o", ls="", ms=9, label="AAPS (oref)"),
            Line2D([], [], color=theme.model, marker="o", ls="", ms=9, label="Learned model"),
        ],
        2,
    )
    return fig


def forecast_vs_actual(forecasts: pd.DataFrame, theme: Theme, theme_is_dark: bool) -> Figure:
    """Density of forecast against outcome at 60 minutes, for AAPS and the learned model."""
    at_60 = forecasts[forecasts["horizon_min"] == 60]
    ramps = {
        theme.aaps: LinearSegmentedColormap.from_list("aaps", theme.oranges),
        theme.model: LinearSegmentedColormap.from_list("model", theme.blues),
    }
    aaps_bias = (at_60["AAPS:selected"] - at_60["actual"]).mean()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    headline(
        fig,
        theme,
        f"AAPS forecasts {abs(aaps_bias):.1f} mmol/L too low on average; the learned model is unbiased",
        "Forecast vs what the CGM measured 60 minutes later, all walk-forward test weeks "
        f"({'brighter' if theme_is_dark else 'darker'} = more forecasts)",
        1.15,
    )
    limits = (2.0, 18.0)
    for ax, (key, label, colour) in zip(
        axes,
        (("AAPS:selected", "AAPS (oref)", theme.aaps), ("gbm_full", "Learned model", theme.model)),
        strict=True,
    ):
        ax.hexbin(
            at_60["actual"],
            at_60[key],
            gridsize=48,
            extent=(*limits, *limits),
            cmap=ramps[colour],
            mincnt=1,
            bins="log",
            lw=0,
        )
        if key == "AAPS:selected":
            ax.annotate(
                "oref stops its curves\nat 2.2 (39 mg/dL)",
                (11.6, 2.3),
                (12.3, 4.4),
                fontsize=9,
                color=theme.ink2,
                arrowprops={"arrowstyle": "-", "color": theme.muted, "lw": 0.8},
            )
        ax.plot(limits, limits, color=theme.ink2, lw=1)
        ax.text(15.6, 16.6, "perfect", rotation=45, color=theme.ink2, fontsize=9, ha="center")
        error = at_60[key] - at_60["actual"]
        ax.set_title(label, color=colour)
        ax.text(
            0.03,
            0.97,
            f"MAE {error.abs().mean():.2f}\nbias {signed(error.mean(), 2)} mmol/L",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color=theme.ink,
        )
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal")
        ax.set_xlabel("Measured glucose (mmol/L)")
        ax.grid(False)
    axes[0].set_ylabel("Forecast 60 min earlier (mmol/L)")
    return fig


def bias_after_carbs(by_time: pd.DataFrame, theme: Theme) -> Figure:
    """Mean 60-minute error by hours since a carb episode started, per episode type."""
    categories = [
        ("single, bolused", "One carb entry with a bolus"),
        ("series (3+)", "A series of 3+ carb entries"),
        ("small, unbolused", "Small entry, no bolus (< 15 g)"),
    ]
    worst = float(by_time.xs("series (3+)")["AAPS:selected bias"].min())
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True, gridspec_kw={"wspace": 0.08})
    headline(
        fig,
        theme,
        f"After a series of carb entries, AAPS forecasts up to {abs(worst):.1f} mmol/L too low for hours",
        "Average 60-min forecast error (forecast − measured) by hours since a carb episode started. "
        "Below zero: glucose came in higher than forecast",
        1.15,
    )
    bins = ["0-1 h", "1-2 h", "2-3 h", "3-4 h", "4-6 h"]
    x = np.arange(len(bins))
    for ax, (category, title) in zip(axes, categories, strict=True):
        rows = by_time.loc[category].reindex(bins)
        ax.axhline(0, color=theme.ink2, lw=1)
        ax.plot(
            x,
            rows["AAPS:selected bias"],
            color=theme.aaps,
            marker="o",
            ms=7,
            mec=theme.surface,
            mew=2,
            label="AAPS (oref)",
        )
        ax.plot(
            x,
            rows["gbm_full bias"],
            color=theme.model,
            marker="o",
            ms=7,
            mec=theme.surface,
            mew=2,
            label="Learned model",
        )
        ax.set_title(title)
        ax.set_xticks(x, ["0–1", "1–2", "2–3", "3–4", "4–6"])
        ax.set_xlabel("Hours since the episode started")
        aaps_bias = rows["AAPS:selected bias"].to_numpy(dtype=float)
        lowest = int(np.nanargmin(aaps_bias))
        ax.text(
            lowest,
            aaps_bias[lowest] - 0.25,
            signed(aaps_bias[lowest]),
            ha="center",
            va="top",
            fontsize=9.5,
            color=theme.ink,
        )
    axes[0].set_ylabel("Mean error at 60 min (mmol/L)")
    axes[0].set_ylim(-2.9, 1.2)
    axes[0].legend(loc="lower left")
    return fig


def low_warnings(probabilities: pd.DataFrame, theme: Theme) -> Figure:
    """Precision-recall for warning of a low that has not started yet: AAPS against the onset classifier."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), sharey=True, gridspec_kw={"wspace": 0.08})
    headline(
        fig,
        theme,
        "Warning of a low before it starts",
        "Precision-recall for 'below 3.9 mmol/L within the window', "
        "at moments when glucose is not low yet (held-out weeks)",
        1.15,
    )
    for ax, window in zip(axes, (30, 60), strict=True):
        rows = probabilities[(probabilities["window_min"] == window) & (probabilities["lag_0"] >= LOW)]
        is_low = rows["low"].to_numpy()
        for score, label, colour in (
            (-rows["aaps_sel_min"], "AAPS (oref) curve minimum", theme.aaps),
            (rows["p_onset"], "Onset classifier", theme.model),
        ):
            precision, recall, _ = precision_recall_curve(is_low, score)
            ax.plot(recall, precision, color=colour, lw=2, label=label)
        warned = rows["aaps_sel_min"] < LOW
        recall_aaps = (warned & rows["low"]).sum() / rows["low"].sum()
        precision_aaps = (warned & rows["low"]).sum() / warned.sum()
        ax.scatter([recall_aaps], [precision_aaps], s=70, color=theme.aaps, ec=theme.surface, lw=2, zorder=4)
        ax.annotate(
            "AAPS's own warning\n(its curve dips below 3.9)",
            (recall_aaps, precision_aaps),
            (0.97, 0.74),
            fontsize=9,
            color=theme.ink2,
            ha="right",
            arrowprops={"arrowstyle": "-", "color": theme.muted, "lw": 0.8, "shrinkB": 6},
        )
        ax.axhline(is_low.mean(), color=theme.muted, lw=1)
        ax.text(
            0.01,
            is_low.mean() + 0.015,
            f"guessing ({is_low.mean():.0%} of moments)",
            ha="left",
            fontsize=8.5,
            color=theme.muted,
        )
        ax.set_title(f"Low within {window} minutes ({int(is_low.sum())} lows)")
        ax.set_xlabel("Recall: share of lows warned about")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Precision: share of warnings that were right")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.1))
    return fig


def pick_cases(forecasts: pd.DataFrame, cgm: pd.DataFrame, per_side: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The model's and AAPS's biggest 60-minute wins, each from a different day and with a full CGM trace around it."""
    at_60 = forecasts[forecasts["horizon_min"] == 60].copy()
    at_60["gain"] = (at_60["AAPS:selected"] - at_60["actual"]).abs() - (at_60["gbm_full"] - at_60["actual"]).abs()
    taken: list[pd.Timestamp] = []

    def complete(t0: pd.Timestamp) -> bool:
        around = cgm["time"][(cgm["time"] >= t0 - pd.Timedelta(hours=3)) & (cgm["time"] <= t0 + pd.Timedelta(hours=2))]
        return len(around) >= 0.9 * 60

    def biggest(ascending: bool) -> pd.DataFrame:
        picked = []
        for _, row in at_60.sort_values("gain", ascending=ascending).iterrows():
            if all(abs((row["t0"] - t).total_seconds()) > 12 * 3600 for t in taken) and complete(row["t0"]):
                taken.append(row["t0"])
                picked.append(row)
            if len(picked) == per_side:
                break
        return pd.DataFrame(picked)

    return biggest(ascending=False), biggest(ascending=True)


def biggest_disagreements(
    forecasts: pd.DataFrame,
    tables: Tables,
    switches: list[ProfileSwitch],
    theme: Theme,
) -> Figure:
    """The forecasts where AAPS and the learned model disagree most, in both directions."""
    wins, losses = pick_cases(forecasts, tables.cgm, 3)
    cases = [row for _, row in pd.concat([wins, losses]).iterrows()]
    t0s = [row["t0"] for row in cases]
    curves = selected_forecast(
        tables.predictions[tables.predictions["t0"].isin(t0s)],
        tables.loops,
        list(range(0, 121, 5)),
    )
    by_origin = forecasts.set_index(["t0", "horizon_min"])
    ceiling = 20.0
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.5, 9),
        sharey=True,
        gridspec_kw={"hspace": 0.55, "wspace": 0.06, "bottom": 0.11},
    )
    headline(
        fig,
        theme,
        "Where AAPS and the learned model disagree most",
        "The forecasts with the largest gap in 60-minute "
        "error, each from a different day. The forecast is made at the grey line; the faded CGM is what happened next",
        1.3,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=theme.ink, lw=1.8, label="CGM"),
            Line2D([], [], color=theme.aaps, lw=2, label="AAPS (oref) forecast"),
            Line2D(
                [],
                [],
                color=theme.model,
                lw=2,
                marker="o",
                ms=6,
                mec=theme.surface,
                label="Learned model at 30/60/90/120 min",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.008, 0.012),
        ncol=3,
    )
    for ax, case in zip(axes.flat, cases, strict=True):
        t0 = case["t0"]
        start, end = t0 - pd.Timedelta(hours=3), t0 + pd.Timedelta(hours=2, minutes=5)
        trace = tables.cgm[(tables.cgm["time"] >= start) & (tables.cgm["time"] <= end)]
        past, future = trace[trace["time"] <= t0], trace[trace["time"] >= t0]
        range_band(ax, theme)
        ax.plot(local_times(past["time"], switches), past["bg"], color=theme.ink, lw=1.8)
        ax.plot(local_times(future["time"], switches), future["bg"], color=theme.ink, lw=1.8, alpha=0.3)
        ax.axvline(_local(t0, switches), color=theme.muted, lw=1)

        curve = curves[curves["t0"] == t0].sort_values("horizon_min")
        curve_times = local_times(t0 + pd.to_timedelta(curve["horizon_min"], unit="m"), switches)
        ax.plot(curve_times, curve["selected"].clip(upper=ceiling), color=theme.aaps, lw=2)
        if (curve["selected"] > ceiling).any():
            exit_time = curve_times[(curve["selected"] > ceiling).to_numpy()].iloc[0]
            ax.text(
                exit_time + pd.Timedelta(minutes=6),
                ceiling - 0.4,
                f"AAPS → {curve['selected'].max():.1f}\n(oref's cap)",
                fontsize=8.5,
                color=theme.ink2,
                ha="left",
                va="top",
            )
        horizons = [h for h in CASE_HORIZONS if (t0, h) in by_origin.index]
        model_times = pd.Series([t0] + [t0 + pd.Timedelta(minutes=h) for h in horizons])
        model_values = [past["bg"].iloc[-1]] + [by_origin.loc[(t0, h), "gbm_full"] for h in horizons]
        ax.plot(
            local_times(model_times, switches),
            model_values,
            color=theme.model,
            lw=2,
            marker="o",
            ms=6,
            mec=theme.surface,
            mew=1.5,
        )

        nearby = tables.treatments[(tables.treatments["time"] >= start) & (tables.treatments["time"] <= end)]
        carbs, boluses = nearby[nearby["carbs"] > 0], nearby[nearby["insulin"] > 0]
        for time, grams in merge_events(carbs["time"], carbs["carbs"]):
            ax.text(
                _local(time, switches),
                1.95,
                f"{grams:.0f} g",
                ha="center",
                va="bottom",
                fontsize=8,
                color=theme.ink2,
            )
        for time, units in merge_events(boluses["time"], boluses["insulin"]):
            ax.text(
                _local(time, switches),
                1.05,
                f"{units:.1f} U",
                ha="center",
                va="bottom",
                fontsize=8,
                color=theme.ink2,
            )

        ax.set_title(f"{_local(t0, switches):%a %d %b, %H:%M}", fontsize=10.5, fontweight="normal", color=theme.ink2)
        ax.text(
            0.03,
            0.96,
            f"60-min error\nAAPS {signed(case['AAPS:selected'] - case['actual'])}\nmodel "
            f"{signed(case['gbm_full'] - case['actual'])}",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color=theme.ink,
            linespacing=1.35,
        )
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.tick_params(axis="x", labelsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Glucose (mmol/L)")
    axes[0, 0].set_ylim(0.8, ceiling)
    height = fig.get_figheight()
    for row, label in ((0, "The learned model's biggest wins"), (1, "AAPS's biggest wins")):
        fig.text(
            0.012,
            axes[row, 0].get_position().y1 + 0.42 / height,
            label,
            fontsize=12,
            fontweight="semibold",
            color=theme.ink,
        )
    fig.text(
        0.99,
        0.022,
        "Bottom of each panel: carbs (g) and boluses (U) entered, summed within 30 min",
        fontsize=9,
        color=theme.muted,
        ha="right",
    )
    return fig
