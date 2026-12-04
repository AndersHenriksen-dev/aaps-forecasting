"""The figures that show the data itself: glucose, insulin and carbs, with no model in them.

These keep the model's and AAPS's colours out, so they never suggest a forecast. Each function takes data and a theme
and returns a figure; aapsml.lib.reporting.figures saves them.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from aapsml.lib.data.basal import ProfileSwitch, local_times
from aapsml.lib.data.tables import Tables
from aapsml.lib.forecasting.carbs import episodes
from aapsml.lib.reporting.style import SETTINGS as STYLE
from aapsml.lib.reporting.style import Theme, headline, legend_below_headline, range_band
from aapsml.lib.shared.units import HIGH, LOW, UNITS

READINGS_PER_DAY = 288


def glucose_profile(cgm: pd.DataFrame, switches: list[ProfileSwitch], theme: Theme) -> Figure:
    """Ambulatory glucose profile: the spread of readings by time of day."""
    local = local_times(cgm["time"], switches)
    bin_start = (local.dt.hour * 60 + local.dt.minute) // 15 * 15
    bands = cgm["bg"].groupby(bin_start).quantile(np.array([0.05, 0.25, 0.5, 0.75, 0.95])).unstack()
    # Circular smoothing over +/- 30 minutes, so the bands don't jitter between 15-minute bins.
    bands = pd.concat([bands.iloc[-2:], bands, bands.iloc[:2]]).rolling(5, center=True).mean().iloc[2:-2]
    hours = bands.index / 60
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    headline(
        fig,
        theme,
        "A typical day, from 10 weeks of readings",
        f"Ambulatory glucose profile: the spread of "
        f"{len(cgm):,} CGM readings over {cgm['time'].dt.normalize().nunique()} days by time of day",
        1.0,
    )
    range_band(ax, theme)
    ax.fill_between(hours, bands[0.05], bands[0.95], color=theme.band_outer, lw=0, label="5–95% of readings")
    ax.fill_between(hours, bands[0.25], bands[0.75], color=theme.band_inner, lw=0, label="25–75%")
    ax.plot(hours, bands[0.5], color=theme.ink, lw=2.2, label="median")
    for quantile, label in ((0.95, "95%"), (0.75, "75%"), (0.5, "median"), (0.25, "25%"), (0.05, "5%")):
        ax.text(
            24.15,
            bands[quantile].iloc[-1],
            label,
            va="center",
            fontsize=9,
            color=theme.ink if quantile == 0.5 else theme.ink2,
        )
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_ylim(2, 16)
    ax.set_ylabel("Glucose (mmol/L)")
    ax.text(0.3, HIGH - 0.3, "target range 3.9–10", color=theme.muted, fontsize=9, va="top")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.0))
    return fig


def range_shares(cgm: pd.DataFrame, switches: list[ProfileSwitch]) -> pd.DataFrame:
    """Share of readings (%) in each consensus range, overall and for every week with at least four days of data."""
    labels = [r.label for r in STYLE.ranges]
    # Consensus definitions: lows exclude their upper edge (3.9 is in range), while in range and high include it
    # (10.0 is in range, 13.9 is high), so those two edges move up by a hair.
    edges = [r.low for r in STYLE.ranges[:3]] + [r.high + 1e-9 for r in STYLE.ranges[2:4]] + [STYLE.ranges[-1].high]
    category = pd.cut(cgm["bg"], edges, right=False, labels=labels)
    week = local_times(cgm["time"], switches).dt.to_period("W-SUN").dt.start_time
    weekly = pd.crosstab(week, category, normalize="index")[labels] * 100
    weekly = weekly[week.value_counts().reindex(weekly.index) > READINGS_PER_DAY * 4]
    overall = pd.DataFrame(
        [category.value_counts(normalize=True).reindex(labels).to_numpy() * 100],
        index=["All 10 weeks"],
        columns=labels,
    )
    shares: pd.DataFrame = pd.concat([overall, weekly.set_axis([f"week of {d:%d %b}" for d in weekly.index])])
    return shares


def time_in_range(cgm: pd.DataFrame, switches: list[ProfileSwitch], theme: Theme) -> Figure:
    """Time in the five consensus ranges, overall and per week."""
    shares = range_shares(cgm, switches)
    in_range = STYLE.ranges[2].label
    every_week = (shares[in_range].iloc[1:] >= 70).all()
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    headline(
        fig,
        theme,
        f"{shares[in_range].iloc[0]:.0f}% of the time in range"
        + (", every week above the 70% target" if every_week else ""),
        "Share of CGM readings in each consensus range, overall and per week",
        1.15,
    )
    y = np.arange(len(shares))[::-1].astype(float)
    y[0] += 0.6  # set the overall bar apart
    left = np.zeros(len(shares))
    for glucose_range in STYLE.ranges:
        widths = shares[glucose_range.label].to_numpy()
        ax.barh(y, widths, left=left, color=glucose_range.colour, height=0.72, edgecolor=theme.surface, linewidth=2)
        label_ink = "#0b0b0b" if glucose_range.colour == "#fab219" else "#ffffff"  # dark text only on the yellow
        for yi, start, width in zip(y, left, widths, strict=True):
            if width >= 4:
                ax.text(start + width / 2, yi, f"{width:.0f}%", ha="center", va="center", fontsize=8.5, color=label_ink)
        left += widths
    ax.set_yticks(y, shares.index)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 70, 100], ["0%", "25%", "50%", "70%", "100%"])
    ax.annotate(
        "70% target",
        (70, y[0] + 0.5),
        (70, y[0] + 0.75),
        ha="center",
        fontsize=9,
        color=theme.ink2,
        arrowprops={"arrowstyle": "-", "color": theme.ink2, "lw": 1},
    )
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    legend_below_headline(fig, [Rectangle((0, 0), 1, 1, color=r.colour, label=r.label) for r in STYLE.ranges], 5)
    return fig


def glucose_heatmap(cgm: pd.DataFrame, switches: list[ProfileSwitch], theme: Theme) -> Figure:
    """Median glucose for every hour of every day, with the whole target range neutral so lows and highs stand out."""
    local = local_times(cgm["time"], switches)
    grid = cgm.assign(day=local.dt.date, hour=local.dt.hour).pivot_table(
        index="day",
        columns="hour",
        values="bg",
        aggfunc="median",
    )
    colours = theme.diverging  # [deep low, low, light low, neutral, light high, high, deep high]
    knots, positions = [2.5, 3.0, LOW, HIGH, 13.9, 16.0], [0.0, 0.12, 0.3, 0.7, 0.88, 1.0]
    colour_map = LinearSegmentedColormap.from_list(
        "ranges",
        [
            (0.0, colours[0]),
            (0.12, colours[1]),
            (0.2999, colours[2]),
            (0.3, colours[3]),
            (0.7, colours[3]),
            (0.7001, colours[4]),
            (0.88, colours[5]),
            (1.0, colours[6]),
        ],
    )
    scaled = np.interp(grid.to_numpy(), knots, positions)
    scaled[np.isnan(grid.to_numpy())] = np.nan
    hour = local.dt.hour
    highs_after_noon = (cgm["bg"] > HIGH)[hour >= 12].sum() / (cgm["bg"] > HIGH).sum()
    lows_in_morning = (cgm["bg"] < LOW)[(hour >= 6) & (hour < 12)].sum() / (cgm["bg"] < LOW).sum()
    fig, ax = plt.subplots(figsize=(10.5, 9.5))
    headline(
        fig,
        theme,
        f"{highs_after_noon:.0%} of highs come after noon; mornings hold only {lows_in_morning:.0%} of the lows",
        "Median glucose per hour, each row one day. Grey is in range (3.9 to 10), red is low, blue is high, "
        "white is no data",
        0.95,
    )
    image = ax.imshow(scaled, aspect="auto", cmap=colour_map, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    mondays = [i for i, day in enumerate(grid.index) if pd.Timestamp(day).weekday() == 0]
    ax.set_yticks(mondays, [f"{pd.Timestamp(grid.index[i]):%a %d %b}" for i in mondays])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ticks = [3.0, LOW, HIGH, 13.9]
    colour_bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, ticks=np.interp(ticks, knots, positions))
    colour_bar.ax.set_yticklabels([f"{v:g}" for v in ticks])
    colour_bar.set_label("Median glucose (mmol/L)", color=theme.ink2)
    colour_bar.outline.set_visible(False)
    colour_bar.ax.tick_params(colors=theme.ink2, labelsize=9)
    return fig


def rate_of_change(cgm: pd.DataFrame, theme: Theme) -> Figure:
    """How fast glucose moves between consecutive readings."""
    ordered = cgm.sort_values("time")
    minutes = ordered["time"].diff().dt.total_seconds() / 60
    per_minute = (ordered["bg"].diff() / minutes)[(minutes > 4) & (minutes < 6)]
    # The CGM reports whole mg/dL, so 5-minute changes come in steps of this size; bins centred on them avoid aliasing.
    step = 1 / UNITS.mgdl_per_mmol / 5
    reach = int(0.35 / step)
    counts, edges = np.histogram(per_minute.clip(-0.35, 0.35), bins=(np.arange(-reach, reach + 2) - 0.5) * step)
    centres = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(10.5, 5))
    headline(
        fig,
        theme,
        f"Glucose mostly drifts, but {(per_minute.abs() > 0.1).mean():.0%} of the time it moves faster than "
        "0.1 mmol/L a minute",
        "Rate of change between consecutive CGM readings, 5 minutes apart. At 0.1 per minute, "
        "glucose moves 3 mmol/L in 30 minutes",
        1.0,
    )
    ax.bar(
        centres,
        counts / counts.sum() * 100,
        width=step * 0.8,
        color=[theme.muted if abs(c) <= 0.1 else theme.ink for c in centres],
        lw=0,
    )
    for edge in (-0.1, 0.1):
        ax.axvline(edge, color=theme.ink2, lw=1)
    top = ax.get_ylim()[1] * 0.85
    ax.text(0.105, top, f"rising fast\n{(per_minute > 0.1).mean():.1%}", fontsize=9.5, color=theme.ink)
    ax.text(-0.105, top, f"falling fast\n{(per_minute < -0.1).mean():.1%}", fontsize=9.5, color=theme.ink, ha="right")
    ax.set_xlabel("Change in glucose (mmol/L per minute)")
    ax.set_ylabel("Share of readings (%)")
    ax.set_xlim(-0.35, 0.35)
    return fig


def daily_insulin(tables: Tables, switches: list[ProfileSwitch]) -> pd.DataFrame:
    """Per whole local day: delivered basal, scheduled basal and bolus units."""
    basal = tables.basal.assign(day=local_times(tables.basal["time"], switches).dt.date)
    per_day = basal.groupby("day")[["delivered", "scheduled"]].sum() / 60  # minute rows of U/h: rate/60 units each
    boluses = tables.treatments[tables.treatments["insulin"] > 0]
    bolus_days = local_times(boluses["time"], switches).dt.date
    bolus_per_day = boluses["insulin"].groupby(bolus_days.to_numpy()).sum()
    whole_days = per_day.index[(per_day.index > per_day.index.min()) & (per_day.index < per_day.index.max())]
    return pd.DataFrame(
        {
            "basal": per_day.loc[whole_days, "delivered"],
            "bolus": bolus_per_day.reindex(whole_days).fillna(0),
            "scheduled": per_day.loc[whole_days, "scheduled"],
        },
    )


def insulin_delivery(tables: Tables, switches: list[ProfileSwitch], theme: Theme) -> Figure:
    """Daily insulin and the average basal rate by hour, scheduled against delivered."""
    days = daily_insulin(tables, switches)
    basal = tables.basal.assign(hour=local_times(tables.basal["time"], switches).dt.hour)
    by_hour = basal.groupby("hour")[["delivered", "scheduled"]].mean()
    fig, (ax, ax_hour) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.18})
    headline(
        fig,
        theme,
        f"AAPS delivers {(days['basal'] - days['scheduled']).mean():.1f} U more basal a day than the profile schedules",
        f"Daily insulin ({(days['basal'] + days['bolus']).mean():.0f} U on average) and the average basal rate "
        "by hour, "
        "scheduled vs delivered",
        1.15,
    )
    x = pd.to_datetime(days.index)
    ax.bar(x, days["basal"], color=theme.third, width=0.8)
    ax.bar(x, days["bolus"], bottom=days["basal"], color=theme.fourth, width=0.8)
    ax.step(x, days["scheduled"], where="mid", color=theme.ink, lw=1.4)
    ax.set_ylabel("Insulin per day (U)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="x", visible=False)
    ax_hour.plot(by_hour.index, by_hour["delivered"], color=theme.third, marker="o", ms=5, mec=theme.surface, lw=2)
    ax_hour.step(by_hour.index, by_hour["scheduled"], where="mid", color=theme.ink, lw=1.4)
    ax_hour.set_xticks(range(0, 24, 6), [f"{h:02d}:00" for h in range(0, 24, 6)])
    ax_hour.set_ylabel("Average basal rate (U/h)")
    ax_hour.set_ylim(0, None)
    ax_hour.set_title("By hour of day", fontsize=10.5)
    legend_below_headline(
        fig,
        [
            Rectangle((0, 0), 1, 1, color=theme.third, label="basal delivered by AAPS"),
            Rectangle((0, 0), 1, 1, color=theme.fourth, label="boluses"),
            Line2D([], [], color=theme.ink, lw=1.4, label="basal the profile schedules"),
        ],
    )
    return fig


def carb_entries(treatments: pd.DataFrame, switches: list[ProfileSwitch], theme: Theme) -> Figure:
    """Every carb entry by time of day and size, with entries that belong to a series highlighted."""
    found = episodes(treatments)
    carbs = treatments[treatments["carbs"] > 0].sort_values("time").copy()
    episode_of_entry = np.searchsorted(found["start"].to_numpy(), carbs["time"].to_numpy(), side="right") - 1
    in_series = found["category"].to_numpy()[episode_of_entry] == "series (3+)"
    local = local_times(carbs["time"], switches)
    hour = (local.dt.hour + local.dt.minute / 60).to_numpy()
    grams = carbs["carbs"].to_numpy() + np.random.default_rng(0).uniform(
        -0.6,
        0.6,
        len(carbs),
    )  # jitter equal entries apart
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    headline(
        fig,
        theme,
        f"{in_series.mean():.0%} of carb entries belong to a series of 3 or more",
        f"Every carb entry over 10 weeks ({len(carbs)}) by time of day and size. Series are entries less than 90 min "
        "apart, where fat/protein coverage shows up",
        1.15,
    )
    ax.scatter(hour[~in_series], grams[~in_series], s=26, color=theme.muted, alpha=0.7, lw=0)
    ax.scatter(hour[in_series], grams[in_series], s=30, color=theme.third, ec=theme.surface, lw=0.8)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_ylabel("Carbs entered (g)")
    ax.set_ylim(0, None)
    legend_below_headline(
        fig,
        [
            Line2D([], [], color=theme.third, marker="o", ls="", ms=7, label="part of a series of 3+ entries"),
            Line2D([], [], color=theme.muted, marker="o", ls="", ms=7, label="single, small or other entries"),
        ],
        2,
    )
    return fig


def profile_against_need(evidence: pd.DataFrame, proposals: pd.DataFrame, theme: Theme) -> Figure:
    """By hour: the scheduled basal, what AAPS delivered while fasting, the proposal, and AAPS's autosens ratio."""
    basal = proposals[proposals["setting"] == "basal (U/h)"]
    starts = [int(block[:2]) for block in basal["block"]]
    proposed_by_hour = np.repeat(basal["proposed"].to_numpy(), np.diff([*starts, 24]))
    median_ratio = evidence["autosens"].median()
    fig, (ax, ax_ratio) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.2})
    headline(
        fig,
        theme,
        f"AAPS ran with {median_ratio - 1:.0%} more insulin than the profile asks for, so the profile should change",
        "Left: basal by hour, as scheduled, as AAPS delivered it while fasting, and as proposed (capped at +20%). "
        "Right: AAPS's autosens ratio by hour",
        1.15,
    )
    hours = np.arange(24)
    ax.step(hours, evidence["fasting_scheduled"].reindex(hours), where="mid", color=theme.ink, lw=1.4)
    ax.plot(
        hours,
        evidence["fasting_delivered"].reindex(hours),
        color=theme.third,
        marker="o",
        ms=5,
        mec=theme.surface,
        lw=2,
    )
    ax.step(hours, proposed_by_hour, where="mid", color=theme.fourth, lw=2)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_ylabel("Basal (U/h)")
    ax.set_ylim(0, None)
    ax_ratio.axhline(1, color=theme.ink2, lw=1)
    ax_ratio.text(23, 1.03, "profile as set", ha="right", va="bottom", fontsize=8.5, color=theme.ink2)
    ax_ratio.plot(evidence.index, evidence["autosens"], color=theme.third, marker="o", ms=5, mec=theme.surface, lw=2)
    ax_ratio.set_xticks(range(0, 24, 6), [f"{h:02d}:00" for h in range(0, 24, 6)])
    ax_ratio.set_ylabel("Autosens ratio (median)")
    ax_ratio.set_ylim(0, None)
    legend_below_headline(
        fig,
        [
            Line2D([], [], color=theme.ink, lw=1.4, label="scheduled basal"),
            Line2D([], [], color=theme.third, marker="o", lw=2, label="AAPS while fasting / autosens"),
            Line2D([], [], color=theme.fourth, lw=2, label="proposed basal"),
        ],
    )
    return fig
