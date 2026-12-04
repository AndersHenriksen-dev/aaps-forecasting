"""Matching events to points in time: the operations every feature, target and figure is built from."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

NS_PER_MINUTE = 60_000_000_000


def to_ns(times: pd.Series) -> np.ndarray:
    """Timestamps as integer nanoseconds, whatever unit they are stored in."""
    ns: np.ndarray = times.dt.as_unit("ns").astype("int64").to_numpy()
    return ns


def match_asof(
    times: pd.Series,
    table: pd.DataFrame,
    on: str,
    columns: list[str],
    direction: Literal["backward", "forward", "nearest"],
    tolerance: pd.Timedelta,
) -> pd.DataFrame:
    """Columns of `table` matched to each time within a tolerance, rows in the order of `times`."""
    query = pd.DataFrame({"query": times.reset_index(drop=True), "order": np.arange(len(times))}).sort_values("query")
    matched = pd.merge_asof(
        query,
        table[[on, *columns]].sort_values(on),
        left_on="query",
        right_on=on,
        direction=direction,
        tolerance=tolerance,
    )
    return matched.sort_values("order").reset_index(drop=True)


def values_at(times: pd.Series, readings: pd.DataFrame, tolerance: pd.Timedelta) -> np.ndarray:
    """The reading nearest each time, within the tolerance, or NaN."""
    matched = match_asof(
        times,
        readings.rename(columns={"time": "reading_time"}),
        "reading_time",
        ["bg"],
        "nearest",
        tolerance,
    )
    return matched["bg"].to_numpy(dtype=float)


def window_sums(
    t0: pd.Series,
    event_times: pd.Series,
    values: np.ndarray,
    windows_min: list[tuple[int, int]],
    prefix: str,
) -> dict[str, np.ndarray]:
    """Sum of the values whose time falls in (t0 - end, t0 - start] for each (start, end) window in minutes."""
    order = np.argsort(to_ns(event_times))
    event_ns = to_ns(event_times)[order]
    cumulative = np.concatenate([[0.0], np.cumsum(np.nan_to_num(values[order].astype(float)))])
    t_ns = to_ns(t0)
    sums = {}
    for start, end in windows_min:
        first = np.searchsorted(event_ns, t_ns - end * NS_PER_MINUTE, side="right")
        last = np.searchsorted(event_ns, t_ns - start * NS_PER_MINUTE, side="right")
        sums[f"{prefix}_{start}_{end}"] = cumulative[last] - cumulative[first]
    return sums
