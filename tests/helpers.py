"""Small synthetic data sets shared by the tests: straight glucose ramps and AAPS-shaped documents."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from aapsml.lib.data.basal import ProfileSwitch

START = pd.Timestamp("2026-10-01 00:00", tz="UTC")


def at(minutes: float) -> pd.Timestamp:
    """A time this many minutes after START."""
    return START + pd.Timedelta(minutes=minutes)


def ramp(readings: int = 100, slope: float = 0.1, start_bg: float = 5.5, offset_s: int = 20) -> pd.DataFrame:
    """CGM in mmol/L rising by `slope` every 5 minutes."""
    times = [START + pd.Timedelta(minutes=5 * i, seconds=offset_s) for i in range(readings)]
    return pd.DataFrame({"time": times, "bg": start_bg + slope * np.arange(readings, dtype=float)})


def treatments(rows: list[tuple[pd.Timestamp, float | None, float | None]]) -> pd.DataFrame:
    """A treatments table from (time, carbs, insulin) rows."""
    df = pd.DataFrame(rows, columns=["time", "carbs", "insulin"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def switch(basal: list[tuple[int, float]], timezone: str = "UTC", factor: float = 1.0) -> ProfileSwitch:
    """A profile switch at START with a basal schedule given as (start minute, U/h)."""
    flat = ((0, 2.0),)
    return ProfileSwitch(
        time=START,
        timezone=timezone,
        units="mmol",
        dia_hours=5.0,
        basal=tuple(basal),
        isf=flat,
        carb_ratio=((0, 10.0),),
        target_low=((0, 5.5),),
        target_high=((0, 6.0),),
        factor=factor,
        shift_hours=0,
    )


def profile_switch_document(time: pd.Timestamp, percentage: int = 100) -> dict[str, object]:
    """A Profile Switch treatment as AAPS uploads it, with its profile as a JSON string."""
    profile = {
        "units": "mmol",
        "timezone": "Europe/Copenhagen",
        "dia": 5,
        "basal": [{"timeAsSeconds": 0, "value": 0.5}, {"timeAsSeconds": 6 * 3600, "value": 1.0}],
        "sens": [{"timeAsSeconds": 0, "value": 2.3}],
        "carbratio": [{"timeAsSeconds": 0, "value": 10}],
        "target_low": [{"timeAsSeconds": 0, "value": 5.5}],
        "target_high": [{"timeAsSeconds": 0, "value": 6.0}],
    }
    return {
        "eventType": "Profile Switch",
        "date": int(time.timestamp() * 1000),
        "percentage": percentage,
        "profileJson": json.dumps(profile),
    }


def devicestatus(t0: pd.Timestamp, curves: dict[str, list[float]], cob: float = 0) -> dict[str, object]:
    """A loop run as AAPS uploads it; forecast curves in mg/dL."""
    suggested = {
        "timestamp": t0.isoformat(),
        "COB": cob,
        "bg": curves["IOB"][0],
        "predBGs": curves,
        "rate": 1.2,
        "duration": 30,
        "insulinReq": 0.4,
    }
    return {"identifier": str(t0.value), "date": int(t0.timestamp() * 1000), "openaps": {"suggested": suggested}}


def ramp_mgdl(first_step: int, steps: int, slope: float = 0.1, start_bg: float = 5.5) -> list[float]:
    """The ramp's values in mg/dL, the unit AAPS writes its forecast curves in."""
    return ((start_bg + slope * np.arange(first_step, first_step + steps)) * 18.0).tolist()
