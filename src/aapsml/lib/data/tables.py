"""Turn the raw Nightscout mirror into typed tables, all glucose in mmol/L.

Tables:
- cgm:         time, bg, direction, device
- treatments:  time, event_type, insulin, carbs, rate, absolute, duration_min, ...
- predictions: t0, curve, step, horizon_min, pred (one row per point of an oref forecast curve)
- loops:       one row per AAPS loop run: its inputs (bg, IOB, COB, autosens ...) and its dosing decision
- basal:       minute by minute, the scheduled and the delivered basal rate (U/h)

AAPS stores its forecast in devicestatus.openaps.suggested.predBGs as up to four arrays (IOB, COB, UAM, ZT) in
5-minute steps: element i is the predicted BG at t0 + 5*i minutes, and element 0 is the current BG.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from typing import Any
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.basal import basal_table, profile_switches
from aapsml.lib.data.nightscout import Document
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.units import UNITS, to_mmol


class TableSettings(BaseModel):
    """What counts as a real reading, and how oref's curves are spaced."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sensor_floor_mgdl: float = Field(gt=0)
    step_min: int = Field(gt=0)
    basal_lead_hours: float = Field(ge=0)


SETTINGS = config_for(__name__, TableSettings)
CURVES = ("IOB", "COB", "UAM", "ZT")
LEARNED_LINE = re.compile(r"LEARNED v\d+ ([^;]*)")
TREATMENT_FIELDS = {
    "eventType": "event_type",
    "insulin": "insulin",
    "carbs": "carbs",
    "rate": "rate",
    "absolute": "absolute",
    "percent": "percent",
    "duration": "duration_min",
    "isSMB": "is_smb",
    "type": "bolus_type",
    "targetTop": "target_top",
    "targetBottom": "target_bottom",
    "profile": "profile",
    "notes": "notes",
}
LOOP_COLUMNS = [
    "t0",
    "bg",
    "iob",
    "basal_iob",
    "activity",
    "cob",
    "sensitivity_ratio",
    "variable_sens",
    "target_bg",
    "eventual_bg",
    "insulin_req",
    "suggested_rate",
    "suggested_duration_min",
    "enacted_rate",
    "enacted_duration_min",
    "curves",
    "smb_allowed",
]
SMB_BLOCKED = "!microBolusAllowed"  # oref's console error when AAPS does not allow SMBs in this loop run
# The only console-error lines anything reads: whether SMBs were allowed, and the limits oref names when it hits them.
KEPT_ERRORS = (SMB_BLOCKED, "maxSafeBasal", "max_iob")
KEPT_STATUS = ("identifier", "_id", "srvModified", "isValid", "created_at", "date", "configuration")


@dataclass(frozen=True)
class Tables:
    """Every table the analyses work from."""

    cgm: pd.DataFrame
    treatments: pd.DataFrame
    predictions: pd.DataFrame
    loops: pd.DataFrame
    basal: pd.DataFrame


def tables_between(tables: Tables, start: pd.Timestamp, end: pd.Timestamp, lead_in: pd.Timedelta) -> Tables:
    """The tables from `start` up to `end`, with treatments from `lead_in` earlier.

    The extra treatments keep "hours since the last carbs or bolus" right at the start of the period: without them the
    first hours would look like fasting even after a meal.
    """

    def within(table: pd.DataFrame, column: str, since: pd.Timestamp) -> pd.DataFrame:
        if table.empty:
            return table
        return table[(table[column] >= since) & (table[column] < end)].reset_index(drop=True)

    return Tables(
        cgm=within(tables.cgm, "time", start),
        treatments=within(tables.treatments, "time", start - lead_in),
        predictions=within(tables.predictions, "t0", start),
        loops=within(tables.loops, "t0", start),
        basal=within(tables.basal, "time", start),
    )


def slim_devicestatus(status: Document) -> Document:
    """A loop upload with only the fields the tables and the site read.

    Pump state, the enacted copy of oref's forecast and most of its console errors make up most of each upload and
    nothing reads them, and the forecast curves are kept as compact arrays; slimming each line as it is read keeps
    memory low enough for a small server.
    """
    openaps: Document = status.get("openaps") or {}
    suggested: Document = dict(openaps.get("suggested") or {})
    errors = suggested.get("consoleError") or []
    suggested["consoleError"] = [line for line in errors if any(marker in str(line) for marker in KEPT_ERRORS)]
    curves = suggested.get("predBGs") or {}
    suggested["predBGs"] = {name: np.asarray(values, dtype=np.float32) for name, values in curves.items()}
    enacted: Document = openaps.get("enacted") or {}
    return {
        **{key: status[key] for key in KEPT_STATUS if key in status},
        "openaps": {
            "suggested": suggested,
            "enacted": {key: enacted[key] for key in ("rate", "duration") if key in enacted},
            "iob": openaps.get("iob"),
        },
    }


def latest_valid_documents(lines: Iterable[str], slim: Callable[[Document], Document] = lambda d: d) -> list[Document]:
    """Latest revision of each document by identifier, without the ones the uploader marked invalid."""
    latest: dict[str, Document] = {}
    for line in lines:
        if not line.strip():
            continue
        doc: Document = slim(json.loads(line))
        key = str(doc.get("identifier") or doc.get("_id"))
        previous = latest.get(key)
        if previous is None or doc.get("srvModified", 0) >= previous.get("srvModified", 0):
            latest[key] = doc
    return [d for d in latest.values() if d.get("isValid", True)]


def _utc_from_ms(ms: pd.Series) -> pd.Series:
    return pd.to_datetime(ms, unit="ms", utc=True)


def cgm_table(entries: list[Document]) -> pd.DataFrame:
    """CGM readings in mmol/L, one per timestamp."""
    rows = [
        {"time": e["date"], "bg": to_mmol(e["sgv"]), "direction": e.get("direction"), "device": e.get("device")}
        for e in entries
        # Below the G7's 39 mg/dL reporting floor a value can't be a real sensor reading. In this data such values
        # come as flat runs (25 mg/dL for 45 min) followed by physiologically impossible jumps, so they are dropped.
        if e.get("type", "sgv") == "sgv" and e.get("sgv") and e.get("date") and e["sgv"] >= SETTINGS.sensor_floor_mgdl
    ]
    df = pd.DataFrame(rows, columns=["time", "bg", "direction", "device"])
    df["time"] = _utc_from_ms(df["time"])
    # Repeated uploads of one reading carry the same timestamp; keep one.
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def treatments_table(treatments: list[Document]) -> pd.DataFrame:
    """Every treatment with the fields the analyses use."""
    rows = [
        {"time": t["date"]} | {out: t.get(src) for src, out in TREATMENT_FIELDS.items()}
        for t in treatments
        if t.get("date")
    ]
    df = pd.DataFrame(rows, columns=["time", *TREATMENT_FIELDS.values()])
    df["time"] = _utc_from_ms(df["time"])
    return df.sort_values("time").reset_index(drop=True)


def _mmol_or_none(value: float | None) -> float | None:
    return None if value is None else to_mmol(value)


def learned_note(reason: str) -> dict[str, object]:
    """The shadow controller's line in AAPS's reason text (`LEARNED v1 key=value ...`), as `learned_<key>` columns.

    The AAPS fork's shadow mode writes it; numbers become floats, `true`/`false` become booleans, and a missing line
    gives no columns, so loop runs from a stock AAPS are unaffected.
    """
    found = LEARNED_LINE.search(reason or "")
    if not found:
        return {}
    note: dict[str, object] = {}
    for key, value in (pair.split("=", 1) for pair in found.group(1).split() if "=" in pair):
        note[f"learned_{key}"] = _note_value(value)
    return note


def console_values(console_log: object, tag: str, prefix: str) -> dict[str, object]:
    """The `name=value` pairs of the console-log line that starts with `tag` and a version, as `prefix<name>` columns.

    A loop run without the line gives no columns, so loop runs from a stock AAPS are unaffected.
    """
    lines = [str(line) for line in console_log] if isinstance(console_log, list) else []
    found = next((line for line in lines if line.startswith(f"{tag} ")), None)
    if found is None:
        return {}
    pairs = (pair.split("=", 1) for pair in found.split()[2:] if "=" in pair)
    return {f"{prefix}{key}": _note_value(value) for key, value in pairs}


def learned_inputs(console_log: object) -> dict[str, object]:
    """The shadow controller's inputs (`LEARNED_INPUTS v1 t0=... name=value ...`) as `learned_input_<name>` columns.

    The phone's inputs can then be checked against the ones built here from Nightscout.
    """
    return console_values(console_log, "LEARNED_INPUTS", "learned_input_")


def preferences_logged(console_log: object) -> dict[str, object]:
    """The AAPS preferences the fork logs with each loop run (`PREFS v1 max_iob=8 ...`) as `pref_<name>` columns.

    AAPS uploads none of these itself, so they are the only record of when max IOB, max basal or the SMB switches
    changed.
    """
    return console_values(console_log, "PREFS", "pref_")


def _note_value(value: str) -> object:
    if value in ("true", "false"):
        return value == "true"
    try:
        return float(value)
    except ValueError:
        return value


def _loop_time(status: Document, suggested: Document) -> pd.Timestamp | None:
    stamp = suggested.get("timestamp") or suggested.get("deliverAt")
    if stamp:
        t = pd.Timestamp(stamp)
        return t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")
    if status.get("date"):
        return pd.Timestamp(status["date"], unit="ms", tz="UTC")
    return None


def loop_row(t0: pd.Timestamp, status: Document, suggested: Document) -> dict[str, object]:
    """One loop run: what AAPS knew and what it decided."""
    openaps: Document = status.get("openaps") or {}
    raw_iob = openaps.get("iob")
    iob: Document = raw_iob if isinstance(raw_iob, dict) else {}
    enacted: Document = openaps.get("enacted") or {}
    return {
        "t0": t0,
        "bg": _mmol_or_none(suggested.get("bg")),
        "iob": suggested.get("IOB"),
        "basal_iob": iob.get("basaliob"),
        "activity": iob.get("activity"),
        "cob": suggested.get("COB"),
        "sensitivity_ratio": suggested.get("sensitivityRatio"),
        "variable_sens": suggested.get("variable_sens"),
        "target_bg": _mmol_or_none(suggested.get("targetBG")),
        "eventual_bg": _mmol_or_none(suggested.get("eventualBG")),
        "insulin_req": suggested.get("insulinReq"),
        "suggested_rate": suggested.get("rate"),
        "suggested_duration_min": suggested.get("duration"),
        "enacted_rate": enacted.get("rate"),
        "enacted_duration_min": enacted.get("duration"),
        "curves": ",".join(c for c in CURVES if c in (suggested.get("predBGs") or {})),
        "smb_allowed": not any(SMB_BLOCKED in str(line) for line in suggested.get("consoleError") or []),
        **learned_note(str(suggested.get("reason") or "")),
        **learned_inputs(suggested.get("consoleLog")),
        **preferences_logged(suggested.get("consoleLog")),
    }


def joined(parts: list[npt.NDArray[Any]], dtype: type[np.generic]) -> npt.NDArray[Any]:
    """Arrays joined end to end, or an empty one of the given type."""
    return np.concatenate(parts) if parts else np.array([], dtype=dtype)


def loop_tables(devicestatus: list[Document]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The oref forecast points and the loop runs they came from.

    A loop run uploaded twice counts once. The points are collected as NumPy arrays per loop run rather than one Python
    object each, in loop order, so the millions of them never need de-duplicating or sorting.
    """
    runs: list[tuple[pd.Timestamp, Document, Document]] = []
    for status in devicestatus:
        suggested: Document = (status.get("openaps") or {}).get("suggested") or {}
        t0 = _loop_time(status, suggested)
        if suggested.get("predBGs") and t0 is not None:
            runs.append((t0, status, suggested))
    runs.sort(key=lambda run: run[0])
    loops: list[dict[str, object]] = []
    point_t0: list[np.ndarray] = []
    point_curve: list[np.ndarray] = []
    point_step: list[np.ndarray] = []
    point_mgdl: list[np.ndarray] = []
    seen: set[pd.Timestamp] = set()
    for t0, status, suggested in runs:
        if t0 in seen:
            continue
        seen.add(t0)
        loops.append(loop_row(t0, status, suggested))
        for curve, values in suggested["predBGs"].items():
            point_t0.append(np.full(len(values), t0.value, dtype=np.int64))
            point_curve.append(np.full(len(values), CURVES.index(curve) if curve in CURVES else -1, dtype=np.int8))
            point_step.append(np.arange(len(values), dtype=np.int64))
            point_mgdl.append(np.asarray(values, dtype=np.float64))
    found = pd.DataFrame(loops)
    # The fork's columns exist only once it writes them.
    extra = sorted(str(c) for c in found.columns if str(c).startswith(("learned_", "pref_")))
    loops_df = found.reindex(columns=[*LOOP_COLUMNS, *extra])
    loops_df["t0"] = pd.to_datetime(loops_df["t0"], utc=True)
    loops_df = loops_df.reset_index(drop=True)
    t0s, codes = joined(point_t0, np.int64), joined(point_curve, np.int8)
    known = codes >= 0
    pts = pd.DataFrame(
        {
            "t0": pd.to_datetime(pd.Series(t0s[known]), utc=True),
            "curve": pd.Categorical.from_codes(codes[known].astype(np.int64), categories=pd.Index(list(CURVES))),
            "step": joined(point_step, np.int64)[known],
            "pred": joined(point_mgdl, np.float64)[known] / UNITS.mgdl_per_mmol,
        },
    )
    pts["horizon_min"] = pts["step"] * SETTINGS.step_min
    return pts, loops_df


def build_tables(entries: list[Document], treatments: list[Document], devicestatus: list[Document]) -> Tables:
    """All tables from the raw documents."""
    cgm = cgm_table(entries)
    treatment_table = treatments_table(treatments)
    predictions, loops = loop_tables(devicestatus)
    start = cgm["time"].min() - pd.Timedelta(hours=SETTINGS.basal_lead_hours)
    basal = basal_table(treatment_table, profile_switches(treatments), start, cgm["time"].max())
    return Tables(cgm=cgm, treatments=treatment_table, predictions=predictions, loops=loops, basal=basal)


def read_raw(raw_dir: Path, collection: str) -> list[Document]:
    """The latest valid documents of a mirrored collection."""
    path = raw_dir / f"{collection}.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as lines:  # line by line: the files are large
        return latest_valid_documents(lines, slim_devicestatus if collection == "devicestatus" else lambda d: d)


def write_tables(tables: Tables, processed_dir: Path) -> None:
    """Save every table as parquet."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    for field in fields(tables):
        getattr(tables, field.name).to_parquet(processed_dir / f"{field.name}.parquet", index=False)


def read_tables(processed_dir: Path, skip: frozenset[str] = frozenset()) -> Tables:
    """Load the saved tables; the ones named in `skip` come back empty, to save memory where they are not used."""
    return Tables(
        **{
            f.name: pd.DataFrame() if f.name in skip else pd.read_parquet(processed_dir / f"{f.name}.parquet")
            for f in fields(Tables)
        },
    )


def describe_tables(tables: Tables) -> str:
    """Row counts and time span per table, for the console and the sync log."""
    lines = []
    for field in fields(tables):
        df: pd.DataFrame = getattr(tables, field.name)
        column = "t0" if "t0" in df else "time"
        span = f"{df[column].min():%Y-%m-%d %H:%M} -> {df[column].max():%Y-%m-%d %H:%M} UTC" if len(df) else "empty"
        lines.append(f"{field.name:12s} {len(df):>8} rows   {span}")
    return "\n".join(lines)


def rebuild_tables(raw_dir: Path, processed_dir: Path) -> Tables:
    """Read the mirror, build every table and save it."""
    tables = build_tables(
        read_raw(raw_dir, "entries"), read_raw(raw_dir, "treatments"), read_raw(raw_dir, "devicestatus"),
    )
    write_tables(tables, processed_dir)
    return tables
