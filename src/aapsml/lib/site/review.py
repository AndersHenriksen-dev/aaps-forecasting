"""The settings review for the AAPS app: what to change, why, and the profile schedules to change it to.

The site writes it as `review.json` next to its pages. The app reads it to decide whether to show the review (`due`),
lists the settings with their status and reason, links each to its page of the site, and for a profile setting the site
says to change now, fills AAPS's own profile-switch screen with the complete new schedule (`apply`) for the user to
check and confirm. Schedules are in the profile's own units and on the values the pump can set; the app still checks
every value against AAPS's limits and refuses anything that moves further than the site's per-round cap.
"""

from __future__ import annotations

import pandas as pd

from aapsml.lib.data.basal import ProfileSwitch, Schedule
from aapsml.lib.settings.proposals import SETTINGS as PROPOSALS
from aapsml.lib.shared.units import UNITS
from aapsml.lib.site.snapshots import Json

SCHEMA = 1
BLOCK_SETTINGS = {"basal": ("basal", "basal (U/h)"), "carb_ratio": ("carb_ratio", "carb ratio (g per U)")}


def schedule_values(schedule: Schedule, values: list[float]) -> list[Json]:
    """A schedule as the app's list of blocks: start in seconds after midnight, the value it is now and the new value.

    The app applies a review only while every block still holds its `from` value, so a profile changed after the review
    was built is never overwritten with values computed for the old one.
    """
    return [
        {"seconds": start * 60, "from": round(old, 2), "value": round(value, 2)}
        for (start, old), value in zip(schedule, values, strict=True)
    ]


def in_profile_units(mmol: float, profile: ProfileSwitch) -> float:
    """A glucose value in mmol/L converted to the units the profile stores."""
    return mmol * UNITS.mgdl_per_mmol if profile.units.lower().startswith("mg") else mmol


def schedule_change(key: str, profile: ProfileSwitch, proposals: pd.DataFrame) -> list[Json] | None:
    """The complete new schedules for one profile setting, or None for settings outside the profile.

    Basal and carb ratio change per block. ISF is proposed as one value for the day, so every block moves by the same
    factor; the low target is proposed as a rise, so every low and high target block rises by it.
    """
    if key in BLOCK_SETTINGS:
        name, setting = BLOCK_SETTINGS[key]
        rows = proposals[proposals["setting"] == setting]
        return [{"schedule": name, "values": schedule_values(getattr(profile, name), rows["proposed"].tolist())}]
    if key == "isf":
        row = proposals[proposals["setting"] == "ISF (mmol/L per U)"].iloc[0]
        factor = float(row["proposed"]) / float(row["current"])
        values = [round(v * factor, 1) for _, v in profile.isf]
        return [{"schedule": "isf", "values": schedule_values(profile.isf, values)}]
    if key == "target":
        rows = proposals[proposals["setting"] == "target low (mmol/L)"]
        rise = in_profile_units(PROPOSALS.target_raise_mmol, profile) if len(rows) else 0.0
        return [
            {
                "schedule": name,
                "values": schedule_values(getattr(profile, name), [v + rise for _, v in getattr(profile, name)]),
            }
            for name in ("target_low", "target_high")
        ]
    return None


def review_json(pages: list[Json], facts: Json, built: pd.Timestamp, units: str) -> Json:
    """What the app reads: whether a review is due, and every setting with its status, reason and new schedule."""
    changes = [page for page in pages if page["status"] == "change"]
    waiting = facts.get("pending_change") is not None
    return {
        "schema": SCHEMA,
        "built": built.isoformat(),
        "due": bool(changes) and not waiting,
        "next": changes[0]["key"] if changes and not waiting else None,
        "ready": facts.get("ready_utc"),
        "glucose_units": units,
        "max_change_fraction": PROPOSALS.max_change_fraction,
        "items": [
            {
                "key": page["key"],
                "name": page["name"],
                "status": page["status"],
                "confidence": page["confidence"],
                "current": page["current"],
                "recommended": page["recommended"],
                "summary": page["summary"],
                "aaps_path": page["aaps_path"],
                "page": f"{page['key']}.html",
                "apply": page.get("apply"),
            }
            for page in pages
        ],
    }
