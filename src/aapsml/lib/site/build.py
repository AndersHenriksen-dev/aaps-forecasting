"""A local website with one page per AAPS setting: the recommendation, its guidance and the cases that show it.

Recommendations use only the data since the last settings change. A History page lists every change with the glucose
figures of the period it started, and each setting's page lists the changes to that setting. Each change links to the
site as it was just before it (see `snapshots`), rendered from the same templates into `past/<change>/`.

Python turns the recommendations into page data; Jinja2 templates render the pages; the browser draws the charts from
data embedded in each page, so the site is a folder of static files that needs no server beyond a file server. It holds
health data, so it is built into a git-ignored folder and served on localhost only.
"""

from __future__ import annotations

import functools
import http.server
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.data.basal import ProfileSwitch, profile_switches
from aapsml.lib.data.nightscout import Document
from aapsml.lib.data.tables import Tables, read_raw, read_tables, tables_between
from aapsml.lib.reporting.style import SETTINGS as STYLE
from aapsml.lib.settings.examples import Evidence, collect_evidence, trace
from aapsml.lib.settings.guidance import LoopFacts, Recommendation, loop_facts, recommendations, waiting
from aapsml.lib.settings.history import SETTINGS as HISTORY
from aapsml.lib.settings.history import (
    Change,
    ChangeReview,
    ChangeRow,
    GlucoseSummary,
    change_history,
    evidence_period,
    glucose_summary,
    period_tables,
    setting_changes,
)
from aapsml.lib.settings.preferences import Value, preference_changes
from aapsml.lib.settings.proposals import SettingsReview, fasting_rate_per_minute, review_settings, smb_was_blocked
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.units import HIGH, LOW
from aapsml.lib.site.review import review_json, schedule_change
from aapsml.lib.site.snapshots import Json, Snapshot, load_snapshots, pick_snapshot, store_snapshots
from aapsml.lib.site.statistics import statistics_data

APPLIED_PREFIX = "Settings review:"  # how the note on a profile switch applied from the AAPS app's review begins
STATUS_LABELS = {"change": "change now", "keep": "keep", "later": "change later", "wait": "wait for data"}


class SiteSettings(BaseModel):
    """Page title, chart library versions and where the local server listens."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    plot_version: str
    d3_version: str
    host: str
    port: int = Field(gt=0, lt=65536)


SETTINGS = config_for(__name__, SiteSettings)


def ms(value: pd.Timestamp) -> int:
    """A timestamp as milliseconds since the epoch, the unit JavaScript dates use."""
    return int(value.value // 1_000_000)


def clean(value: object) -> object:
    """A value JSON can hold: NaN becomes null, numpy numbers become Python numbers."""
    if isinstance(value, float | np.floating):
        return None if not np.isfinite(value) else round(float(value), 3)
    if isinstance(value, np.integer):
        return int(value)
    return value


def records(table: pd.DataFrame, columns: list[str]) -> list[Json]:
    """Rows of a table as JSON-ready dicts, with times as milliseconds."""
    out = table[columns].copy()
    for column in columns:
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].map(lambda t: ms(pd.Timestamp(t)) if pd.notna(t) else None)
    return [{str(c): clean(v) for c, v in row.items()} for row in out.to_dict("records")]


def overview(key: str, review: SettingsReview, evidence: Evidence) -> Json | None:
    """The summary chart for a setting's page, or None when the cases tell the story alone."""
    if key == "target":
        hours = evidence.lows["local_start"].dt.hour.value_counts().reindex(range(24), fill_value=0)
        return {"kind": "lows_by_hour", "rows": [{"hour": h, "lows": int(n)} for h, n in hours.items()]}
    if key == "basal":
        by_hour = review.fasting_basal_by_hour.reindex(range(24))
        proposals = review.proposals[review.proposals["setting"] == "basal (U/h)"]
        starts = [int(block[:2]) for block in proposals["block"]]
        proposed = np.repeat(proposals["proposed"].to_numpy(), np.diff([*starts, 24]))
        rows = [
            {"hour": h, "scheduled": clean(s), "delivered": clean(d), "proposed": clean(p)}
            for h, s, d, p in zip(range(24), by_hour["scheduled"], by_hour["delivered"], proposed, strict=True)
        ]
        return {"kind": "basal_by_hour", "rows": rows}
    if key == "carb_ratio":
        meals = evidence.meals.assign(
            hour=evidence.meals["local_start"].dt.hour + evidence.meals["local_start"].dt.minute / 60,
        )
        return {"kind": "meal_outcomes", "rows": records(meals, ["hour", "change", "grams", "bolus_u", "verdict"])}
    if key == "isf":
        return {
            "kind": "corrections",
            "rows": records(evidence.corrections, ["bg_start", "bg_nadir", "bg_end", "units", "verdict"]),
        }
    return None


def page_data(recommendation: Recommendation, review: SettingsReview, evidence: Evidence, tables: Tables) -> Json:
    """Everything one setting's page shows."""
    guidance = recommendation.guidance
    return {
        "key": recommendation.key,
        "name": guidance.name,
        "tab": guidance.tab,
        "status": recommendation.status,
        "confidence": recommendation.confidence,
        "current": recommendation.current,
        "recommended": recommendation.recommended,
        "summary": recommendation.summary,
        "reasons": recommendation.reasons,
        "rule": guidance.rule,
        "aaps_path": guidance.aaps_path,
        "step": guidance.step,
        "sources": [source.model_dump() for source in recommendation.sources],
        "overview": overview(recommendation.key, review, evidence),
        "unit": recommendation.unit,
        "blocks": [
            {
                "start": block.start,
                "end": block.end,
                "current": block.current,
                "proposed": round(block.proposed, 2),
                "change": round(block.proposed / block.current - 1, 3),
                "basis": block.basis,
            }
            for block in recommendation.blocks
        ],
        "cases": [
            {
                "label": case.label,
                "caption": case.caption,
                "start": ms(case.start),
                "end": ms(case.end),
                "trace": trace(tables, case.start, case.end),
            }
            for case in recommendation.cases
        ],
    }


def local(time: pd.Timestamp, profile: ProfileSwitch) -> str:
    """A time in the profile's own timezone, readable."""
    return f"{time.tz_convert(profile.timezone):%a %d %b %Y %H:%M}"


def facts_data(
    facts: LoopFacts,
    tables: Tables,
    since_change: str | None,
    pending: tuple[str, str] | None,
    ready: pd.Timestamp | None,
) -> Json:
    """The loop-wide numbers for the overview page."""
    return {
        "ready_utc": ready.isoformat() if pending and ready is not None else None,
        "from": f"{tables.cgm['time'].min():%d %b %Y}",
        "to": f"{tables.cgm['time'].max():%d %b %Y}",
        "since_change": since_change,
        "pending_change": pending[0] if pending else None,
        "ready": pending[1] if pending else None,
        "days": round(facts.days),
        "tdd": round(facts.tdd, 1),
        "time_in_range": facts.time_in_range,
        "time_below": facts.time_below,
        "time_very_low": facts.time_very_low,
        "basal_share": facts.basal_share,
        "scheduled_share": facts.scheduled_share,
        "autosens_median": facts.autosens_median,
        "aaps_version": facts.aaps_version,
    }


def summary_data(summary: GlucoseSummary) -> Json:
    """One period's glucose figures."""
    return {
        "days": round(summary.days, 1),
        "mean": round(summary.mean, 1),
        "in_range": summary.in_range,
        "below": summary.below,
        "very_low": summary.very_low,
        "above": summary.above,
        "very_high": summary.very_high,
    }


def shown(value: Value | None) -> str | None:
    """A setting value as the site shows it: switches as on or off, numbers without trailing zeros."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{round(value, 2):g}"
    return value


def direction(before: Value, after: Value) -> str:
    """Up or down for numbers that changed, nothing otherwise."""
    numbers = all(isinstance(v, float) and not isinstance(v, bool) for v in (before, after))
    if not numbers or before == after:
        return ""
    return "up" if float(after) > float(before) else "down"


def row_data(row: ChangeRow) -> Json:
    """One changed value for the page."""
    return {
        "setting": row.setting,
        "block": row.block,
        "before": shown(row.before),
        "recommended": shown(row.recommended),
        "after": shown(row.after),
        "direction": direction(row.before, row.after),
    }


def what_changed(rows: list[ChangeRow]) -> str:
    """A change in one line: single values with their old and new value, schedules with how many blocks moved."""
    parts = []
    for setting in dict.fromkeys(row.setting for row in rows):
        mine = [row for row in rows if row.setting == setting]
        if len(mine) == 1 and mine[0].block in ("", "all day"):
            parts.append(f"{setting} {shown(mine[0].before)} to {shown(mine[0].after)}")
        else:
            parts.append(f"{setting}, {len(mine)} block{'s' if len(mine) > 1 else ''}")
    return "; ".join(parts)


def change_anchor(change: Change) -> str:
    """The id of a change: its details on the History page, and its folder of the site as it was before it."""
    return f"change-{change.time:%Y%m%d%H%M}"


def anchor(review: ChangeReview) -> str:
    """The id of a reviewed change."""
    return change_anchor(review.change)


def applied_from_app(treatments: pd.DataFrame, profile: ProfileSwitch) -> list[Json]:
    """Profile changes applied from the AAPS app's settings review, newest first, from their switches' notes."""
    notes = treatments.get("notes", pd.Series(dtype=object)).fillna("").astype(str)
    found = treatments[notes.str.startswith(APPLIED_PREFIX)].sort_values("time", ascending=False)
    return [
        {"when": local(pd.Timestamp(time), profile), "note": str(note)}
        for time, note in zip(found["time"], found["notes"], strict=True)
    ]


def history_data(reviews: list[ChangeReview], tables: Tables, first_profile: ProfileSwitch) -> Json:
    """The History page: one row per period between changes, newest first, and the details of each change."""
    if reviews:
        first = reviews[-1].before
        start = {"when": local(first.start, first_profile), "anchor": None, "what": "start of the data"}
        opening = {**start, "summary": summary_data(first)}
    else:
        end = tables.cgm["time"].max() + pd.Timedelta(minutes=1)
        summary = glucose_summary(tables.cgm, tables.cgm["time"].min(), end)
        opening = {"when": local(summary.start, first_profile), "anchor": None, "what": "start of the data",
                   "summary": summary_data(summary)}  # fmt: skip
    periods = [
        {
            "when": local(review.change.time, review.change.after),
            "anchor": anchor(review),
            "what": what_changed(review.rows),
            "summary": summary_data(review.after),
        }
        for review in reviews
    ]
    changes = [
        {
            "when": local(review.change.time, review.change.after),
            "anchor": anchor(review),
            "rows": [row_data(row) for row in review.rows],
        }
        for review in reviews
    ]
    return {
        "periods": [*periods, opening],
        "changes": changes,
        "applied": applied_from_app(tables.treatments, first_profile),
    }


def tab_history(reviews: list[ChangeReview], tab: str) -> list[Json]:
    """Every settings change, newest first, for one tab: what changed, and this tab's own values when it changed too.

    Changes to other settings are listed as well, since each one has a copy of this page as it was before it.
    """
    return [
        {
            "when": local(review.change.time, review.change.after),
            "anchor": anchor(review),
            "what": what_changed(review.rows),
            "rows": [row_data(row) for row in review.rows if row.tab == tab],
            "summary": summary_data(review.after),
        }
        for review in reviews
    ]


def theme_data() -> Json:
    """The figure colours, so the site and the README figures share one palette."""
    return {name: theme.model_dump() for name, theme in STYLE.themes.items()}


def render_site(
    pages: list[Json],
    facts: Json,
    history: Json,
    built: str,
    archive: Json | None = None,
    archives: frozenset[str] = frozenset(),
    statistics: Json | None = None,
) -> dict[str, str]:
    """Every HTML file of the site, by its path in the site folder.

    `archive` marks a copy of the site as it was before a change; `archives` names the changes that have such a copy.
    The Statistics page, from `statistics`, covers every date itself, so archived copies link to the current one.
    """
    env = Environment(loader=PackageLoader("aapsml.lib.site", "templates"), autoescape=select_autoescape(["html"]))
    common = {
        "title": SETTINGS.title,
        "pages": pages,
        "facts": facts,
        "built": built,
        "archive": archive,
        "archives": archives,
        "plot_version": SETTINGS.plot_version,
        "d3_version": SETTINGS.d3_version,
        "themes": theme_data(),
        "low": LOW,
        "high": HIGH,
        "status_labels": STATUS_LABELS,
    }
    files = {
        "index.html": env.get_template("index.html").render(**common, active="overview", history=history),
        "history.html": env.get_template("history.html").render(**common, active="history", history=history),
    }
    if statistics is not None:
        files["statistics.html"] = env.get_template("statistics.html").render(
            **common,
            active="statistics",
            data=json.dumps(statistics),
        )
    for page in pages:
        files[f"{page['key']}.html"] = env.get_template("setting.html").render(
            **common,
            active=page["key"],
            page=page,
            data=json.dumps(
                {
                    "overview": page["overview"],
                    "cases": page["cases"],
                    "blocks": page["blocks"],
                    "unit": page["unit"],
                    "status": page["status"],
                    "low": LOW,
                    "high": HIGH,
                },
            ),
        )
    return files


def site_pages(
    all_tables: Tables,
    all_switches: list[ProfileSwitch],
    devicestatus: list[Document],
    changes: list[Change],
) -> tuple[list[Json], Json, Json]:
    """Recommendations from the data since the last settings change, the loop-wide facts and the change history.

    While the last change is too recent to judge, every recommendation is held back: the pages show the current values
    and when they can be judged, and the loop-wide figures come from the period before the change.
    """
    data_start, data_end = all_tables.cgm["time"].min(), all_tables.cgm["time"].max() + pd.Timedelta(minutes=1)
    period = evidence_period(changes, data_start, data_end)
    tables = period_tables(all_tables, period.start, period.end)
    switches = [s for s in all_switches if s.time < period.end] or all_switches[:1]
    smb_blocked = smb_was_blocked(devicestatus)
    review = review_settings(tables, switches, smb_blocked)
    profile = switches[-1]
    isf = float(review.proposals.loc[review.proposals["setting"] == "ISF (mmol/L per U)", "proposed"].iloc[0])
    target = float(np.median([value for _, value in profile.target_low]))
    fasting_rate = fasting_rate_per_minute(tables.basal, switches, review.fasting_basal_by_hour)
    evidence = collect_evidence(tables, switches, isf, fasting_rate, target)
    facts = loop_facts(tables, devicestatus, evidence.lows, smb_blocked)
    found = recommendations(review, evidence, facts, profile, tables)
    since_change = local(period.start, profile) if period.start > data_start else None
    pending = None
    if period.newer and period.ready:
        now = all_switches[-1]
        pending = (local(period.newer.time, now), local(period.ready, now))
        found = [waiting(r, now, *pending) for r in found]
    reviews = change_history(all_tables, all_switches, changes)
    pages = [
        {
            **page_data(r, review, evidence, tables),
            "history": tab_history(reviews, r.key),
            "apply": schedule_change(r.key, profile, review.proposals) if r.status == "change" else None,
        }
        | ({"overview": None} if pending else {})
        for r in found
    ]
    facts_json = facts_data(facts, tables, since_change, pending, period.ready)
    return pages, facts_json, history_data(reviews, all_tables, all_switches[0])


def data_before(
    tables: Tables,
    switches: list[ProfileSwitch],
    devicestatus: list[Document],
    until: pd.Timestamp,
) -> tuple[Tables, list[ProfileSwitch], list[Document]]:
    """Everything that was known before a moment: the tables, profile switches and loop uploads until then."""
    since_always = pd.Timestamp(0, tz="UTC")
    return (
        tables_between(tables, since_always, until, pd.Timedelta(0)),
        [s for s in switches if s.time < until],
        [d for d in devicestatus if d.get("created_at") and pd.Timestamp(d["created_at"]) < until],
    )


def reconstruct(
    tables: Tables,
    switches: list[ProfileSwitch],
    devicestatus: list[Document],
    changes: list[Change],
    change: Change,
) -> Snapshot | None:
    """The site rebuilt from the data before a change, or None when there was too little data to build it from."""
    known = data_before(tables, switches, devicestatus, change.first)
    if known[0].cgm.empty or change.first - known[0].cgm["time"].min() < pd.Timedelta(days=HISTORY.min_review_days):
        return None
    pages, facts, history = site_pages(*known, [c for c in changes if c.time < change.first])
    return Snapshot(change.first, True, pages, facts, history)


def archive_files(snapshot: Snapshot, change: Change, profile: ProfileSwitch) -> dict[str, str]:
    """The site as it was before a change, under `past/<change>/`."""
    built = local(snapshot.built, profile)
    archive = {"change": local(change.time, change.after), "built": built, "reconstructed": snapshot.reconstructed}
    files = render_site(snapshot.pages, snapshot.facts, snapshot.history, built, archive)
    return {f"past/{change_anchor(change)}/{name}": html for name, html in files.items()}


def build_site(raw_dir: Path, processed_dir: Path, site_dir: Path, snapshot_dir: Path) -> list[Path]:
    """Build the site from the data into the site folder, with a copy of it as it was before each settings change."""
    tables = read_tables(processed_dir, skip=frozenset({"predictions"}))  # the site never reads oref's curves
    switches = profile_switches(read_raw(raw_dir, "treatments"))
    devicestatus = read_raw(raw_dir, "devicestatus")
    changes = setting_changes(switches, preference_changes(devicestatus, tables.loops))
    now = Snapshot(pd.Timestamp.now(tz="UTC"), False, *site_pages(tables, switches, devicestatus, changes))
    snapshots = [*load_snapshots(snapshot_dir), now]
    before: dict[str, tuple[Change, Snapshot]] = {}
    for change in changes:
        found = pick_snapshot(snapshots, change.first) or reconstruct(tables, switches, devicestatus, changes, change)
        if found is not None:
            snapshots.append(found)
            before[change_anchor(change)] = (change, found)
    store_snapshots(snapshot_dir, [now, *(found for _, found in before.values())])
    profile = switches[-1]
    files = render_site(
        now.pages,
        now.facts,
        now.history,
        local(now.built, profile),
        archives=frozenset(before),
        statistics=statistics_data(tables, switches, changes),
    )
    for change, found in before.values():
        files |= archive_files(found, change, profile)
    files["review.json"] = json.dumps(review_json(now.pages, now.facts, now.built, profile.units), indent=1)
    shutil.rmtree(site_dir / "past", ignore_errors=True)
    written = []
    for name, html in files.items():
        path = site_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
        written.append(path)
    return written


def serve(site_dir: Path) -> None:
    """Serve the site folder on localhost until stopped."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site_dir))
    with http.server.ThreadingHTTPServer((SETTINGS.host, SETTINGS.port), handler) as server:
        print(f"Serving on http://{SETTINGS.host}:{SETTINGS.port}/ (Ctrl+C to stop)")
        server.serve_forever()
