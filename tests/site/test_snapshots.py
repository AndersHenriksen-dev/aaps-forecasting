"""Snapshots: which one shows the site before a change, and only those that matter are kept on disk."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from aapsml.lib.site.snapshots import Snapshot, from_json, load_snapshots, pick_snapshot, store_snapshots, to_json


def snapshot(time: str, reconstructed: bool = False) -> Snapshot:
    return Snapshot(pd.Timestamp(time, tz="UTC"), reconstructed, [{"key": "basal"}], {"days": 3}, {"changes": []})


def test_the_last_build_before_a_change_is_picked_over_a_reconstruction() -> None:
    change = pd.Timestamp("2026-11-18 16:57", tz="UTC")
    early, late, after = snapshot("2026-11-17 10:00"), snapshot("2026-11-18 16:54"), snapshot("2026-11-18 17:30")
    rebuilt = snapshot("2026-11-18 16:57", reconstructed=True)
    assert pick_snapshot([early, late, after, rebuilt], change) == late
    assert pick_snapshot([after, rebuilt], change) == rebuilt
    assert pick_snapshot([after], change) is None


def test_snapshots_round_trip_and_other_schemas_are_skipped() -> None:
    saved = snapshot("2026-11-18 16:54")
    assert from_json(to_json(saved)) == saved
    assert from_json({**to_json(saved), "schema": 0}) is None


def test_only_the_kept_snapshots_stay_on_disk(tmp_path: Path) -> None:
    old, kept = snapshot("2026-11-17 10:00"), snapshot("2026-11-18 16:54")
    store_snapshots(tmp_path, [old, kept])
    store_snapshots(tmp_path, [kept])
    assert load_snapshots(tmp_path) == [kept]
