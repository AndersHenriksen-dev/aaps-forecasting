"""The `aapsml` command: reads the command line and hands over to the library."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from aapsml.lib.shared.paths import PATHS


def _show(table: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 300):
        print(table)


def _download(_: argparse.Namespace) -> None:
    from aapsml.lib.data.download import download
    from aapsml.lib.data.nightscout import client_from_env

    print(download(client_from_env(), PATHS.raw))


def _tables(_: argparse.Namespace) -> None:
    from aapsml.lib.data.tables import describe_tables, rebuild_tables

    print(describe_tables(rebuild_tables(PATHS.raw, PATHS.processed)))


def _baseline(_: argparse.Namespace) -> None:
    from aapsml.lib.forecasting.baseline import run_baseline

    _show(run_baseline(PATHS.processed, PATHS.reports))


def _models(_: argparse.Namespace) -> None:
    from aapsml.lib.forecasting.models import run_model_comparison

    comparison = run_model_comparison(PATHS.processed, PATHS.reports)
    print(f"train: {comparison.train_period}\ntest:  {comparison.test_period}")
    _show(comparison.scores)
    _show(comparison.low_warnings)


def _lows(_: argparse.Namespace) -> None:
    from aapsml.lib.forecasting.lows import run_lows

    results = run_lows(PATHS.processed, PATHS.reports)
    _show(results.classifier)
    _show(results.quantiles)


def _walkforward(args: argparse.Namespace) -> None:
    from aapsml.lib.forecasting.walkforward import run_walkforward

    _show(run_walkforward(PATHS.processed, PATHS.reports, episodes=args.episode_features).summary)


def _carbs(_: argparse.Namespace) -> None:
    from aapsml.lib.forecasting.carbs import run_carb_analysis

    analysis = run_carb_analysis(PATHS.processed, PATHS.reports)
    _show(analysis.episode_summary)
    for horizon, table in analysis.by_category.items():
        print(f"\n{horizon}-minute forecast error by context")
        _show(table)


def _importance(_: argparse.Namespace) -> None:
    from aapsml.lib.forecasting.importance import run_importance

    _show(run_importance(PATHS.processed, PATHS.reports))


def _sequence(_: argparse.Namespace) -> None:
    from aapsml.lib.forecasting.sequence import run_sequence_comparison

    _show(run_sequence_comparison(PATHS.processed, PATHS.reports).scores)


def _settings(_: argparse.Namespace) -> None:
    from aapsml.lib.settings.proposals import format_review, run_settings_review

    print(format_review(run_settings_review(PATHS.raw, PATHS.processed, PATHS.reports)))


def _shadow(_: argparse.Namespace) -> None:
    from aapsml.lib.dosing.shadow import run_shadow

    _show(run_shadow(PATHS.raw, PATHS.processed, PATHS.reports).summary)


def _site(args: argparse.Namespace) -> None:
    from aapsml.lib.site.build import build_site, serve

    print(f"{len(build_site(PATHS.raw, PATHS.processed, PATHS.site, PATHS.snapshots))} pages written to {PATHS.site}")
    if args.serve:
        serve(PATHS.site)


def _query_tables(args: argparse.Namespace) -> None:
    from aapsml.lib.query.schema import run_query_tables

    out = Path(args.out) if args.out else PATHS.query
    print(f"{len(run_query_tables(PATHS.raw, PATHS.processed, out))} files written to {out}")


def _query(args: argparse.Namespace) -> None:
    from aapsml.lib.query.sql import connect

    with connect(PATHS.query) as connection:
        print(connection.sql(args.sql).df().to_string(index=False))


def _live(_: argparse.Namespace) -> None:
    from aapsml.lib.dosing.live import run_input_parity

    parity = run_input_parity(PATHS.processed, PATHS.reports)
    runs = parity.comparisons["t0"].nunique()
    print(f"{runs} loop runs with the phone's inputs; inputs that differ from ours:")
    if len(parity.summary):
        _show(parity.summary)
    else:
        print("none")


def _export_model(args: argparse.Namespace) -> None:
    from aapsml.lib.dosing.export import export_models

    for path in export_models(PATHS.raw, PATHS.processed, args.out):
        print(path)


def _figures(_: argparse.Namespace) -> None:
    from aapsml.lib.reporting.figures import render_figures

    print(f"{len(render_figures(PATHS.raw, PATHS.processed, PATHS.reports, PATHS.figures))} figures written")


def _retrain(args: argparse.Namespace) -> None:
    from aapsml.lib.automation.retrain import retrain

    print(pd.Series(retrain(PATHS, with_sequence=not args.no_sequence, run_time=datetime.now())).to_string())


def _sync(args: argparse.Namespace) -> None:
    from aapsml.lib.automation.sync import run_scheduled_sync

    result = run_scheduled_sync(PATHS, args.min_days, args.retrain)
    print(result if result is not None else "not due yet")


def build_parser() -> argparse.ArgumentParser:
    """Every subcommand and its options."""
    parser = argparse.ArgumentParser(
        prog="aapsml",
        description="AAPS forecasting, settings proposals and shadow dosing.",
    )
    commands = parser.add_subparsers(required=True)
    simple = {
        "download": (_download, "mirror new Nightscout data"),
        "tables": (_tables, "rebuild the tables from the mirror"),
        "baseline": (_baseline, "score AAPS and naive forecasts over every loop run"),
        "models": (_models, "compare forecasting models on a chronological split"),
        "lows": (_lows, "low-glucose classifier and quantile forecasts"),
        "carbs": (_carbs, "forecast errors after carb episodes (needs walkforward)"),
        "importance": (_importance, "which inputs the learned model relies on"),
        "sequence": (_sequence, "GRU and TCN sequence models (needs models)"),
        "settings": (_settings, "propose AAPS profile and preference changes from the data"),
        "shadow": (_shadow, "decide each past loop run with the learned model, in shadow, and compare with AAPS"),
        "live": (_live, "check the phone's shadow-mode inputs against ours, input by input"),
        "figures": (_figures, "render every figure in light and dark"),
    }
    for name, (handler, help_text) in simple.items():
        commands.add_parser(name, help=help_text).set_defaults(handler=handler)
    walkforward = commands.add_parser("walkforward", help="retrain and test week by week")
    walkforward.add_argument("--episode-features", action="store_true", help="add the carb-episode features (ablation)")
    walkforward.set_defaults(handler=_walkforward)
    site = commands.add_parser("site", help="build the local tuning website from the data")
    site.add_argument("--serve", action="store_true", help="serve it on localhost after building")
    site.set_defaults(handler=_site)
    query_tables = commands.add_parser("query-tables", help="write the data as tables to query, with schema.json")
    query_tables.add_argument("--out", help="folder to write to (default: data/query)")
    query_tables.set_defaults(handler=_query_tables)
    query = commands.add_parser("query", help='run read-only SQL on the query tables, e.g. "SELECT * FROM meals"')
    query.add_argument("sql")
    query.set_defaults(handler=_query)
    export = commands.add_parser("export-model", help="write the shadow controller's models and golden vectors as JSON")
    export.add_argument("--out", type=Path, default=PATHS.raw.parent / "model", help="folder to write to")
    export.set_defaults(handler=_export_model)
    retrain = commands.add_parser("retrain", help="rerun everything, refresh the figures and log headline metrics")
    retrain.add_argument("--no-sequence", action="store_true", help="skip the slower GRU/TCN training")
    retrain.set_defaults(handler=_retrain)
    sync = commands.add_parser("sync", help="download and rebuild if due; used by the scheduled task")
    sync.add_argument("--min-days", type=float, default=0, help="skip unless the last successful sync is this old")
    sync.add_argument("--retrain", action="store_true", help="retrain after a successful sync")
    sync.set_defaults(handler=_sync)
    return parser


def main() -> None:
    """Run the subcommand given on the command line."""
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
