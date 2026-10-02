"""Command line entry point.

    browns-report pull [--seasons 2025 2026] [--datasets pbp snap_counts ...]
    browns-report snapshot [--date today|YYYY-MM-DD]
    browns-report bundle [--date today|YYYY-MM-DD] [--game-id ID] [--as-of ISO] [--no-live]
    browns-report build [--date today|YYYY-MM-DD] [--game-id ID] [--as-of ISO] [--no-live]
    browns-report props [--date today|YYYY-MM-DD]     take a props snapshot, if the budget allows
    browns-report serve [--host 127.0.0.1] [--port 8765]
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from browns_report.config import CURRENT_SEASON, TEAM_ABBR, load_settings

EASTERN = ZoneInfo("America/New_York")


def _parse_date(text: str) -> date:
    today = datetime.now(EASTERN).date()
    return {"today": today, "tomorrow": today + timedelta(days=1),
            "yesterday": today - timedelta(days=1)}.get(text) or date.fromisoformat(text)


def _parse_instant(text: str) -> datetime:
    moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=EASTERN)


def cmd_pull(args: argparse.Namespace) -> int:
    from browns_report.ingest.corpus import Corpus
    from browns_report.sources import nflverse

    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    names = args.datasets or list(nflverse.DATASETS)
    for name in names:
        seasons = args.seasons if nflverse.DATASETS[name].seasonal else [None]
        for season in seasons:
            path = corpus.ensure(name, season, force=args.force)
            label = f"{name}" + (f" {season}" if season else "")
            print(f"  {label:<28} {'not published' if path is None else path.stat().st_size // 1024:>10}"
                  + ("" if path is None else " KB"), file=sys.stderr)
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    from browns_report.ingest import boundaries
    from browns_report.ingest.capture import capture
    from browns_report.ingest.corpus import Corpus
    from browns_report.ingest.game import find_game
    from browns_report.sources.http import Archiver

    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    schedule = boundaries.with_kickoffs(corpus.read("schedules"))
    game = find_game(schedule, team=TEAM_ABBR, on=_parse_date(args.date))
    warnings = capture(settings.data_dir / "snapshots", Archiver(settings.raw_archive_dir),
                       game=game)
    print(f"snapshots taken for {game.label}, week {game.week}", file=sys.stderr)
    for warning in warnings:
        print(f"  warning: {warning}", file=sys.stderr)
    return 0


def cmd_bundle(args: argparse.Namespace) -> int:
    from browns_report.ingest.preview import build_bundle

    settings = load_settings()
    try:
        bundle = build_bundle(
            settings, on=_parse_date(args.date), game_id=args.game_id,
            as_of=_parse_instant(args.as_of) if args.as_of else None,
            live=False if args.no_live else None)
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    g = bundle.game
    kickoff = g.kickoff_utc.astimezone(EASTERN).strftime("%a %b %d %I:%M %p ET") if g.kickoff_utc else "TBD"
    print(f"{g.label} · week {g.week} · {kickoff} · {g.stadium}", file=sys.stderr)
    print(f"  as of {bundle.as_of.isoformat()} · live={bundle.live}", file=sys.stderr)
    print(f"  finished games {len(bundle.finished_games)} · plays {len(bundle.pbp):,}"
          f" · snap rows {len(bundle.snaps):,}", file=sys.stderr)
    print(f"  depth rows (nflverse) {len(bundle.depth_nflverse)}"
          f" · ESPN depth snapshots {sorted(bundle.espn_depth)}", file=sys.stderr)
    print(f"  injuries: weekly file {len(bundle.injuries_weekly)} rows"
          f" · club site {'yes' if bundle.club_injuries else 'not for this game yet'}"
          f" · NFL.com {'yes' if bundle.nfl_injuries else 'not for this game yet'}",
          file=sys.stderr)
    if bundle.forecast:
        print(f"  kickoff forecast {bundle.forecast['temperature_f']}°F,"
              f" wind {bundle.forecast['wind_speed']}", file=sys.stderr)
    print(f"  provenance rows {len(bundle.provenance())}", file=sys.stderr)
    for warning in bundle.warnings:
        print(f"  warning: {warning}", file=sys.stderr)
    print(bundle.fingerprint())
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from browns_report.ingest.preview import build_bundle
    from browns_report.metrics import team_report
    from browns_report.report.render_html import render

    settings = load_settings()
    # One line per stage, flushed: the app relays these to a phone, and a build
    # that prints nothing for a minute reads as a build that has hung.
    step = lambda text: print(text, file=sys.stderr, flush=True)  # noqa: E731
    step("gathering sources ...")
    try:
        bundle = build_bundle(
            settings, on=_parse_date(args.date), game_id=args.game_id,
            as_of=_parse_instant(args.as_of) if args.as_of else None,
            live=False if args.no_live else None)
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    step(f"{bundle.game.label}, week {bundle.game.week}: team and unit metrics ...")
    data = team_report.build(bundle)
    from browns_report.projections.attach import attach

    step("projections: game and players ...")
    projection_warnings = attach(settings, bundle, data)
    step("betting page and ledgers ...")
    from browns_report.betting.attach import attach as attach_betting
    from browns_report.ingest.corpus import Corpus

    projection_warnings += attach_betting(settings, bundle, data,
                                          corpus=Corpus(settings.data_dir / "corpus"))
    for note in getattr(getattr(data, "betting", None), "notes", []):
        print(f"  {note}", file=sys.stderr)
    step("rendering ...")
    path = render(bundle, data, output_dir=settings.output_dir)
    g = bundle.game
    print(f"{g.label} · week {g.week} · as of {bundle.as_of.isoformat()} · live={bundle.live}",
          file=sys.stderr)
    for warning in [*bundle.warnings, *projection_warnings]:
        print(f"  warning: {warning}", file=sys.stderr)
    print(path)
    return 0


def cmd_slate(args: argparse.Namespace) -> int:
    """Every game of the week, one condensed page each."""
    from browns_report.ingest.corpus import Corpus
    from browns_report.slate import build as slate_build
    from browns_report.slate import render as slate_render

    settings = load_settings()
    step = lambda text: print(text, file=sys.stderr, flush=True)  # noqa: E731
    step("gathering the week ...")
    try:
        built = slate_build.build(
            settings, as_of=_parse_instant(args.as_of) if args.as_of else None,
            live=False if args.no_live else None,
            corpus=Corpus(settings.data_dir / "corpus"),
            only=args.game_id or None, progress=step)
    except (LookupError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    step(f"rendering {len(built.games)} pages ...")
    paths = slate_render.render_all(built, output_dir=settings.output_dir)
    print(f"week {built.season} wk{built.week} · {len(built.games)} games · "
          f"as of {built.as_of.isoformat()} · live={built.live}", file=sys.stderr)
    for game_id, why in built.skipped.items():
        print(f"  skipped {game_id}: {why}", file=sys.stderr)
    for warning in built.warnings:
        print(f"  warning: {warning}", file=sys.stderr)
    if not paths:
        print("error: nothing rendered", file=sys.stderr)
        return 2
    # The index for a whole week, or the pages themselves for a partial build,
    # which leaves the week's index alone.
    if built.partial:
        for path in paths:
            print(path)
    else:
        print(paths[-1])
    return 0


def cmd_props(args: argparse.Namespace) -> int:
    """A props snapshot on its own, ahead of a build.

    The closing slot runs this first: it takes seconds, where a build takes
    minutes, and the snapshot has to land before kickoff. Every guardrail in
    `odds.budget` still applies.
    """
    from browns_report.ingest import boundaries
    from browns_report.ingest.corpus import Corpus
    from browns_report.ingest.game import find_game
    from browns_report.odds.capture import capture

    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    schedule = boundaries.with_kickoffs(corpus.read("schedules"))
    try:
        game = find_game(schedule, team=TEAM_ABBR, on=_parse_date(args.date))
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = capture(settings, game)
    print(f"{game.label} · week {game.week} · props: {result.note}", file=sys.stderr)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from browns_report.app.main import serve

    serve(host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    # The Windows console defaults to cp1252, which prints "·" and "°" as
    # garbage. Everything this tool prints is UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="browns-report")
    sub = parser.add_subparsers(dest="command", required=True)

    pull = sub.add_parser("pull", help="download or refresh corpus files")
    pull.add_argument("--seasons", type=int, nargs="+",
                      default=[CURRENT_SEASON - 1, CURRENT_SEASON])
    pull.add_argument("--datasets", nargs="+")
    pull.add_argument("--force", action="store_true")
    pull.set_defaults(func=cmd_pull)

    snap = sub.add_parser("snapshot", help="snapshot injury reports and depth charts")
    snap.add_argument("--date", default="today")
    snap.set_defaults(func=cmd_snapshot)

    bundle = sub.add_parser("bundle", help="assemble a report bundle and print its fingerprint")
    bundle.add_argument("--date", default="today")
    bundle.add_argument("--game-id")
    bundle.add_argument("--as-of", help="rebuild as of an instant, e.g. 2026-09-13T12:00-04:00")
    bundle.add_argument("--no-live", action="store_true",
                        help="skip snapshots, ESPN summary and forecast")
    bundle.set_defaults(func=cmd_bundle)

    build = sub.add_parser("build", help="build the report for the next game")
    build.add_argument("--date", default="today")
    build.add_argument("--game-id")
    build.add_argument("--as-of", help="rebuild as of an instant, e.g. 2026-09-13T12:00-04:00")
    build.add_argument("--no-live", action="store_true",
                       help="skip snapshots, ESPN summary and forecast")
    build.set_defaults(func=cmd_build)

    slate = sub.add_parser("slate", help="build a condensed page for every game of the week")
    slate.add_argument("--as-of", help="build as of an instant, e.g. 2026-10-04T12:00-04:00")
    slate.add_argument("--game-id", action="append",
                       help="limit to one game; repeat for several")
    slate.add_argument("--no-live", action="store_true",
                       help="skip snapshots and forecasts")
    slate.set_defaults(func=cmd_slate)

    props = sub.add_parser("props", help="take a props snapshot for the next game, if allowed")
    props.add_argument("--date", default="today")
    props.set_defaults(func=cmd_props)

    serve = sub.add_parser("serve", help="run the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
