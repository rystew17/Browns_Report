"""Building a week's slate: one pass over the shared work, then each game.

The order here is the whole design. Everything that does not depend on which
game is being built happens once:

1. the week is selected from the schedule,
2. snapshots are captured for every game (NFL.com once, it is league-wide),
3. the corpus is read once as of one cutoff (`preview.load_league`),
4. a bundle is assembled per game from that read,
5. the league metrics are computed once (`team_report.build_league`),
6. the game model is fitted once and every game projected from it,
7. one player feature frame carries every game's candidates, and the player
   models are fitted once over all of them.

Then each game's own half: its unit matchups, depth and health, its row of the
fit, and its page. A game that fails leaves a warning and the rest of the
slate stands, because a slate that refuses to build over one missing depth
chart is worth less than fifteen pages and a note.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from browns_report.config import Settings
from browns_report.ingest import boundaries, preview
from browns_report.ingest.corpus import Corpus
from browns_report.ingest.game import GameContext, context_from_row
from browns_report.ingest.capture import capture
from browns_report.metrics import team_report
from browns_report.projections import attach as attach_mod
from browns_report.projections import players as players_mod
from browns_report.slate import projections as slate_projections
from browns_report.slate import select
from browns_report.sources import nws
from browns_report.sources.http import Archiver
from browns_report.venues import VENUES, forecast_applies


@dataclass
class GameBuild:
    """One game of the slate, ready to render."""

    game: GameContext
    bundle: object
    data: team_report.TeamReportData
    warnings: list[str] = field(default_factory=list)


@dataclass
class SlateBuild:
    """A whole week, built."""

    run_id: str
    built_at: datetime
    as_of: datetime
    live: bool
    slate: select.Slate
    games: list[GameBuild] = field(default_factory=list)
    # Games of the week that are not pages: already played, or unprojectable.
    skipped: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    # True when `only` limited the build, so the week's index is not rewritten
    # from a handful of games.
    partial: bool = False
    # The corpus this build read, so the render can ask it for club colours
    # and marks without opening a second one.
    corpus: object | None = field(default=None, repr=False)
    # Every corpus file this build read, taken once when the reading is done.
    # Each page lists the same set because each page was built from the same
    # read; taking it per page instead would hand page one fewer files than
    # page fifteen purely because of the order they were built in.
    provenance: list[dict] = field(default_factory=list)

    @property
    def season(self) -> int:
        return self.slate.season

    @property
    def week(self) -> int:
        return self.slate.week


def _forecast(archiver: Archiver, game: GameContext, warnings: list[str]) -> dict | None:
    """The kickoff-hour forecast, for games it applies to."""
    if not (game.kickoff_utc and forecast_applies(game.stadium_id, game.roof)):
        return None
    venue = VENUES[game.stadium_id]
    try:
        rows = nws.parse_hourly(
            nws.hourly_forecast(archiver, lat=venue.lat, lon=venue.lon).json())
    except Exception as exc:  # noqa: BLE001 -- weather is additive
        warnings.append(f"NWS forecast {game.game_id}: {type(exc).__name__}: {exc}")
        return None
    forecast = preview.kickoff_hour(rows, game.kickoff_utc)
    if forecast is None:
        warnings.append(f"forecast does not reach kickoff for {game.game_id}")
    return forecast


def build(settings: Settings, *, as_of: datetime | None = None, live: bool | None = None,
          corpus: Corpus | None = None, only: list[str] | None = None,
          progress: Callable[[str], None] = lambda _text: None) -> SlateBuild:
    """Build every game of the current week.

    `as_of` fixes the cutoff for the whole slate, so every page reads the same
    history; `only` limits the build to named game ids, for iterating on one
    page without paying for the week. `progress` is called with one line per
    stage, because a build this long reads as a hung one when it prints
    nothing for a minute.
    """
    built_at = datetime.now(timezone.utc)
    corpus = corpus or Corpus(settings.data_dir / "corpus")
    archiver = Archiver(settings.raw_archive_dir)
    snapshot_root = settings.data_dir / "snapshots"
    warnings: list[str] = []

    schedule_all = boundaries.with_kickoffs(corpus.read("schedules"))
    slate = select.find_slate(schedule_all, as_of=as_of or built_at)
    if live is None:
        live = as_of is None

    to_build = slate.to_project
    if only:
        to_build = to_build[to_build["game_id"].isin(set(only))]
    contexts = [context_from_row(row, team=str(row["away_team"]))
                for _, row in to_build.iterrows()]
    progress(f"week {slate.season} wk{slate.week}: {len(contexts)} games to build")
    if live:
        for position, game in enumerate(contexts):
            progress(f"snapshots {position + 1}/{len(contexts)}: {game.label} ...")
            warnings += capture(snapshot_root, archiver, game=game, nfl_com=position == 0)
        # After capturing, as the single-game build does: a cutoff stamped
        # before the snapshots it just took would ignore them.
        built_at = datetime.now(timezone.utc)

    kickoffs = [g.kickoff_utc for g in contexts if g.kickoff_utc]
    cutoff = min([as_of or built_at, built_at] + kickoffs) if kickoffs else (as_of or built_at)

    forecasts = {g.game_id: _forecast(archiver, g, warnings) for g in contexts} if live else {}
    forecasts = {k: v for k, v in forecasts.items() if v}

    progress("reading the corpus once for the week ...")
    league_frames = preview.load_league(corpus, season=slate.season, cutoff=cutoff,
                                        schedule_all=schedule_all)
    build_out = SlateBuild(run_id=uuid.uuid4().hex[:12], built_at=built_at, as_of=cutoff,
                           live=live, slate=slate, warnings=warnings,
                           partial=bool(only))
    build_out.skipped = {gid: "already played" for gid in slate.finished_ids}

    bundles: dict[str, object] = {}
    for game in contexts:
        try:
            bundles[game.game_id] = preview.build_bundle(
                settings, game_id=game.game_id, team=game.team, as_of=cutoff,
                live=False, corpus=corpus, league=league_frames)
        except Exception as exc:  # noqa: BLE001 -- one game never costs the slate
            build_out.skipped[game.game_id] = f"no bundle: {type(exc).__name__}: {exc}"
    if not bundles:
        raise ValueError(f"no game of week {slate.week} could be assembled")

    # The forecast each bundle would have fetched for itself, from the one
    # pass above, so the projection reads the same wind the page prints.
    for game_id, bundle in bundles.items():
        bundle.forecast = forecasts.get(game_id)

    progress("league metrics ...")
    league = team_report.build_league(next(iter(bundles.values())))
    cache_dir = settings.data_dir / "derived"
    progress("fitting the game model once, projecting every game ...")
    projected = slate_projections.project_slate(
        corpus, slate, as_of=cutoff, cache_dir=cache_dir, forecasts=forecasts)
    build_out.warnings += projected.warnings

    for position, (game_id, bundle) in enumerate(bundles.items(), start=1):
        progress(f"metrics {position}/{len(bundles)}: {bundle.game.label} ...")
        data = team_report.build(bundle, league=league)
        projection = projected.get(game_id)
        if projection is None:
            build_out.skipped[game_id] = "no projection"
            continue
        data.projection = projection.game
        data.projection_detail = projection
        data.game_history = projected.games
        build_out.games.append(GameBuild(game=bundle.game, bundle=bundle, data=data))

    progress("player projections, one fit for the week ...")
    _attach_players(corpus, cache_dir, projected, build_out)
    build_out.corpus = corpus
    build_out.provenance = corpus.provenance()
    build_out.games.sort(key=lambda g: (g.game.kickoff_utc or built_at, g.game.game_id))
    return build_out


def _attach_players(corpus, cache_dir: Path, projected, build_out: SlateBuild) -> None:
    """Project every card player of every game, from one frame and one fit.

    The player models refit themselves on each call, so projecting game by
    game would refit them per game for the same answer. One frame carrying
    every game's candidates costs one fit for the week.
    """
    if not build_out.games:
        return
    games = projected.games
    finished = set(games.loc[games["finished"], "game_id"])
    last_season = build_out.season
    try:
        rows = players_mod.load_rows(corpus, finished_ids=finished,
                                     last_season=last_season, cache_dir=cache_dir)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        build_out.warnings.append(f"no player projections: {exc}")
        return

    targets, candidates, status, order = [], [], {}, {}
    for page in build_out.games:
        projection = page.data.projection
        targets.append({"game_id": page.game.game_id, "season": page.game.season,
                        "week": page.game.week, "home_team": projection.home,
                        "away_team": projection.away})
        chosen = attach_mod.candidates(page.data, (page.game.away, page.game.home))
        for candidate in chosen:
            placed = players_mod.Candidate(**{**candidate.__dict__,
                                              "game_id": page.game.game_id})
            candidates.append(placed)
            status[placed.gsis_id] = placed.status
            order[placed.gsis_id] = len(order)

    # History reads each game's held-out projection; a target game reads the
    # projection this build just made. Neither ever reads the market.
    context = pd.concat([
        projected.fit.held_out[["game_id", "home_team", "projected_margin",
                                "projected_total"]],
        pd.DataFrame([{"game_id": t["game_id"], "home_team": t["home_team"],
                       "projected_margin": p.data.projection.margin,
                       "projected_total": p.data.projection.total}
                      for t, p in zip(targets, build_out.games)]),
    ], ignore_index=True)

    try:
        frame = players_mod.feature_frame(rows, context, targets=targets,
                                          candidates=candidates)
        every = players_mod.project(frame)
        backtest = players_mod.cached_backtest(frame, last_test=last_season - 1,
                                               cache_dir=cache_dir)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        build_out.warnings.append(f"no player projections: {exc}")
        return

    by_game: dict[str, list] = {p.game.game_id: [] for p in build_out.games}
    placed = {c.gsis_id: c.game_id for c in candidates}
    for projection in every:
        game_id = placed.get(projection.gsis_id)
        if game_id is None:
            continue
        by_game[game_id].append(players_mod.PlayerProjection(
            **{**projection.__dict__, "status": status.get(projection.gsis_id)}))
    for page in build_out.games:
        page.data.player_projections = sorted(
            by_game[page.game.game_id], key=lambda p: order.get(p.gsis_id, len(order)))
        page.data.player_backtest = backtest
        page.data.player_rows = rows
