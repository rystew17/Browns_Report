"""Attach a projection to a report build.

Kept apart from `metrics.team_report`, which reads only the bundle: projecting
walks twenty-seven seasons of schedules and eighteen of play-by-play, which the
bundle deliberately does not carry. A projection that cannot be built -- no
play-by-play on disk, a game missing from the schedule -- leaves the report
without one and says why, rather than stopping the whole build.
"""

from __future__ import annotations

import re

import pandas as pd

from browns_report.ingest.corpus import Corpus
from browns_report.projections import drives as drives_mod
from browns_report.projections import engine, history
from browns_report.projections import players as players_mod

# The card units a player projection covers: the ones with yardage to project.
PLAYER_UNITS = ("QB", "RB", "WR", "TE")
RULED_OUT = ("Out", "Injured Reserve")


def candidates(data, teams) -> list[players_mod.Candidate]:
    """The offensive card players for both clubs who are not ruled out.

    The cards already choose who matters by usage and depth chart and promote
    past anyone out, so the projection covers exactly the players the report
    shows. A doubtful or questionable player is projected as if he plays --
    a prop is void if he does not -- and carries his designation to the page.
    """
    chosen = {}
    for team in teams:
        for card in data.cards.get(team, []):
            # A card with no designation can carry NaN from its source frame,
            # which reached the page as a crash on `status|lower`.
            status = card.status if isinstance(card.status, str) and card.status.strip() else None
            if status is not None and status.strip().lower() == "unspecified":
                status = None
            if card.unit not in PLAYER_UNITS or not card.gsis_id or status in RULED_OUT:
                continue
            chosen.setdefault(card.gsis_id, players_mod.Candidate(
                gsis_id=card.gsis_id, player=card.player, team=team,
                position=card.unit, status=status))
    return list(chosen.values())


def forecast_wind(forecast: dict | None) -> float | None:
    """The kickoff-hour wind NWS publishes, in mph: "9 mph", or "5 to 10 mph"
    taken at its middle."""
    text = (forecast or {}).get("wind_speed")
    if not isinstance(text, str):
        return None
    numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
    return sum(numbers) / len(numbers) if numbers else None


def with_forecast(games: pd.DataFrame, game_id: str, forecast: dict | None) -> pd.DataFrame:
    """The history with the target game's wind taken from the forecast.

    The totals model learned wind from the figure recorded after each game, and
    an unplayed game has none, so every projection used to take the typical
    8 mph: the wind term never moved a projection it was fitted to move. Held
    out on 2012-2025, knowing the real wind is worth 0.034 points of total
    error. A forecast is noisier than a measurement, so it recovers only part
    of that, but it is the figure a live build actually has.
    """
    wind = forecast_wind(forecast)
    if wind is None:
        return games
    games = games.copy()
    games.loc[games["game_id"] == game_id, "wind"] = wind
    return games


def attach(settings, bundle, data, *, corpus: Corpus | None = None) -> list[str]:
    """Project the bundle's game onto `data`; returns any warnings."""
    corpus = corpus or Corpus(settings.data_dir / "corpus")
    cache_dir = settings.data_dir / "derived"
    try:
        past = history.load(corpus, as_of=bundle.as_of, cache_dir=cache_dir,
                            last_season=bundle.game.season)
        games = with_forecast(past.games, bundle.game.game_id, bundle.forecast)
        season = bundle.game.season
        # Cover and over are priced by the possession simulation, whose tables
        # read the five seasons before this one.
        drive_rows = drives_mod.cached_drives(
            corpus, list(range(max(history.FIRST_PBP_SEASON, season - 5), season)), cache_dir)
        projection = engine.project(games, past.passers, bundle.game.game_id,
                                    drive_rows=drive_rows)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        data.projection = None
        data.projection_detail = None
        data.projection_provenance = []
        return [f"no projection: {exc}"]
    data.projection = projection.game
    data.projection_detail = projection
    data.game_history = past.games

    warnings = []
    try:
        _attach_players(corpus, cache_dir, past, projection, bundle, data)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        data.player_projections = []
        data.player_backtest = None
        warnings.append(f"no player projections: {exc}")
    data.projection_provenance = corpus.provenance()
    return warnings


def _attach_players(corpus, cache_dir, past, projection, bundle, data) -> None:
    game = bundle.game
    finished = set(past.games.loc[past.games["finished"], "game_id"])
    rows = players_mod.load_rows(corpus, finished_ids=finished, last_season=game.season,
                                 cache_dir=cache_dir)
    projected = projection.game
    # History reads each game's held-out projection; the target game reads the
    # projection this build just made. Neither ever reads the market.
    context = pd.concat([
        projection.held_out[["game_id", "home_team", "projected_margin", "projected_total"]],
        pd.DataFrame([{"game_id": game.game_id, "home_team": projected.home,
                       "projected_margin": projected.margin,
                       "projected_total": projected.total}]),
    ], ignore_index=True)
    chosen = candidates(data, (game.away, game.home))
    target = {"game_id": game.game_id, "season": game.season, "week": game.week,
              "home_team": projected.home, "away_team": projected.away}
    data.player_rows = rows
    frame = players_mod.feature_frame(rows, context, target=target, candidates=chosen)
    status = {c.gsis_id: c.status for c in chosen}
    order = {c.gsis_id: i for i, c in enumerate(chosen)}
    data.player_projections = sorted(
        (players_mod.PlayerProjection(**{**p.__dict__, "status": status.get(p.gsis_id)})
         for p in players_mod.project(frame)),
        key=lambda p: order.get(p.gsis_id, len(order)))
    data.player_backtest = players_mod.cached_backtest(frame, last_test=game.season - 1,
                                                       cache_dir=cache_dir)
