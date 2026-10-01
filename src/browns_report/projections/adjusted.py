"""Opponent-adjusted team ratings, refitted every week on earlier games only.

Elo earns its rating sequentially: every result nudges two numbers. A ridge
fit instead solves for all thirty-two at once, so a team that has played three
of the best defenses is not rated as though it had played three average ones.
Early in a season, when schedules are at their most lopsided, that is the whole
difference.

Two kinds of rating, both fitted the same way:

* **margin** -- final margins, one row a game: `margin = home - away + field`.
* **epa** -- expected points added per play, two rows a game, each team's
  offense against the other's defense: `off_rate = offense + defense_faced`.
  A margin is one number an afternoon; EPA keeps the rest of what happened.

Fitted with a ridge penalty, so a team with two games is pulled toward the
league rather than believed, and with older games weighted down by a
half-life. Every fit sees only games played before the week it is used in,
which is the property `test_adjusted` holds it to.

**Result: not adopted, and nothing here is used by a projection.** Tested
under a pre-registered plan (`scripts/experiments/adjusted_ratings.py`,
committed before it ran, result JSON beside it). Twelve settings, four
variants, tuning 2012-2015 then one confirmation run on 2016-2025:

    tuning                              spread error
    current model                            10.5536
    + adjusted EPA ratings                   10.5530   (penalty 25, half-life 544)
    + adjusted margin ratings                10.5565
    adjusted margins instead of Elo          10.7174

The EPA variant edged the tuning window by 0.0006 and lost the confirmation
window by 0.0029 (z -0.5). Elo plus the quarterback ratings already hold what
these measure, and replacing Elo with a weekly ridge costs 0.16 points.

Read this with `saturation.py`, which says a *perfect* rating is worth 0.12
points of spread error. That rating knows the rest of the season, including
games not yet played, so part of the gap is not knowable at projection time
at all. The saturation figure is an upper bound on what any as-of rating
could win, not a promise that one exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AdjustedParams:
    penalty: float = 100.0        # ridge; larger pulls a thin record toward the league
    half_life: float = 544.0      # games ago at which a result counts half (two seasons)
    window_seasons: int = 3       # how far back a fit reads at all


@dataclass
class Ratings:
    """Per game, as of the week it is played in."""

    home: np.ndarray
    away: np.ndarray
    field: np.ndarray             # the fit's own home-field term

    @property
    def edge(self) -> np.ndarray:
        return self.home - self.away


def _solve(design: np.ndarray, target: np.ndarray, weights: np.ndarray,
           penalty: float) -> np.ndarray:
    """Weighted ridge, with the last column (home field) left unpenalised."""
    scaled = design * weights[:, None]
    gram = design.T @ scaled
    ridge = np.eye(design.shape[1]) * penalty
    ridge[-1, -1] = 0.0
    return np.linalg.solve(gram + ridge, scaled.T @ target)


def _weeks(games: pd.DataFrame) -> list[tuple[int, int]]:
    pairs = games[["season", "week"]].drop_duplicates().itertuples(index=False, name=None)
    return sorted(pairs)


def margin_ratings(games: pd.DataFrame, params: AdjustedParams = AdjustedParams()) -> Ratings:
    """Each team's points above an average opponent, refitted weekly."""
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    index = {team: i for i, team in enumerate(teams)}
    order = np.arange(len(games), dtype=float)
    finished = games["finished"].to_numpy(dtype=bool)
    season = games["season"].to_numpy()
    home = games["home_team"].map(index).to_numpy()
    away = games["away_team"].map(index).to_numpy()
    neutral = games["neutral"].to_numpy(dtype=bool) if "neutral" in games else np.zeros(len(games), bool)
    result = games["result"].to_numpy(dtype=float)

    out = {name: np.zeros(len(games)) for name in ("home", "away", "field")}
    week_of = list(zip(games["season"].to_numpy(), games["week"].to_numpy()))
    for year, week in _weeks(games):
        playing = np.array([key == (year, week) for key in week_of])
        if not playing.any():
            continue
        first = float(order[playing].min())
        past = finished & (order < first) & (season >= year - params.window_seasons)
        if past.sum() < 64:
            continue
        rows = np.flatnonzero(past)
        design = np.zeros((len(rows), len(teams) + 1))
        design[np.arange(len(rows)), home[rows]] = 1.0
        design[np.arange(len(rows)), away[rows]] = -1.0
        design[:, -1] = np.where(neutral[rows], 0.0, 1.0)
        weights = 0.5 ** ((first - order[rows]) / params.half_life)
        beta = _solve(design, result[rows], weights, params.penalty)
        out["home"][playing] = beta[home[playing]]
        out["away"][playing] = beta[away[playing]]
        out["field"][playing] = beta[-1]
    return Ratings(home=out["home"], away=out["away"], field=out["field"])


def epa_ratings(games: pd.DataFrame, team_rows: pd.DataFrame,
                params: AdjustedParams = AdjustedParams()) -> dict[str, Ratings]:
    """Offense and defense ratings in EPA per play, refitted weekly.

    `team_rows` is `team_games.per_play` output. Offense is positive-good and
    defense negative-good, so a game's edge is each offense against the
    defense it faces.
    """
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    order_of = {game: i for i, game in enumerate(games["game_id"])}
    rows = team_rows[team_rows["game_id"].isin(order_of)].copy()
    rows["order"] = rows["game_id"].map(order_of).astype(float)
    rows = rows[rows["off_epa"].notna() & rows["team"].isin(index) & rows["opponent"].isin(index)]
    offense = rows["team"].map(index).to_numpy()
    defense = rows["opponent"].map(index).to_numpy()
    rate = rows["off_epa"].to_numpy(dtype=float)
    row_order = rows["order"].to_numpy()
    row_season = rows["season"].to_numpy()

    games_order = np.arange(len(games), dtype=float)
    home = games["home_team"].map(index).to_numpy()
    away = games["away_team"].map(index).to_numpy()
    week_of = list(zip(games["season"].to_numpy(), games["week"].to_numpy()))
    out = {side: np.zeros(len(games)) for side in ("home_off", "home_def", "away_off", "away_def")}
    for year, week in _weeks(games):
        playing = np.array([key == (year, week) for key in week_of])
        if not playing.any():
            continue
        first = float(games_order[playing].min())
        past = (row_order < first) & (row_season >= year - params.window_seasons)
        if past.sum() < 128:
            continue
        take = np.flatnonzero(past)
        design = np.zeros((len(take), 2 * n + 1))
        design[np.arange(len(take)), offense[take]] = 1.0
        design[np.arange(len(take)), n + defense[take]] = 1.0
        design[:, -1] = 1.0
        weights = 0.5 ** ((first - row_order[take]) / params.half_life)
        beta = _solve(design, rate[take], weights, params.penalty)
        out["home_off"][playing] = beta[home[playing]]
        out["away_off"][playing] = beta[away[playing]]
        out["home_def"][playing] = beta[n + home[playing]]
        out["away_def"][playing] = beta[n + away[playing]]
    return {
        "offense": Ratings(home=out["home_off"], away=out["away_off"], field=np.zeros(len(games))),
        "defense": Ratings(home=out["home_def"], away=out["away_def"], field=np.zeros(len(games))),
    }


def epa_edge(ratings: dict[str, Ratings]) -> np.ndarray:
    """Each offense against the defense it faces, home minus away."""
    offense, defense = ratings["offense"], ratings["defense"]
    return ((offense.home + defense.away) - (offense.away + defense.home))
