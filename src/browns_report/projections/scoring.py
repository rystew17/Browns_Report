"""Scoring ratings: how many points a team scores and allows, for totals.

A total is a different target from a margin. Two good offenses meeting produce a
wide total and a narrow margin, so the margin Elo cannot supply it. Each team
instead carries an offensive rating (points scored above league) and a
defensive one (points allowed above league), walked forward the same way:

    expected_home_points = league + offense_home + defense_away
    offense_home += rate * (home_points - expected_home_points)
    defense_away += the same

and the game's figure is the sum of both sides' expectations.

Held out on 2018-2025 this recovered most of the distance between a trailing
league average (10.99 total error) and the closing total (10.42), reaching
10.73 on its own. What else earned a place is in `projections.model`; pace did
not -- plays per game added nothing once scoring was rated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScoringParams:
    rate: float = 0.06
    carry: float = 0.70
    # Recent games that set the league scoring level. A trailing window rather
    # than one fixed figure, because scoring moves with the rules.
    league_window: int = 512
    league_default: float = 21.0       # points per team before any history


@dataclass
class ScoringWalk:
    expected_total: np.ndarray         # before the game
    league_per_team: np.ndarray
    offense: dict[str, float]
    defense: dict[str, float]


def walk(games: pd.DataFrame, params: ScoringParams = ScoringParams()) -> ScoringWalk:
    n = len(games)
    home, away = games["home_team"].to_numpy(), games["away_team"].to_numpy()
    season = games["season"].to_numpy()
    finished = games["finished"].to_numpy(dtype=bool)
    home_pts = games["home_score"].to_numpy(dtype=float)
    away_pts = games["away_score"].to_numpy(dtype=float)

    offense: dict[str, float] = {}
    defense: dict[str, float] = {}
    last_season: dict[str, int] = {}
    recent: list[float] = []
    expected = np.zeros(n)
    league = np.zeros(n)

    for i in range(n):
        year = int(season[i])
        for team in (home[i], away[i]):
            if team in last_season and last_season[team] != year:
                offense[team] = offense.get(team, 0.0) * params.carry
                defense[team] = defense.get(team, 0.0) * params.carry
            last_season[team] = year
        per_team = (float(np.mean(recent[-params.league_window:])) / 2
                    if recent else params.league_default)
        o_h, d_h = offense.get(home[i], 0.0), defense.get(home[i], 0.0)
        o_a, d_a = offense.get(away[i], 0.0), defense.get(away[i], 0.0)
        league[i] = per_team
        expected[i] = 2 * per_team + o_h + d_a + o_a + d_h
        if not finished[i]:
            continue
        home_error = home_pts[i] - (per_team + o_h + d_a)
        away_error = away_pts[i] - (per_team + o_a + d_h)
        offense[home[i]] = o_h + params.rate * home_error
        defense[away[i]] = d_a + params.rate * home_error
        offense[away[i]] = o_a + params.rate * away_error
        defense[home[i]] = d_h + params.rate * away_error
        recent.append(home_pts[i] + away_pts[i])

    return ScoringWalk(expected_total=expected, league_per_team=league,
                       offense=dict(offense), defense=dict(defense))
