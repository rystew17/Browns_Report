"""Margin Elo: team strength in points, walked forward through every game.

Guards-report's Elo predicts a win probability. This one predicts the *margin*,
because a spread is a margin and converting a probability back into points
throws away exactly the information a spread needs. The rating gap plus home
field *is* the projected margin, and each result moves both teams by the error
in points:

    projected = rating_home - rating_away + home_field
    rating_home += k * (clip(result, -cap, cap) - projected)
    rating_away -= the same

Every parameter is fitted, not folklore (`fit` and the backtest record the
search). What the data said, held out on 2012-2025:

* **Home field is not a constant.** It fell from about 3 points in 1999-2005
  to about 1.1 in 2018-21 and sits near 2 now. A fixed value fitted on the
  early seasons overstated it by half a point on every recent game. It is
  estimated each season from the previous `hfa_seasons` seasons' home games,
  which removed that bias entirely and stays leak-free.
* **Blowouts are capped.** A 38-point win is not twice the evidence of a
  19-point one; capping at `cap` fitted better than any damping curve tried.
* **Half of a rating survives the offseason** (`carry`), which is how much
  roster turnover the margins say there is.

Quarterback changes are deliberately *not* here. A binary "the starter changed"
penalty was worth 3 points, but a rating per quarterback does better and lives
in `projections.quarterbacks`; Elo stays a pure read of results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EloParams:
    k: float = 0.08
    carry: float = 0.55
    cap: float = 21.0
    hfa_seasons: int = 5
    hfa_default: float = 2.5
    # Home games a trailing window needs before its estimate replaces the default.
    hfa_min_games: int = 200


@dataclass
class EloWalk:
    """Pre-game figures for every game in the history, row-aligned with it."""

    edge: np.ndarray            # rating_home - rating_away, before the game
    home_field: np.ndarray      # home field in points, 0 at a neutral site
    ratings: dict[str, float]   # every team's rating after the last finished game
    home_field_by_season: dict[int, float]

    @property
    def projected(self) -> np.ndarray:
        return self.edge + self.home_field


def walk(games: pd.DataFrame, params: EloParams = EloParams()) -> EloWalk:
    n = len(games)
    home, away = games["home_team"].to_numpy(), games["away_team"].to_numpy()
    season = games["season"].to_numpy()
    result = games["result"].to_numpy(dtype=float)
    finished = games["finished"].to_numpy(dtype=bool)
    neutral = games["neutral"].to_numpy(dtype=bool)

    rating: dict[str, float] = {}
    last_season: dict[str, int] = {}
    home_margins: dict[int, list[float]] = {}
    hfa_by_season: dict[int, float] = {}
    edge = np.zeros(n)
    home_field = np.zeros(n)

    for i in range(n):
        year = int(season[i])
        if year not in hfa_by_season:
            past = [m for y in range(year - params.hfa_seasons, year) for m in home_margins.get(y, [])]
            hfa_by_season[year] = (float(np.mean(past)) if len(past) >= params.hfa_min_games
                                   else params.hfa_default)
        for team in (home[i], away[i]):
            if team in last_season and last_season[team] != year:
                rating[team] *= params.carry
            last_season[team] = year
        r_home, r_away = rating.get(home[i], 0.0), rating.get(away[i], 0.0)
        edge[i] = r_home - r_away
        home_field[i] = 0.0 if neutral[i] else hfa_by_season[year]
        if not finished[i]:
            continue
        if not neutral[i]:
            # What the home side did beyond the strength gap: the home-field
            # sample for later seasons.
            home_margins.setdefault(year, []).append(result[i] - edge[i])
        error = float(np.clip(result[i], -params.cap, params.cap)) - (edge[i] + home_field[i])
        rating[home[i]] = r_home + params.k * error
        rating[away[i]] = r_away - params.k * error

    return EloWalk(edge=edge, home_field=home_field, ratings=dict(rating),
                   home_field_by_season=hfa_by_season)
