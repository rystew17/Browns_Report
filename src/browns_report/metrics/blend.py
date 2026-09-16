"""The weighted window: mainly the season in progress, supplemented by the last.

The owner's rule: 2026 leads from its first game, with 2025 filling in while
the 2026 sample is small. Each team's weighted rate is

    weighted = (1 - s) * current_rate + s * prior_rate

where each season's rate is still computed from that season's summed atoms
(the sum-then-divide rule holds inside each season), and `s`, the prior
season's share, shrinks with games the team has played this season:

    games played   0     1     2     3     4+
    prior share  100%   30%   20%   10%    0%

So after one game a figure is 70% this season, and from a team's fourth game
last season is gone entirely -- rosters, coordinators and quarterbacks turn
over too much for it to say more than that. Before a team's first game (a
Week 1 preview) it is entirely last season. If a team has no current-season
value for a metric -- no red-zone trips yet -- the prior-season value stands
in, and the other way round.

League rows are weighted the same way, using the median games played across
teams, so a weighted team figure is compared with a weighted league figure.

Totals are never blended: a special-teams phase total over one game and over
seventeen do not mix. Only rates and per-game figures are.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from browns_report.metrics import shrink
from browns_report.metrics.profile import DIRECTIONS, WindowProfile, WindowSpec, rank_frame

PRIOR_SHARE_AFTER_FIRST_GAME = 0.30
PRIOR_FADE_GAMES = 4

# Window totals, not rates: never blended across seasons of different length.
TOTAL_COLUMNS = frozenset({
    "fg_epa_oa", "xp_epa_oa", "punt_epa_oa", "punt_return_epa_oa",
    "kick_return_epa_oa", "kick_coverage_epa_oa",
})
BLENDABLE = tuple(metric for metric in DIRECTIONS if metric not in TOTAL_COLUMNS)

# Each profile frame and the side its ranks are ordered for.
FRAME_SIDES = {
    "offense": "offense", "defense": "defense",
    "drives_offense": "offense", "drives_defense": "defense",
    "special_teams": "special_teams", "coaching": "special_teams",
    "scoring": "special_teams",
}


def prior_share(games_played: int) -> float:
    """The prior season's weight for a team that has played this many games."""
    if games_played <= 0:
        return 1.0
    if games_played >= PRIOR_FADE_GAMES:
        return 0.0
    return PRIOR_SHARE_AFTER_FIRST_GAME * (PRIOR_FADE_GAMES - games_played) / (PRIOR_FADE_GAMES - 1)


def _usable(frame: pd.DataFrame | None) -> bool:
    return frame is not None and not frame.empty


def blend_frames(current: pd.DataFrame | None, prior: pd.DataFrame | None,
                 shares: pd.Series) -> pd.DataFrame:
    """Weighted rates per team. `shares` is the prior share, indexed by team."""
    teams = shares.index
    cur = current.reindex(teams) if _usable(current) else pd.DataFrame(index=teams)
    pri = prior.reindex(teams) if _usable(prior) else pd.DataFrame(index=teams)
    out = pd.DataFrame(index=teams)
    out.index.name = "team"
    s = shares.astype(float)
    for column in BLENDABLE:
        if column not in cur.columns and column not in pri.columns:
            continue
        c = cur[column].astype(float) if column in cur.columns else pd.Series(np.nan, index=teams)
        p = pri[column].astype(float) if column in pri.columns else pd.Series(np.nan, index=teams)
        both = c.notna() & p.notna()
        out[column] = np.where(both, (1 - s) * c + s * p, np.where(c.notna(), c, p))
    out["games"] = cur["games"].fillna(0).to_numpy() if "games" in cur.columns else 0
    out["prior_share"] = s.to_numpy()
    return out


def blend_rows(current: pd.Series | None, prior: pd.Series | None, share: float) -> pd.Series:
    """A weighted league row."""
    values = {}
    for column in BLENDABLE:
        c = None if current is None or column not in current else current[column]
        p = None if prior is None or column not in prior else prior[column]
        c = None if c is None or pd.isna(c) else float(c)
        p = None if p is None or pd.isna(p) else float(p)
        if c is not None and p is not None:
            values[column] = (1 - share) * c + share * p
        elif c is not None or p is not None:
            values[column] = c if c is not None else p
    return pd.Series(values, dtype=float)


def _teams(*frames: pd.DataFrame | None) -> list[str]:
    teams: set[str] = set()
    for frame in frames:
        if _usable(frame):
            teams |= set(frame.index)
    return sorted(teams)


def league_prior_share(games: dict[str, int]) -> float:
    """Last season's weight in the league baseline.

    The median runs over every club, not just the ones that have played. On
    the Saturday of week 1 the two Thursday/Friday openers had one game each
    and thirty clubs had none; a median over the two gave the league baseline
    70% of a two-game sample (red-zone TD rate 45%, against 57% last season)
    while every team it was compared with sat at 100% last season.
    """
    if not games:
        return 1.0
    return prior_share(int(np.median(list(games.values()))))


def blend_window(season: WindowProfile, prior: WindowProfile) -> WindowProfile:
    teams = _teams(season.offense, prior.offense)
    games = {team: len(season.games.get(team, [])) for team in teams}
    shares = pd.Series({team: prior_share(n) for team, n in games.items()}, dtype=float)
    league_share = league_prior_share(games)

    empty = pd.DataFrame()
    out = WindowProfile(spec=WindowSpec("blend", season.spec.season), games=season.games,
                        offense=empty, defense=empty, drives_offense=empty,
                        drives_defense=empty, special_teams=empty, coaching=empty,
                        scoring=empty)
    for attr, side in FRAME_SIDES.items():
        current = shrink.shrink_frame(getattr(season, attr), season.league.get(attr))
        previous = shrink.shrink_frame(getattr(prior, attr), prior.league.get(attr))
        frame = blend_frames(current, previous, shares)
        setattr(out, attr, frame)
        out.ranks[attr] = rank_frame(frame, side=side)
        out.league[attr] = blend_rows(season.league.get(attr), prior.league.get(attr), league_share)
    out.prior_share = shares.to_dict()
    out.league_prior_share = league_share
    return out
