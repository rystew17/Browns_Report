"""Which week the slate report covers, and which of its games can be projected.

The rule is the one a reader would use: the week of the next game to kick off.
A Sunday morning build therefore covers that Sunday, including the Thursday
game already played, which the index prints as a result rather than a
projection. A Thursday build covers the same week, with every game ahead.

Nothing here reads a line, a score or a projection. It only sorts the
schedule, so the same cutoff always selects the same week.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from browns_report.ingest import boundaries


@dataclass(frozen=True)
class Slate:
    """One week of the schedule, as of a cutoff."""

    season: int
    week: int
    games: pd.DataFrame        # every game of the week, kickoff order
    finished_ids: tuple[str, ...]

    @property
    def to_project(self) -> pd.DataFrame:
        """The games a projection is built for: the ones still to kick off."""
        return self.games[~self.games["game_id"].isin(self.finished_ids)]

    @property
    def game_ids(self) -> tuple[str, ...]:
        return tuple(self.games["game_id"])

    def __len__(self) -> int:
        return len(self.games)


def find_slate(schedule: pd.DataFrame, *, as_of: datetime) -> Slate:
    """The week of the next kickoff at or after `as_of`.

    Falls back to the last week on the schedule once the season is over, so an
    out-of-season build still produces a page rather than an exception.
    """
    games = boundaries.competitive_games(schedule)
    if "kickoff_utc" not in games.columns:
        games = boundaries.with_kickoffs(games)
    if games.empty:
        raise LookupError("the schedule holds no competitive games")

    kickoffs = pd.to_datetime(games["kickoff_utc"], utc=True)
    ahead = games[kickoffs >= pd.Timestamp(as_of)]
    if ahead.empty:
        # The season is over: cover the week that finished last.
        latest = games.loc[kickoffs.idxmax()]
        season, week = int(latest["season"]), int(latest["week"])
    else:
        nxt = ahead.loc[pd.to_datetime(ahead["kickoff_utc"], utc=True).idxmin()]
        season, week = int(nxt["season"]), int(nxt["week"])

    week_games = games[(games["season"] == season) & (games["week"] == week)].copy()
    week_games = week_games.sort_values(["kickoff_utc", "game_id"],
                                        kind="mergesort").reset_index(drop=True)
    finished = boundaries.finished_games(week_games, as_of=as_of)
    return Slate(season=season, week=week, games=week_games,
                 finished_ids=tuple(finished["game_id"]))
