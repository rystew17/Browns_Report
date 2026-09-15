"""Finding the game a report is about, and describing it.

Everything is read from the nflverse schedule, which carries rest days, roof,
surface, the referee once assigned, ESPN's event id and the closing lines.

**Spread convention.** nflverse `spread_line` is the expected margin of the
*home* team: positive means home favored. Checked against Week 2 2026, where
`spread_line` is 8.5 for CLE at TB and ESPN lists TB -8.5.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from browns_report.ingest.boundaries import competitive_games, kickoff_utc

# How far ahead of `on` a game may be found. Covers a Monday build for the
# next Sunday or Monday game; a bye week is reported as no game, not as the
# game after it.
DEFAULT_WINDOW_DAYS = 8


def _num(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def _int(value) -> int | None:
    return None if value is None or pd.isna(value) else int(value)


def _text(value) -> str | None:
    return None if value is None or pd.isna(value) or value == "" else str(value)


@dataclass(frozen=True)
class GameContext:
    game_id: str
    season: int
    week: int
    game_type: str
    gameday: str
    weekday: str | None
    kickoff_utc: datetime | None
    team: str
    opponent: str
    home: str
    away: str
    is_home: bool
    neutral_site: bool
    stadium_id: str | None
    stadium: str | None
    roof: str | None      # outdoors, dome, closed, open; None = not yet decided
    surface: str | None
    espn_event_id: str | None
    referee: str | None
    team_rest: int | None
    opponent_rest: int | None
    divisional: bool
    spread_line: float | None      # home margin; positive = home favored
    total_line: float | None
    home_moneyline: float | None
    away_moneyline: float | None

    @property
    def team_expected_margin(self) -> float | None:
        """The market's expected margin for `team` (negative = underdog)."""
        if self.spread_line is None:
            return None
        return self.spread_line if self.is_home else -self.spread_line

    @property
    def label(self) -> str:
        joiner = "vs." if self.neutral_site else "at"
        return f"{self.away} {joiner} {self.home}"


def context_from_row(row: pd.Series, *, team: str) -> GameContext:
    is_home = row["home_team"] == team
    return GameContext(
        game_id=row["game_id"],
        season=int(row["season"]),
        week=int(row["week"]),
        game_type=row["game_type"],
        gameday=row["gameday"],
        weekday=_text(row.get("weekday")),
        kickoff_utc=kickoff_utc(row["gameday"], _text(row.get("gametime"))),
        team=team,
        opponent=row["away_team"] if is_home else row["home_team"],
        home=row["home_team"],
        away=row["away_team"],
        is_home=bool(is_home),
        neutral_site=row.get("location") == "Neutral",
        stadium_id=_text(row.get("stadium_id")),
        stadium=_text(row.get("stadium")),
        roof=_text(row.get("roof")),
        surface=_text(row.get("surface")),
        espn_event_id=_text(str(_int(row.get("espn")))) if _int(row.get("espn")) else _text(row.get("espn")),
        referee=_text(row.get("referee")),
        team_rest=_int(row["home_rest"] if is_home else row["away_rest"]),
        opponent_rest=_int(row["away_rest"] if is_home else row["home_rest"]),
        divisional=bool(_int(row.get("div_game")) or 0),
        spread_line=_num(row.get("spread_line")),
        total_line=_num(row.get("total_line")),
        home_moneyline=_num(row.get("home_moneyline")),
        away_moneyline=_num(row.get("away_moneyline")),
    )


def find_game(
    schedule: pd.DataFrame,
    *,
    team: str,
    on: date,
    window_days: int = DEFAULT_WINDOW_DAYS,
) -> GameContext:
    """The team's first competitive game on or after `on`, within the window."""
    games = competitive_games(schedule)
    games = games[(games["home_team"] == team) | (games["away_team"] == team)]
    days = pd.to_datetime(games["gameday"]).dt.date
    ahead = games[(days >= on) & (days <= on + pd.Timedelta(days=window_days))]
    if ahead.empty:
        raise LookupError(
            f"no {team} game in the {window_days} days from {on.isoformat()}")
    first = ahead.sort_values(["gameday", "gametime"]).iloc[0]
    return context_from_row(first, team=team)


def game_by_id(schedule: pd.DataFrame, game_id: str, *, team: str) -> GameContext:
    rows = schedule[schedule["game_id"] == game_id]
    if rows.empty:
        raise LookupError(f"no game {game_id} in the schedule")
    return context_from_row(rows.iloc[0], team=team)
