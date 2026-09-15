"""Which rows are allowed into a figure.

The report counts **finished regular-season and postseason games only**.
Guardians learned both halves the hard way: spring training invented two
meetings between clubs that had never met, and a game in progress moved league
averages while a report was being built. The football versions:

* **Preseason.** Schedules, snap counts and rosters carry it (pbp did not in
  2025, but nothing guarantees that). Filtered by game type everywhere.
* **In progress.** nflverse updates play-by-play "at specific points on game
  days", so a game can appear half-played. A game counts only once it has a
  final score *and* kicked off long enough ago to be over.
* **Snapshots.** Depth charts are snapshotted several times a day. A report
  uses the latest snapshot at or before its cutoff, so rebuilding an old
  report reproduces the old answer instead of today's.

All functions here are pure and return new frames.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from browns_report.config import COMPETITIVE_GAME_TYPES, COMPETITIVE_SEASON_TYPES

EASTERN = ZoneInfo("America/New_York")

# A game that kicked off this long ago is over. Regulation plus halftime runs
# about three and a quarter hours; overtime and long reviews rarely add an
# hour. Five hours means a game is never counted while it could still be live.
GAME_FINAL_BUFFER = timedelta(hours=5)


def kickoff_utc(gameday: str, gametime: str | None) -> datetime | None:
    """nflverse's local Eastern date and clock time, as an aware UTC datetime.

    >>> kickoff_utc("2026-09-13", "13:00").isoformat()
    '2026-09-13T17:00:00+00:00'
    """
    if not isinstance(gameday, str) or not isinstance(gametime, str) or not gametime:
        return None
    local = datetime.fromisoformat(f"{gameday}T{gametime}").replace(tzinfo=EASTERN)
    return local.astimezone(timezone.utc)


def with_kickoffs(schedule: pd.DataFrame) -> pd.DataFrame:
    out = schedule.copy()
    out["kickoff_utc"] = [
        kickoff_utc(day, time) for day, time in zip(out["gameday"], out["gametime"])
    ]
    return out


def competitive_games(schedule: pd.DataFrame) -> pd.DataFrame:
    return schedule[schedule["game_type"].isin(COMPETITIVE_GAME_TYPES)].copy()


def finished_games(schedule: pd.DataFrame, *, as_of: datetime) -> pd.DataFrame:
    """Competitive games with a final score that kicked off before `as_of`
    minus the final buffer."""
    games = competitive_games(schedule)
    if "kickoff_utc" not in games.columns:
        games = with_kickoffs(games)
    scored = games["home_score"].notna() & games["away_score"].notna()
    over = games["kickoff_utc"].map(
        lambda k: k is not None and pd.notna(k) and k + GAME_FINAL_BUFFER <= as_of)
    return games[scored & over.astype(bool)].copy()


def with_play_by_play(finished: pd.DataFrame, pbp_game_ids) -> tuple[pd.DataFrame, list[str]]:
    """Keep only finished games that nflverse has published play-by-play for.

    The schedule posts a final score minutes after a game; play-by-play
    follows on nflverse's nightly run. A game in the gap would count in a
    team's record while contributing nothing to its EPA, so the two would
    silently describe different sets of games. Returns the kept games and the
    ids still waiting, for a warning.
    """
    present = set(pbp_game_ids)
    waiting = sorted(set(finished["game_id"]) - present)
    return finished[finished["game_id"].isin(present)].copy(), waiting


def competitive_plays(pbp: pd.DataFrame, finished_game_ids) -> pd.DataFrame:
    keep = pbp["season_type"].isin(COMPETITIVE_SEASON_TYPES) & pbp["game_id"].isin(
        set(finished_game_ids))
    return pbp[keep].copy()


def competitive_snaps(snaps: pd.DataFrame, finished_game_ids) -> pd.DataFrame:
    keep = snaps["game_type"].isin(COMPETITIVE_GAME_TYPES) & snaps["game_id"].isin(
        set(finished_game_ids))
    return snaps[keep].copy()


def snapshot_at(frame: pd.DataFrame, *, as_of: datetime, time_col: str = "dt",
                group_col: str = "team") -> pd.DataFrame:
    """Each group's rows from its latest snapshot taken at or before `as_of`."""
    stamps = pd.to_datetime(frame[time_col], utc=True)
    eligible = frame[stamps <= pd.Timestamp(as_of)].copy()
    if eligible.empty:
        return eligible
    eligible["_stamp"] = pd.to_datetime(eligible[time_col], utc=True)
    latest = eligible.groupby(group_col)["_stamp"].transform("max")
    return eligible[eligible["_stamp"] == latest].drop(columns="_stamp")
